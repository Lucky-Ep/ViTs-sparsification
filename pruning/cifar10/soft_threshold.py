"""Quota-protected FFN group proximal updates and a fixed-budget SGD phase."""

import hashlib
import math
import time

import torch

from pruning import projections, select_groups


@torch.no_grad()
def group_norms(model, *, gradients=False):
    """One disjoint group = fc1 row + fc1 bias + fc2 column; omit fc2 bias."""
    result = []
    for first, second in projections(model):
        def values(parameter):
            if gradients:
                return torch.zeros_like(parameter) if parameter.grad is None else parameter.grad.detach()
            return parameter.detach()

        incoming = torch.linalg.vector_norm(values(first.weight).float(), dim=1)
        if first.bias is not None:
            incoming = torch.hypot(incoming, values(first.bias).float())
        outgoing = torch.linalg.vector_norm(values(second.weight).float(), dim=0)
        combined = torch.hypot(incoming, outgoing)
        if not torch.isfinite(combined).all():
            raise RuntimeError("Non-finite FFN group norm.")
        result.append({"input_l2": incoming, "output_l2": outgoing, "group_l2": combined})
    return result


def distribution(values):
    values = torch.as_tensor(values).detach().float().cpu()
    if values.numel() == 0:
        return None
    quantiles = torch.quantile(values, torch.tensor([0., .1, .5, .9, 1.])).tolist()
    return dict(zip(("min", "p10", "median", "p90", "max"), quantiles))


def _below(value):
    # Boundaries come from FP32 norms. Keep the bound strictly below the next
    # protected group, including ties, rather than arbitrarily killing a tie.
    return float(torch.nextafter(torch.tensor(value, dtype=torch.float32), torch.tensor(0.)).item())


def protected_thresholds(norms, base_threshold, max_zero_groups, min_width):
    """Compute all thresholds BEFORE mutation. Existing zeros count toward quota."""
    if not math.isfinite(base_threshold) or base_threshold < 0:
        raise ValueError("Threshold must be finite and nonnegative.")
    if type(max_zero_groups) is not int or max_zero_groups < 0 or min_width < 1:
        raise ValueError("Invalid group quota or layer floor.")
    scores = [value.detach().float().cpu() for value in norms]
    if any(value.ndim != 1 or not torch.isfinite(value).all() or (value < 0).any() for value in scores):
        raise ValueError("Expected finite, nonnegative, one-dimensional group norms.")
    zero_count = sum(int((value == 0).sum()) for value in scores)
    remaining = max_zero_groups - zero_count
    if remaining < 0:
        raise RuntimeError("Existing zero groups already exceed this round's quota.")
    thresholds, floor_limited, candidates = [], [], []
    for layer, value in enumerate(scores):
        positive = value[value > 0].sort().values
        removable = positive.numel() - min_width
        if removable < 0:
            raise RuntimeError(f"Layer {layer} has fewer active groups than min_width.")
        threshold = base_threshold
        if removable < positive.numel():
            threshold = min(threshold, _below(float(positive[removable])))
        thresholds.append(threshold)
        floor_limited.append(threshold < base_threshold)
        candidates.extend(positive[positive <= threshold].tolist())
    quota_limited = len(candidates) > remaining
    if remaining == 0:
        thresholds = [0.] * len(scores)
    elif quota_limited:
        # The (remaining+1)-th candidate must survive. Ties may leave slack.
        bound = _below(sorted(candidates)[remaining])
        thresholds = [min(threshold, bound) for threshold in thresholds]
    predicted = [int(((value > 0) & (value <= threshold)).sum())
                 for value, threshold in zip(scores, thresholds)]
    if sum(predicted) > remaining:
        raise RuntimeError("Threshold protection failed before mutation.")
    return thresholds, {"existing_zero_groups": zero_count, "predicted_new_zero_groups": sum(predicted),
                        "quota_limited": quota_limited, "floor_limited_layers": floor_limited}


@torch.no_grad()
def apply_group_prox(model, *, threshold, max_zero_groups, min_width):
    norms = [row["group_l2"] for row in group_norms(model)]
    thresholds, info = protected_thresholds(norms, threshold, max_zero_groups, min_width)
    for (first, second), norm, actual in zip(projections(model), norms, thresholds):
        scale = torch.ones_like(norm)
        zero = norm <= actual
        scale[zero] = 0.
        live = ~zero
        scale[live] = (norm[live] - actual) / norm[live]
        first.weight.mul_(scale[:, None])
        if first.bias is not None:
            first.bias.mul_(scale)
        second.weight.mul_(scale[None, :])
    after = [row["group_l2"] for row in group_norms(model)]
    zeros = [int((value == 0).sum()) for value in after]
    if sum(zeros) > max_zero_groups or any(len(value) - zero < min_width for value, zero in zip(after, zeros)):
        raise RuntimeError("Post-update quota/floor violation; abort this run.")
    info.update(base_threshold=threshold, actual_thresholds=thresholds,
                zero_groups=sum(zeros), zero_groups_per_layer=zeros,
                new_zero_groups=sum(zeros) - info["existing_zero_groups"],
                live_group_norms=distribution(torch.cat([value[value > 0] for value in after])))
    return info


@torch.no_grad()
def zero_group_plan(model, original_maps, initial_count, min_width):
    rows = group_norms(model)
    if len(original_maps) != len(rows):
        raise ValueError("Neuron provenance has the wrong number of layers.")
    entries, next_maps = [], []
    for layer, (row, mapping) in enumerate(zip(rows, original_maps)):
        norms = row["group_l2"].cpu()
        if len(norms) != len(mapping):
            raise ValueError("Neuron provenance does not match current width.")
        keep = (norms > 0).nonzero().flatten().tolist()
        remove = (norms == 0).nonzero().flatten().tolist()
        if len(keep) < min_width:
            raise RuntimeError("Cannot compact below the layer floor.")
        kept_ids = [mapping[index] for index in keep]
        entries.append({"layer": layer, "original_width": len(norms), "retained_width": len(keep),
                        "kept_indices": keep, "removed_indices": remove,
                        "kept_initial_model_indices": kept_ids,
                        "removed_initial_model_indices": [mapping[index] for index in remove]})
        next_maps.append(kept_ids)
    current_count = sum(len(row["group_l2"]) for row in rows)
    removed = sum(len(entry["removed_indices"]) for entry in entries)
    return {"method": "C_quota_protected_group_soft_threshold",
            "group_definition": "concat(fc1_row, fc1_bias, fc2_column); fc2_bias_is_preserved",
            "original_neuron_count": current_count, "removed_neuron_count": removed,
            "initial_model_neuron_count": initial_count,
            "cumulative_removed_neurons": initial_count - current_count + removed,
            "achieved_initial_ffn_removal_fraction": (initial_count - current_count + removed) / initial_count,
            "min_width": min_width, "layers": entries}, next_maps


@torch.no_grad()
def hard_prune_to_quota(model, target_remove, min_width):
    """Explicit magnitude-control/C+ operation, counted separately from proximal zeros."""
    norms = [row["group_l2"] for row in group_norms(model)]
    existing = sum(int((value == 0).sum()) for value in norms)
    if target_remove < existing:
        raise RuntimeError("Hard pruning cannot restore groups that are already zero.")
    total = sum(len(value) for value in norms)
    plan = select_groups(model, target_remove / total, min_width)
    newly_removed = []
    for entry, value, (first, second) in zip(plan["layers"], norms, projections(model)):
        removed = entry["removed_indices"]
        newly_removed.append([index for index in removed if value[index] > 0])
        index = torch.tensor(removed, device=first.weight.device, dtype=torch.long)
        first.weight.index_fill_(0, index, 0.)
        if first.bias is not None:
            first.bias.index_fill_(0, index, 0.)
        second.weight.index_fill_(1, index, 0.)
    return {"additional_nonzero_groups_removed": sum(map(len, newly_removed)),
            "additional_local_indices_per_layer": newly_removed}


@torch.no_grad()
def estimate_lambda(model, target_remove, min_width, steps, learning_rate, scale):
    """Initial scale estimate only: ignores CE gradients, caps, and changed ranks."""
    if target_remove == 0 or scale == 0:
        return {"lambda": 0., "reference_norm": 0., "scale": scale}
    total = sum(first.out_features for first, _ in projections(model))
    plan = select_groups(model, target_remove / total, min_width)
    scores = group_norms(model)
    reference = max(float(scores[entry["layer"]]["group_l2"][index])
                    for entry in plan["layers"] for index in entry["removed_indices"])
    return {"lambda": scale * reference / (steps * learning_rate),
            "reference_norm": reference, "scale": scale,
            "rule": "scale * boundary_group_norm / sum_sparse_learning_rates; heuristic_not_calibrated"}


def cuda_peak(device):
    if device.type != "cuda":
        return None
    return {"allocated_bytes": torch.cuda.max_memory_allocated(device),
            "reserved_bytes": torch.cuda.max_memory_reserved(device)}


def train_sparse(model, stream, *, steps, learning_rate, penalty, max_zero_groups,
                 min_width, diagnostic_every=10, diagnostic=None):
    """Training entry point; never called by plan-only or nontraining tests."""
    model.requires_grad_(True).train()
    device = next(model.parameters()).device
    parameters = list(model.parameters())
    optimizer = torch.optim.SGD(parameters, lr=learning_rate, momentum=0., weight_decay=0.)
    history, samples_seen, training_seconds = [], 0, 0.
    order = hashlib.sha256()
    peak = {"allocated_bytes": 0, "reserved_bytes": 0} if device.type == "cuda" else None
    for step in range(1, steps + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        batch = next(stream)
        optimizer.zero_grad(set_to_none=True)
        output = model(pixel_values=batch["pixel_values"].to(device), labels=batch["labels"].to(device))
        loss = output.loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite sparse-phase loss at step {step}.")
        loss.backward()
        gradient_rows = [row["group_l2"].cpu() for row in group_norms(model, gradients=True)]
        group_gradients = distribution(torch.cat(gradient_rows))
        gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        optimizer.step()
        prox = apply_group_prox(model, threshold=learning_rate * penalty,
                                max_zero_groups=max_zero_groups, min_width=min_width)
        row = {"step": step, "loss_before_update": float(loss.detach()),
               "learning_rate": learning_rate, "lambda": penalty,
               "group_gradient_norms_before_clipping": group_gradients,
               "gradient_norm_before_clipping": float(gradient_norm), **prox}
        history.append(row)
        samples_seen += len(batch["labels"])
        order.update(batch["indices"].cpu().numpy().astype("<i8").tobytes())
        optimizer.zero_grad(set_to_none=True)
        del loss, output
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            measured = cuda_peak(device)
            peak = {key: max(peak[key], measured[key]) for key in peak}
        training_seconds += time.perf_counter() - started
        if step == 1 or step % 10 == 0 or step == steps:
            print(f"  sparse {step}/{steps}: CE={row['loss_before_update']:.4f}, "
                  f"zero groups={row['zero_groups']}/{max_zero_groups}, tau={learning_rate * penalty:.3g}", flush=True)
        if diagnostic and ((diagnostic_every and step % diagnostic_every == 0) or step == steps):
            diagnostic(step, gradient_rows)
    if any(not torch.isfinite(parameter).all() for parameter in parameters):
        raise RuntimeError("Non-finite parameter after sparse training.")
    model.eval().requires_grad_(False)
    return {"optimizer": "SGD", "momentum": 0., "weight_decay": 0., "learning_rate": learning_rate,
            "lambda": penalty, "steps": steps, "samples_seen": samples_seen,
            "sample_order_sha256": order.hexdigest(), "gradient_clip_max_norm": 1.,
            "training_wall_seconds_excluding_diagnostics": training_seconds,
            "peak_training_cuda_memory_shared_process": peak, "history": history}
