"""One C step = group shrinkage followed by ONE AdamW update on ONE batch."""

import copy
import hashlib
import time

import torch

from pruning import projections
from recovery import step_learning_rate
from soft_threshold import apply_group_prox, cuda_peak, distribution, group_norms, hard_prune_to_quota


def make_adamw(model, learning_rate, weight_decay):
    parameters = list(model.parameters())
    return torch.optim.AdamW([
        {"params": [value for value in parameters if value.ndim >= 2], "weight_decay": weight_decay},
        {"params": [value for value in parameters if value.ndim < 2], "weight_decay": 0.},
    ], lr=learning_rate)


@torch.no_grad()
def enforce_zero_groups(model, masks, optimizer):
    """Keep dead groups zero, including historical Adam moments and gradients."""
    for (first, second), mask in zip(projections(model), masks):
        index = mask.nonzero().flatten()
        if not len(index):
            continue
        parameters = [(first.weight, 0), (second.weight, 1)]
        if first.bias is not None:
            parameters.append((first.bias, 0))
        for parameter, dimension in parameters:
            parameter.index_fill_(dimension, index, 0.)
            if parameter.grad is not None:
                parameter.grad.index_fill_(dimension, index, 0.)
            for value in optimizer.state.get(parameter, {}).values():
                if torch.is_tensor(value) and value.shape == parameter.shape:
                    value.index_fill_(dimension, index, 0.)


@torch.no_grad()
def transfer_adamw_state(source, compact, optimizer, plan):
    """Slice Adam moments with the SAME neuron indices used for compaction."""
    source_parameters = dict(source.named_parameters())
    compact_parameters = dict(compact.named_parameters())
    names = {id(value): name for name, value in source_parameters.items()}
    groups = []
    for group in optimizer.param_groups:
        updated = {key: copy.deepcopy(value) for key, value in group.items() if key != "params"}
        updated["params"] = [compact_parameters[names[id(value)]] for value in group["params"]]
        groups.append(updated)
    transferred = torch.optim.AdamW(groups, lr=optimizer.defaults["lr"])
    transferred.defaults = copy.deepcopy(optimizer.defaults)
    slices = {}
    for entry in plan["layers"]:
        prefix = f"vit.encoder.layer.{entry['layer']}."
        for suffix in ("intermediate.dense.weight", "intermediate.dense.bias"):
            slices[prefix + suffix] = (0, entry["kept_indices"])
        slices[prefix + "output.dense.weight"] = (1, entry["kept_indices"])
    for name, old in source_parameters.items():
        if old not in optimizer.state:
            continue
        new = compact_parameters[name]
        state = {}
        for key, value in optimizer.state[old].items():
            if torch.is_tensor(value):
                if value.shape == old.shape and name in slices:
                    dimension, indices = slices[name]
                    index = torch.tensor(indices, dtype=torch.long, device=value.device)
                    state[key] = value.index_select(dimension, index).clone()
                else:
                    state[key] = value.clone()
                if value.shape == old.shape and state[key].shape != new.shape:
                    raise RuntimeError(f"Adam state shape mismatch after compaction: {name}/{key}")
            else:
                state[key] = copy.deepcopy(value)
        transferred.state[new] = state
    return transferred


@torch.no_grad()
def prepare_joint_step(model, optimizer, *, threshold, max_zero_groups, min_width):
    info = apply_group_prox(model, threshold=threshold, max_zero_groups=max_zero_groups, min_width=min_width)
    masks = [row["group_l2"] == 0 for row in group_norms(model)]
    enforce_zero_groups(model, masks, optimizer)
    return info, masks


@torch.no_grad()
def ffn_snapshot(model):
    return [(first.weight.detach().clone(), first.bias.detach().clone() if first.bias is not None else None,
             second.weight.detach().clone()) for first, second in projections(model)]


@torch.no_grad()
def ffn_displacements(model, before):
    values = []
    for (first, second), (incoming, bias, outgoing) in zip(projections(model), before):
        delta_in = torch.linalg.vector_norm(first.weight - incoming, dim=1)
        if bias is not None:
            delta_in = torch.hypot(delta_in, first.bias - bias)
        delta_out = torch.linalg.vector_norm(second.weight - outgoing, dim=0)
        values.append(torch.hypot(delta_in, delta_out))
    return distribution(torch.cat(values))


def train_joint(model, stream, optimizer, *, steps, learning_rate, warmup_steps, penalty,
                max_zero_groups, min_width, mode="soft-threshold", diagnostic_every=10, diagnostic=None):
    """Every iteration consumes one batch and calls AdamW.step exactly once.

    Euclidean group shrinkage + AdamW recovery is a stepwise hybrid method,
    without claiming a weighted-Adam proximal-gradient convergence guarantee.
    """
    model.requires_grad_(True).train()
    device = next(model.parameters()).device
    parameters = list(model.parameters())
    history, samples_seen, training_seconds = [], 0, 0.
    order = hashlib.sha256()
    hard = {"additional_nonzero_groups_removed": 0}
    peak = {"allocated_bytes": 0, "reserved_bytes": 0} if device.type == "cuda" else None
    for step in range(1, steps + 1):
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        started = time.perf_counter()
        batch = next(stream)
        rate = step_learning_rate(step, steps, warmup_steps, learning_rate)
        for group in optimizer.param_groups:
            group["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        if mode == "magnitude-control" and step == 1:
            hard = hard_prune_to_quota(model, max_zero_groups, min_width)
        prox, masks = prepare_joint_step(model, optimizer, threshold=rate * penalty,
                                         max_zero_groups=max_zero_groups, min_width=min_width)
        before = ffn_snapshot(model)
        # Forward/backward sees the newly shrunken network in this SAME step.
        output = model(pixel_values=batch["pixel_values"].to(device), labels=batch["labels"].to(device))
        loss = output.loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite joint-step loss at step {step}.")
        loss.backward()
        gradient_rows = [row["group_l2"].cpu() for row in group_norms(model, gradients=True)]
        gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        enforce_zero_groups(model, masks, optimizer)
        optimizer.step()
        enforce_zero_groups(model, masks, optimizer)
        displacement = ffn_displacements(model, before)
        del before
        row = {"step": step, "loss_after_shrink_before_adamw": float(loss.detach()),
               "learning_rate": rate, "lambda": penalty, "adamw_updates": 1,
               "forward_backward_passes": 1, "group_gradient_norms_before_clipping": distribution(torch.cat(gradient_rows)),
               "gradient_norm_before_clipping": float(gradient_norm),
               "actual_adamw_group_displacement": displacement, **prox}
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
            print(f"  joint {step}/{steps}: CE={row['loss_after_shrink_before_adamw']:.4f}, "
                  f"zero groups={row['zero_groups']}/{max_zero_groups}, lr={rate:.2g}", flush=True)
        if diagnostic and ((diagnostic_every and step % diagnostic_every == 0) or step == steps):
            diagnostic(step, gradient_rows)
    if any(not torch.isfinite(parameter).all() for parameter in parameters):
        raise RuntimeError("Non-finite parameter after joint training.")
    model.eval().requires_grad_(False)
    return {"optimizer": "AdamW", "step_definition": "group_shrink_then_one_AdamW_update_on_one_batch",
            "steps": steps, "adamw_updates": steps, "forward_backward_passes": steps,
            "shrink_operations": steps if mode == "soft-threshold" else 0,
            "maximum_learning_rate": learning_rate, "warmup_steps": min(warmup_steps, steps),
            "lr_schedule": "per_round_linear_warmup_cosine_to_10pct",
            "optimizer_state_preserved_across_rounds": True, "lambda": penalty,
            "samples_seen": samples_seen, "sample_order_sha256": order.hexdigest(),
            "training_wall_seconds_excluding_diagnostics": training_seconds,
            "peak_training_cuda_memory_shared_process": peak, "hard_pruning": hard, "history": history}
