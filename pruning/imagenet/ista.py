"""Layerwise FFN reconstruction with dense or Nyström Gram statistics."""

from time import perf_counter

import torch
from torch import nn


def synchronize(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Gram:
    """Normalized symmetric operator in dense or factor-plus-diagonal form."""

    def __init__(self, matrix, diagonal=None):
        self.matrix = matrix
        self.diagonal = diagonal
        absolute = matrix.abs()
        if diagonal is None:
            self.bound = float(absolute.sum(dim=1).max())
        else:
            row_bound = (absolute @ absolute.sum(dim=0) + diagonal).max()
            trace_bound = matrix.square().sum() + diagonal.max()
            self.bound = float(torch.minimum(row_bound, trace_bound))

    def apply(self, values):
        if self.diagonal is None:
            return self.matrix @ values
        return self.matrix @ (self.matrix.T @ values) + self.diagonal * values

    def subset(self, indices):
        if self.diagonal is None:
            return Gram(self.matrix[indices][:, indices])
        return Gram(self.matrix[indices], self.diagonal[indices])


def normalized_gram(cross, weight, tokens, landmarks, activation_energy):
    cross = cross / tokens
    if landmarks is None:
        raw = (cross * (weight.T @ weight)).cpu()
        raw = (raw + raw.T) * 0.5
        energy = raw.diag().clamp_min(0)
        scales = torch.where(energy > 0, energy.sqrt(), 1.0)
        return Gram(raw / scales[:, None] / scales[None, :]), scales

    raw_columns = (cross * (weight.T @ weight[:, landmarks])).cpu()
    energy = (activation_energy / tokens * weight.square().sum(dim=0)).cpu().clamp_min(0)
    scales = torch.where(energy > 0, energy.sqrt(), 1.0)
    indices = landmarks.cpu()
    columns = raw_columns / scales[:, None] / scales[indices][None, :]
    intersection = columns[indices]
    intersection = (intersection + intersection.T) * 0.5
    intersection.diagonal().add_(1e-8)
    chol = torch.linalg.cholesky(intersection)
    factor = torch.linalg.solve_triangular(chol, columns.T, upper=False).T.contiguous()
    correction = ((energy > 0).to(factor.dtype) - factor.square().sum(dim=1)).clamp_min(0)
    return Gram(factor, correction), scales


@torch.no_grad()
def collect_gram(layer, inputs, device, rank, seed):
    weight = layer.output.dense.weight.detach().double()
    width = weight.shape[1]
    landmarks = None
    if rank:
        landmarks = torch.randperm(width, generator=torch.Generator().manual_seed(seed))[:rank].to(device)
    cross = weight.new_zeros((width, rank or width))
    activation_energy = weight.new_zeros(width) if rank else None
    tokens = 0
    for batch in inputs:
        hidden = batch.to(device)
        hidden = hidden + layer.attention(layer.layernorm_before(hidden))
        flat = layer.intermediate(layer.layernorm_after(hidden)).reshape(-1, width).double()
        if landmarks is None:
            cross.addmm_(flat.T, flat)
        else:
            cross.addmm_(flat.T, flat[:, landmarks])
            activation_energy += flat.square().sum(dim=0)
        tokens += flat.shape[0]
    return normalized_gram(cross, weight, tokens, landmarks, activation_energy)


def iterate(operator, target, initial, penalty, steps):
    values = initial
    if operator.bound <= 0:
        return values
    for _ in range(steps):
        values = (values + (target - operator.apply(values) - penalty) / operator.bound).clamp_min_(0)
    if not torch.isfinite(values).all():
        raise RuntimeError("Non-finite ISTA coefficients.")
    return values


def fit_gates(operator, scales, keep, steps, refit_steps, penalty_ratio):
    # Use the same Gram operator for the quadratic and the all-open target.
    target = operator.apply(scales)
    max_correlation = float(target.max())
    if not 0 < max_correlation < float("inf"):
        raise RuntimeError("Calibration produced no finite positive reconstruction signal.")
    trials = []
    for ratio in [penalty_ratio * 0.5**index for index in range(6)] + [0.0]:
        penalty = max_correlation * ratio
        values = iterate(operator, target, torch.zeros_like(scales), penalty, steps)
        active = int((values > 0).sum())
        trials.append({"lambda": penalty, "positive_coefficients": active})
        if active >= keep:
            break
    else:
        raise RuntimeError(f"ISTA did not produce {keep} positive coefficients. Increase --ista-steps.")

    keep_ids = values.argsort(descending=True, stable=True)[:keep].sort().values
    reduced = operator.subset(keep_ids)
    coefficients = iterate(reduced, target[keep_ids], scales[keep_ids], 0.0, refit_steps)
    return keep_ids, coefficients / scales[keep_ids], {
        "curvature_bound": operator.bound, "refit_curvature_bound": reduced.bound, "trials": trials,
    }


@torch.no_grad()
def compact_layer(layer, keep, gates):
    first, second = layer.intermediate.dense, layer.output.dense
    keep = keep.to(first.weight.device)
    gates = gates.to(second.weight)
    layer.intermediate.dense = nn.Linear(first.in_features, len(keep), device="meta")
    layer.output.dense = nn.Linear(len(keep), second.out_features, device="meta")
    layer.intermediate.dense.load_state_dict(
        {"weight": first.weight[keep], "bias": first.bias[keep]}, assign=True)
    layer.output.dense.load_state_dict(
        {"weight": second.weight[:, keep] * gates, "bias": second.bias.detach()}, assign=True)
    layer.intermediate.dense.requires_grad_(False)
    layer.output.dense.requires_grad_(False)


@torch.no_grad()
def prune_ista(model, loader, args):
    device = next(model.parameters()).device
    layers = model.vit.encoder.layer
    # Stage the current prefix outputs on CPU to bound GPU memory.
    inputs = [model.vit.embeddings(batch["pixel_values"].to(device)).cpu() for batch in loader]
    history = []
    removed = round(sum(layer.intermediate.dense.out_features for layer in layers) * args.prune_fraction)
    per_layer, extra = divmod(removed, len(layers))
    for index, layer in enumerate(layers):
        started = perf_counter()
        width = layer.intermediate.dense.out_features
        keep = width - per_layer - int(index < extra)
        operator, scales = collect_gram(layer, inputs, device, args.gram_rank, args.seed + index)
        gram_seconds = perf_counter() - started
        kept, gates, fit = fit_gates(operator, scales, keep, args.ista_steps, args.refit_steps, args.lambda_ratio)
        fit_seconds = perf_counter() - started - gram_seconds
        compact_layer(layer, kept, gates)
        if index + 1 < len(layers):
            inputs = [layer(batch.to(device)).cpu() for batch in inputs]
        synchronize(device)
        history.append({
            "layer": index, "original_width": width, "retained_width": keep,
            "kept_indices": kept.tolist(), "gates": gates.tolist(), **fit,
            "gram_seconds": gram_seconds, "fit_seconds": fit_seconds,
            "compaction_and_propagation_seconds": perf_counter() - started - gram_seconds - fit_seconds,
        })
        print(f"  block {index + 1}/{len(layers)} | kept {keep}/{width} | "
              f"Gram {gram_seconds:.2f}s | fit {fit_seconds:.2f}s", flush=True)
    model.config.ffn_intermediate_sizes = [entry["retained_width"] for entry in history]
    model.config.pruning_method = "ista"
    return history
