"""Sparse nonnegative reconstruction of one frozen FFN output."""

import math

import torch


def atom_gram(activation_covariance, output_weight):
    """Gram of atoms h_j * W2[:, j], averaged over tokens, without building the atoms."""
    weight = output_weight.detach().to(device=activation_covariance.device, dtype=torch.float64)
    gram = activation_covariance.double() * (weight.T @ weight)
    return ((gram + gram.T) * 0.5).cpu()


def _normalize(gram):
    atom_norms = gram.diag().clamp_min(0).sqrt()
    scales = torch.where(atom_norms > 0, atom_norms, 1.0)
    # With beta_j = scales[j] * gate_j, the L1 penalty compares contributions
    # in equal units even when the original dictionary atoms have different norms.
    normalized = gram / (scales[:, None] * scales[None, :])
    correlations = gram.sum(dim=1) / scales
    return normalized, correlations, scales


def _iterate(gram, correlations, initial, penalty, steps, rate):
    beta = initial.clone()
    for _ in range(steps):
        beta = (beta - rate * (gram @ beta - correlations + penalty)).clamp_min_(0)
    if not torch.isfinite(beta).all():
        raise RuntimeError("Non-finite reconstruction coefficients.")
    return beta


def choose_support(gram, keep, *, lambda_ratio=0.05, steps=600):
    """Start with zero gates and use ISTA to rank an exact-width support."""
    if gram.ndim != 2 or gram.shape[0] != gram.shape[1] or not torch.isfinite(gram).all():
        raise ValueError("Expected a finite square atom Gram matrix.")
    if not 1 <= keep <= gram.shape[0] or steps < 1 or not 0 < lambda_ratio < 1:
        raise ValueError("Invalid support size, ISTA steps, or lambda ratio.")
    matrix, target, _ = _normalize(gram)
    lambda_max = float(target.max())
    lipschitz = float(torch.linalg.eigvalsh(matrix)[-1])
    if not math.isfinite(lambda_max) or lambda_max <= 0 or not math.isfinite(lipschitz) or lipschitz <= 0:
        raise ValueError("Calibration yielded no positive reconstruction signal.")
    initial = torch.zeros_like(target)
    trials = []
    for ratio in [lambda_ratio * 0.5**i for i in range(6)] + [0.0]:
        penalty = lambda_max * ratio
        beta = _iterate(matrix, target, initial, penalty, steps, 1.0 / lipschitz)
        active = int((beta > 0).sum())
        trials.append({"lambda_ratio": ratio, "lambda": penalty, "nonzero_coefficients": active})
        if active >= keep:
            # Rank normalized coefficients, then sort retained IDs for compaction.
            keep_ids = torch.argsort(beta, descending=True, stable=True)[:keep].sort().values.tolist()
            return keep_ids, {"lambda_max": lambda_max, "step_size": 1.0 / lipschitz,
                              "iterations_per_trial": steps, "trials": trials,
                              "normalized_coefficients": beta.tolist()}
    raise RuntimeError(f"ISTA produced fewer than {keep} positive coefficients, even at lambda=0. "
                       "Use more calibration data/iterations or a smaller support.")


def refit_gates(gram, keep_ids, *, steps=600):
    """Fit nonnegative gates on a fixed support, starting at the original gate=1."""
    if steps < 1 or not keep_ids or keep_ids != sorted(set(keep_ids)):
        raise ValueError("Refit requires positive steps and sorted unique retained indices.")
    normalized, target, scales = _normalize(gram)
    ids = torch.as_tensor(keep_ids, dtype=torch.long, device=gram.device)
    matrix = normalized[ids][:, ids]
    lipschitz = float(torch.linalg.eigvalsh(matrix)[-1])
    gates = torch.zeros_like(target)
    gates[ids] = 1.0
    if lipschitz > 0:
        beta = _iterate(matrix, target[ids], scales[ids], 0.0, steps, 1.0 / lipschitz)
        gates[ids] = beta / scales[ids]
    return gates


def reconstruction_metrics(gram, gates, hidden_size):
    """Error relative to the teacher FFN output before the shared output bias."""
    residual = gates - 1.0
    error = float((residual @ gram @ residual).clamp_min(0))
    energy = float(gram.sum().clamp_min(0))
    return {"mse": error / hidden_size, "relative_mse": error / energy if energy > 0 else None}
