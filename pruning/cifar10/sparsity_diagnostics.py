"""Deterministic held-out diagnostics; no gradients, updates, or test images."""

import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset

from pruning import projections
from soft_threshold import distribution, group_norms


class ValidationImages(Dataset):
    def __init__(self, cifar, indices):
        self.cifar, self.indices = cifar, indices

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original = self.indices[index]
        return Image.fromarray(self.cifar.data[original]).convert("RGB"), int(self.cifar.targets[original]), original


def diagnostic_indices(targets, validation_indices, per_class, seed):
    rng = np.random.default_rng(seed + 417)
    targets = np.asarray(targets)
    reserved = np.asarray(validation_indices)
    chosen = []
    for label in sorted(set(targets.tolist())):
        available = reserved[targets[reserved] == label]
        if not 1 <= per_class <= len(available):
            raise ValueError("Diagnostic samples per class exceed the reserved validation split.")
        chosen.extend(rng.permutation(available)[:per_class].tolist())
    return sorted(chosen)


@torch.inference_mode()
def diagnose(model, loader, original_maps, expected_samples):
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    pairs = projections(model)
    moments = [torch.zeros(first.out_features, device=device) for first, _ in pairs]
    token_counts = [0] * len(pairs)
    hooks = []
    for index, block in enumerate(model.vit.encoder.layer):
        def collect(module, inputs, activations, layer=index):
            values = activations.detach().float().reshape(-1, activations.shape[-1])
            moments[layer].add_(values.square().sum(dim=0))
            token_counts[layer] += len(values)
        hooks.append(block.intermediate.register_forward_hook(collect))
    count, correct, loss_sum = 0, 0, 0.
    started = time.perf_counter()
    try:
        for batch in loader:
            labels = batch["labels"].to(device)
            logits = model(pixel_values=batch["pixel_values"].to(device)).logits
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite diagnostic logits.")
            loss_sum += float(F.cross_entropy(logits, labels, reduction="sum"))
            correct += int((logits.argmax(-1) == labels).sum())
            count += len(labels)
        if count != expected_samples or any(value == 0 for value in token_counts):
            raise RuntimeError("Incomplete validation diagnostic pass.")
        norms = group_norms(model)
        layers = []
        for index, (row, mapping, moment, tokens) in enumerate(zip(norms, original_maps, moments, token_counts)):
            if len(mapping) != len(row["group_l2"]):
                raise RuntimeError("Diagnostic neuron identity mapping differs from model.")
            activation_rms = (moment / tokens).sqrt()
            contribution = activation_rms * row["output_l2"]
            if not torch.isfinite(contribution).all():
                raise RuntimeError("Non-finite diagnostic activation/contribution.")
            layers.append({"layer": index, "initial_neuron_indices": list(mapping),
                           **{key: value.cpu().tolist() for key, value in row.items()},
                           "activation_rms": activation_rms.cpu().tolist(),
                           "output_contribution_rms": contribution.cpu().tolist()})
        all_norms = torch.cat([row["group_l2"] for row in norms])
        contributions = torch.tensor([value for layer in layers for value in layer["output_contribution_rms"]])
        live = all_norms.cpu() > 0
        summary = {"samples": count, "correct": correct, "top1_accuracy": correct / count,
                   "mean_cross_entropy": loss_sum / count,
                   "zero_groups": int((all_norms == 0).sum()),
                   "physical_ffn_widths": [first.out_features for first, _ in pairs],
                   "live_ffn_widths": [int((row["group_l2"] > 0).sum()) for row in norms],
                   "live_group_norms": distribution(all_norms[all_norms > 0]),
                   "live_output_contribution_rms": distribution(contributions[live]),
                   "wall_seconds": time.perf_counter() - started,
                   "contribution_definition": "norm(fc2_column) * RMS(GELU(fc1(x))); averaged over images and all tokens"}
        return {"summary": summary, "layers": layers}
    finally:
        for hook in hooks:
            hook.remove()
        model.train(was_training)
