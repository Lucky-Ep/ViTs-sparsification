"""One-shot FFN group-magnitude pruning in the checkpoint's Transformers layout."""

import copy
import math
from pathlib import Path

import torch
from torch import nn
from transformers import ViTConfig, ViTForImageClassification


def projections(model):
    """Each intermediate neuron couples one input row, bias, and output column."""
    return [(layer.intermediate.dense, layer.output.dense) for layer in model.vit.encoder.layer]


class CompactViTForImageClassification(ViTForImageClassification):
    """Preserve ViT forward and state keys, with a saved FFN width for each layer.

    Use this class or load_compact_model() to reload compact checkpoints. The
    ordinary ViT class assumes a single intermediate_size for every layer.
    """

    def __init__(self, config):
        widths = getattr(config, "ffn_intermediate_sizes", None)
        if (
            not isinstance(widths, list)
            or len(widths) != config.num_hidden_layers
            or any(type(width) is not int or not 1 <= width <= config.intermediate_size for width in widths)
        ):
            raise ValueError("Compact configuration needs a valid ffn_intermediate_sizes list.")
        super().__init__(config)
        for layer, width in zip(self.vit.encoder.layer, widths):
            first, second = layer.intermediate.dense, layer.output.dense
            layer.intermediate.dense = nn.Linear(
                first.in_features, width, bias=first.bias is not None,
                device=first.weight.device, dtype=first.weight.dtype,
            )
            layer.output.dense = nn.Linear(
                width, second.out_features, bias=second.bias is not None,
                device=second.weight.device, dtype=second.weight.dtype,
            )
        self.post_init()


@torch.no_grad()
def select_groups(model, prune_fraction: float, min_width: int = 128) -> dict:
    """Rank all FFN groups globally, with stable ties and a per-layer floor."""
    if not math.isfinite(prune_fraction) or not 0 <= prune_fraction < 1:
        raise ValueError("prune_fraction must be finite and in [0, 1).")
    pairs = projections(model)
    widths = [first.out_features for first, _ in pairs]
    if type(min_width) is not int or not 1 <= min_width <= min(widths):
        raise ValueError("min_width must be between one and the smallest current FFN width.")
    total = sum(widths)
    target = round(total * prune_fraction)
    if target > sum(width - min_width for width in widths):
        raise ValueError("Requested pruning exceeds the capacity permitted by min_width.")
    candidates = []
    for layer_index, (first, second) in enumerate(pairs):
        squared = first.weight.detach().float().square().sum(dim=1)
        squared += second.weight.detach().float().square().sum(dim=0)
        if first.bias is not None:
            squared += first.bias.detach().float().square()
        scores = squared.sqrt().cpu()
        if not torch.isfinite(scores).all():
            raise ValueError(f"Non-finite group score in layer {layer_index}.")
        candidates.extend((float(score), layer_index, index) for index, score in enumerate(scores))
    candidates.sort()  # Resolve equal scores by layer index, then neuron index.
    removed = [set() for _ in pairs]
    count = 0
    for _, layer_index, index in candidates:
        if count == target:
            break
        if widths[layer_index] - len(removed[layer_index]) > min_width:
            removed[layer_index].add(index)
            count += 1
    if count != target:
        raise RuntimeError("Could not satisfy the requested pruning count.")
    return {
        "method": "one_shot_global_group_l2_magnitude",
        "group_definition": "concat(fc1_row, fc1_bias, fc2_column); fc2_bias_is_preserved",
        "requested_ffn_neuron_removal_fraction": prune_fraction,
        "achieved_ffn_neuron_removal_fraction": count / total,
        "original_neuron_count": total,
        "removed_neuron_count": count,
        "min_width": min_width,
        "layers": [
            {
                "layer": index, "original_width": width,
                "retained_width": width - len(removed[index]),
                "kept_indices": [j for j in range(width) if j not in removed[index]],
                "removed_indices": sorted(removed[index]),
            }
            for index, width in enumerate(widths)
        ],
    }


@torch.no_grad()
def compact_model(source, plan: dict):
    """Build a separate, physically smaller model. Never change source weights."""
    source_pairs = projections(source)
    if len(plan["layers"]) != len(source_pairs):
        raise ValueError("Pruning plan block count differs from model.")
    for layer_index, ((first, _), entry) in enumerate(zip(source_pairs, plan["layers"])):
        keep = entry["kept_indices"]
        remove = entry["removed_indices"]
        if (
            entry["layer"] != layer_index or entry["original_width"] != first.out_features
            or len(keep) != entry["retained_width"] or not keep
            or keep != sorted(set(keep)) or remove != sorted(set(remove))
            or set(keep) & set(remove)
            or sorted(keep + remove) != list(range(first.out_features))
        ):
            raise ValueError(f"Invalid neuron partition for layer {layer_index}.")
    config = copy.deepcopy(source.config)
    config.ffn_intermediate_sizes = [entry["retained_width"] for entry in plan["layers"]]
    config.pruning_method = plan["method"]
    compact = CompactViTForImageClassification(config)
    source_parameter = next(source.parameters())
    compact.to(device=source_parameter.device, dtype=source_parameter.dtype)
    state = dict(source.state_dict())
    for entry in plan["layers"]:
        prefix = f"vit.encoder.layer.{entry['layer']}."
        index = torch.tensor(entry["kept_indices"], dtype=torch.long, device=source_parameter.device)
        for name in ("intermediate.dense.weight", "intermediate.dense.bias"):
            if prefix + name in state:
                state[prefix + name] = state[prefix + name].index_select(0, index)
        name = prefix + "output.dense.weight"
        state[name] = state[name].index_select(1, index)
    compact.load_state_dict(state, strict=True)
    compact.requires_grad_(False)
    return compact.eval()


@torch.no_grad()
def masked_reference(source, plan: dict):
    """Dense reference after deleting the SAME nonzero groups, before compaction.

    Equality is checked against this masked model, not the original teacher.
    Deleting nonzero groups is lossy; compaction must add no further change.
    """
    reference = copy.deepcopy(source)
    for entry, (first, second) in zip(plan["layers"], projections(reference)):
        index = torch.tensor(entry["removed_indices"], dtype=torch.long, device=first.weight.device)
        first.weight.index_fill_(0, index, 0)
        if first.bias is not None:
            first.bias.index_fill_(0, index, 0)
        second.weight.index_fill_(1, index, 0)
    return reference.eval()


def load_compact_model(model_dir: str | Path, device: str = "cpu"):
    model_dir = Path(model_dir).resolve()
    for name in ("config.json", "model.safetensors"):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(model_dir / name)
    config = ViTConfig.from_pretrained(str(model_dir), local_files_only=True)
    model, info = CompactViTForImageClassification.from_pretrained(
        str(model_dir), config=config, local_files_only=True, use_safetensors=True,
        output_loading_info=True, ignore_mismatched_sizes=False,
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise RuntimeError(f"Compact checkpoint did not load exactly: {info}")
    model.to(device).requires_grad_(False)
    return model.eval()
