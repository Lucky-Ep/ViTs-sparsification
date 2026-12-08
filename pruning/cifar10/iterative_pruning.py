"""Scheduling and provenance helpers for B: iterative FFN magnitude pruning."""

import hashlib
import math

import torch

from pruning import compact_model, projections, select_groups


def make_schedule(original_neurons, final_fraction, rounds, total_steps, min_remaining):
    """All targets refer to the INITIAL model; total_steps is NOT per round."""
    if not math.isfinite(final_fraction) or not 0 < final_fraction < 1:
        raise ValueError("Final removal fraction must be in (0, 1).")
    if rounds < 1 or total_steps < rounds:
        raise ValueError("Need at least one recovery update per round.")
    final_removed = round(original_neurons * final_fraction)
    if final_removed < rounds or final_removed > original_neurons - min_remaining:
        raise ValueError("Pruning target is incompatible with round count or minimum widths.")
    previous = 0
    result = []
    for index in range(1, rounds + 1):
        cumulative = round(final_removed * index / rounds)
        result.append({
            "round": index,
            "cumulative_removed_neurons": cumulative,
            "newly_removed_neurons": cumulative - previous,
            "remaining_neurons": original_neurons - cumulative,
            "cumulative_removal_fraction": cumulative / original_neurons,
            "recovery_steps": total_steps // rounds + int(index <= total_steps % rounds),
        })
        previous = cumulative
    return result


def plan_round(model, step, original_index_maps, min_width):
    """Recompute scores from the current RECOVERED model at each round."""
    current_count = sum(first.out_features for first, _ in projections(model))
    remove_count = step["newly_removed_neurons"]
    if sum(map(len, original_index_maps)) != current_count:
        raise ValueError("Original-neuron mapping no longer matches the compact model.")
    plan = select_groups(model, remove_count / current_count, min_width=min_width)
    if plan["removed_neuron_count"] != remove_count:
        raise RuntimeError("Rounded incremental pruning count differs from the schedule.")
    plan["method"] = "iterative_global_group_l2_magnitude"
    plan["round"] = step["round"]
    plan["schedule"] = step
    next_maps = []
    for entry, mapping in zip(plan["layers"], original_index_maps):
        if entry["original_width"] != len(mapping):
            raise ValueError("Per-layer original-neuron mapping has the wrong width.")
        entry["kept_initial_model_indices"] = [mapping[index] for index in entry["kept_indices"]]
        entry["removed_initial_model_indices"] = [mapping[index] for index in entry["removed_indices"]]
        next_maps.append(entry["kept_initial_model_indices"])
    return plan, next_maps


def compact_preserving_rng(model, plan):
    # Model constructors initialize CPU weights before loading the selected tensors.
    # Do not let those unused random initializations change training augmentations.
    with torch.random.fork_rng(devices=[]):
        return compact_model(model, plan)


class ContinuousBatches:
    """Keep a single shuffled data stream across structural changes and rounds."""

    def __init__(self, loader):
        if len(loader) < 1:
            raise ValueError("Training loader is empty.")
        self.loader = loader
        self.iterator = iter(loader)
        self.samples_seen = 0
        self.order_digest = hashlib.sha256()

    def __len__(self):
        return len(self.loader)

    def __iter__(self):
        return self

    def __next__(self):
        try:
            batch = next(self.iterator)
        except StopIteration:
            self.iterator = iter(self.loader)
            batch = next(self.iterator)
        indices = batch["indices"].cpu().numpy().astype("<i8")
        self.order_digest.update(indices.tobytes())
        self.samples_seen += len(indices)
        return batch

    @property
    def sample_order_sha256(self):
        return self.order_digest.hexdigest()
