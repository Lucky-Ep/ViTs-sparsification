"""Full fine-tuning recovery with labeled training batches, without distillation."""

import hashlib
import math
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def stratified_split(targets, validation_per_class=500, seed=0):
    """Reserve fixed training-set indices; never open the official test split."""
    targets = np.asarray(targets)
    rng = np.random.default_rng(seed)
    training, validation = [], []
    for label in sorted(set(targets.tolist())):
        indices = rng.permutation(np.flatnonzero(targets == label))
        if not 0 < validation_per_class < len(indices):
            raise ValueError("Validation count must leave training samples in every class.")
        validation.extend(indices[:validation_per_class].tolist())
        training.extend(indices[validation_per_class:].tolist())
    return sorted(training), sorted(validation)


class RecoveryImages(Dataset):
    def __init__(self, cifar, indices):
        self.cifar, self.indices = cifar, indices
        self.augment = transforms.Compose([
            transforms.RandomCrop(32, padding=4), transforms.RandomHorizontalFlip(),
        ])

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        original_index = self.indices[index]
        image = Image.fromarray(self.cifar.data[original_index]).convert("RGB")
        return self.augment(image), int(self.cifar.targets[original_index]), original_index


class ProcessorCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        images, labels, indices = zip(*batch)
        return {
            "pixel_values": self.processor(images=list(images), return_tensors="pt")["pixel_values"],
            "labels": torch.tensor(labels, dtype=torch.long),
            "indices": torch.tensor(indices, dtype=torch.long),
        }


def step_learning_rate(step, total_steps, warmup_steps, maximum):
    warmup_steps = min(warmup_steps, total_steps)
    if warmup_steps and step <= warmup_steps:
        return maximum * step / warmup_steps
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return maximum * (0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2)


def train_full_recovery(model, loader, *, steps, learning_rate=1e-4, weight_decay=0.01,
                        warmup_steps=10, progress_every=10, max_wall_seconds=None):
    """Train ALL remaining parameters for a fixed budget; final checkpoint only."""
    if steps < 1 or len(loader) < 1 or learning_rate <= 0 or weight_decay < 0 or warmup_steps < 0:
        raise ValueError("Invalid recovery budget, loader, learning rate, or weight decay.")
    started = time.perf_counter()
    model.requires_grad_(True)
    model.train()
    device = next(model.parameters()).device
    parameters = list(model.parameters())
    parameter_count = sum(parameter.numel() for parameter in parameters)
    optimizer = torch.optim.AdamW([
        {"params": [parameter for parameter in parameters if parameter.ndim >= 2], "weight_decay": weight_decay},
        {"params": [parameter for parameter in parameters if parameter.ndim < 2], "weight_decay": 0.0},
    ], lr=learning_rate)
    history, samples_seen = [], 0
    order_digest = hashlib.sha256()
    iterator = iter(loader)
    if max_wall_seconds is None:
        started = time.perf_counter()
    for step in range(1, steps + 1):
        if max_wall_seconds is not None and time.perf_counter() - started >= max_wall_seconds:
            break
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(loader)
            batch = next(iterator)
        pixels = batch["pixel_values"].to(device)
        labels = batch["labels"].to(device)
        order_digest.update(batch["indices"].cpu().numpy().astype("<i8").tobytes())
        lr = step_learning_rate(step, steps, warmup_steps, learning_rate)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        output = model(pixel_values=pixels, labels=labels)
        loss = output.loss
        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at recovery step {step}.")
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, max_norm=1.0, error_if_nonfinite=True)
        optimizer.step()
        samples_seen += len(labels)
        history.append({
            "step": step, "loss": float(loss.detach()), "learning_rate": lr,
            "gradient_norm_before_clipping": float(norm),
            "batch_correct_before_update": int((output.logits.detach().argmax(-1) == labels).sum()),
            "batch_size": len(labels),
        })
        if step == 1 or step % progress_every == 0 or step == steps:
            recent = history[-min(progress_every, len(history)):]
            print(f"  step {step}/{steps}: recent CE={sum(row['loss'] for row in recent)/len(recent):.4f}, "
                  f"lr={lr:.2g}, elapsed={time.perf_counter()-started:.1f}s", flush=True)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall_seconds = time.perf_counter() - started
    if any(not torch.isfinite(parameter).all() for parameter in parameters):
        raise RuntimeError("Non-finite parameters after recovery.")
    optimizer.zero_grad(set_to_none=True)
    model.eval().requires_grad_(False)
    if max_wall_seconds is not None:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall_seconds = time.perf_counter() - started
    return {
        "method": "full_fine_tuning_cross_entropy_only",
        "optimizer": "AdamW", "maximum_learning_rate": learning_rate,
        "weight_decay_matrix_parameters": weight_decay, "weight_decay_bias_and_norm": 0.0,
        "schedule": "linear_warmup_then_cosine_to_10pct", "warmup_steps": min(warmup_steps, steps),
        "gradient_clip_max_norm": 1.0, "precision": "float32",
        "steps": len(history), "samples_seen": samples_seen,
        "trainable_parameters_during_recovery": parameter_count,
        "sample_order_sha256": order_digest.hexdigest(), "wall_seconds": wall_seconds,
        "checkpoint_selection": "final_step_fixed_in_advance_no_external_image_selection",
        "history": history,
    }
