"""Evaluate the complete official CIFAR-10 test split without training."""

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10
from transformers import ViTImageProcessor

from pruning import load_compact_model
from run_one_shot import file_hash
from teacher import DEFAULT_MODEL_DIR, load_teacher


HERE = Path(__file__).resolve().parent


def requested_models(selection):
    return {
        "all": ["teacher", "a30", "a50"],  # Preserve the original A comparison command.
        "b": ["b30", "b50"],
        "c": ["c30", "c50"],
        "compare": ["teacher", "a30", "a50", "b30", "b50"],
    }.get(selection, [selection])


def checkpoint_path(name, stage, recovered_root, iterative_root, c_root=None):
    if name == "teacher":
        return DEFAULT_MODEL_DIR
    pct = 30 if name.endswith("30") else 50
    if name.startswith("c"):
        root = c_root or HERE / "artifacts" / "group_soft_threshold" / "rounds5_steps500_seed0"
        return root / f"ffn_removed_{pct}pct" / ("final" if stage == "recovered" else "final_pruned")
    if name.startswith("b"):
        return iterative_root / f"ffn_removed_{pct}pct" / ("final" if stage == "recovered" else "final_pruned")
    if stage == "recovered":
        return recovered_root / f"ffn_removed_{pct}pct_recovered"
    return HERE / "artifacts" / "one_shot" / f"ffn_removed_{pct}pct"


class TestCollator:
    def __init__(self, processor):
        self.processor = processor

    def __call__(self, batch):
        images, labels = zip(*batch)
        return {
            "pixel_values": self.processor(images=[image.convert("RGB") for image in images], return_tensors="pt")["pixel_values"],
            "labels": torch.tensor(labels, dtype=torch.long),
        }


@torch.inference_mode()
def evaluate_loader(model, loader, *, num_classes=10, expected_samples=None, progress_every=50):
    model.eval()
    device = next(model.parameters()).device
    confusion = torch.zeros(num_classes, num_classes, dtype=torch.long)
    loss_sum, count = 0.0, 0
    started = time.perf_counter()
    for step, batch in enumerate(loader, 1):
        labels = batch["labels"].to(device)
        logits = model(pixel_values=batch["pixel_values"].to(device)).logits
        if logits.shape != (len(labels), num_classes) or not torch.isfinite(logits).all():
            raise RuntimeError("Invalid test logits.")
        loss_sum += float(F.cross_entropy(logits, labels, reduction="sum"))
        predictions = logits.argmax(dim=-1).cpu()
        flat_indices = batch["labels"].cpu() * num_classes + predictions
        confusion += torch.bincount(flat_indices, minlength=num_classes**2).reshape(num_classes, num_classes)
        count += len(labels)
        if progress_every and (step % progress_every == 0 or step == len(loader)):
            print(f"  evaluated {count} images; top1={int(confusion.diag().sum()) / count:.2%}", flush=True)
    if count == 0 or (expected_samples is not None and count != expected_samples):
        raise RuntimeError(f"Expected {expected_samples} samples, evaluated {count}.")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    correct = int(confusion.diag().sum())
    return {
        "evaluated_samples": count, "correct": correct,
        "top1_accuracy": correct / count, "top1_accuracy_percent": 100 * correct / count,
        "mean_cross_entropy": loss_sum / count,
        "confusion_matrix_rows_true_columns_predicted": confusion.tolist(),
        "evaluation_wall_seconds_including_preprocessing": time.perf_counter() - started,
    }


def run(args):
    if args.batch_size < 1 or args.threads < 1:
        raise ValueError("Batch size and thread count must be positive.")
    torch.set_num_threads(args.threads)
    device = args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    if torch.device(device).type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA requested but torch={torch.__version__} cannot use CUDA. "
            "Install pruning/cifar10/requirements-cuda.txt; evaluation was not started."
        )
    custom_checkpoint = getattr(args, "checkpoint", None)
    if custom_checkpoint is None:
        checkpoints = {name: checkpoint_path(name, args.stage, args.recovered_root, args.iterative_root,
                                             getattr(args, "c_root", None)) for name in requested_models(args.model)}
        report_name = f"cifar10_test_{args.model}_{args.stage}.json"
    else:
        checkpoint = custom_checkpoint.resolve()
        checkpoints = {checkpoint.name: checkpoint}
        report_name = f"cifar10_test_{checkpoint.name}_as_saved.json"
    # Fail before an expensive test run if any requested model has not been trained yet.
    for name, checkpoint in checkpoints.items():
        for filename in ("config.json", "model.safetensors", "preprocessor_config.json"):
            if not (checkpoint / filename).is_file():
                raise FileNotFoundError(f"{name} checkpoint is not ready: {checkpoint / filename}")
    dataset = CIFAR10(root=str(args.data_root.resolve()), train=False, download=False)
    if len(dataset) != 10000:
        raise ValueError("Expected the complete 10,000-image official CIFAR-10 test split.")
    report = {
        "status": "running", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "CIFAR-10", "split": "official_test", "dataset_samples": len(dataset),
        "training_performed": False, "augmentation": False,
        "data_root": str(args.data_root.resolve()), "device": device,
        "batch_size": args.batch_size, "cpu_threads": args.threads,
        "pruned_model_stage": args.stage if custom_checkpoint is None else "as_saved", "results": [],
    }
    destination = args.report or HERE / "reports" / report_name
    for name, checkpoint in checkpoints.items():
        is_teacher = custom_checkpoint is None and name == "teacher"
        if is_teacher:
            bundle = load_teacher(checkpoint, device=device)
            model, processor = bundle.model, bundle.processor
        else:
            model = load_compact_model(checkpoint, device=device)
            processor = ViTImageProcessor.from_pretrained(str(checkpoint), local_files_only=True)
        if dataset.classes != [model.config.id2label[i] for i in range(10)]:
            raise ValueError("Model label order differs from CIFAR-10.")
        hashes = {key: file_hash(checkpoint / key) for key in ("config.json", "model.safetensors", "preprocessor_config.json")}
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, drop_last=False,
                            num_workers=0, collate_fn=TestCollator(processor))
        print(f"\n{name}: official CIFAR-10 test split, 10000 images, device={device}", flush=True)
        metrics = evaluate_loader(model, loader, expected_samples=10000)
        if hashes != {key: file_hash(checkpoint / key) for key in hashes}:
            raise RuntimeError("Checkpoint changed during evaluation.")
        metrics.update({"model": name, "checkpoint": str(checkpoint.resolve()), "source_sha256": hashes,
                        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
                        "complete_official_test_set": True})
        manifest = checkpoint / "pruning_manifest.json"
        if custom_checkpoint is not None:
            metrics["ffn_widths"] = model.config.ffn_intermediate_sizes
        elif name.startswith("c") and manifest.is_file():
            pruning = json.loads(manifest.read_text(encoding="utf-8"))
            metrics["requested_final_ffn_removal_fraction"] = pruning.get("requested_final_fraction")
            metrics["achieved_ffn_removal_fraction"] = pruning.get("achieved_initial_ffn_removal_fraction")
            metrics["ffn_widths"] = model.config.ffn_intermediate_sizes
        report["results"].append(metrics)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(f"RESULT {name}: correct={metrics['correct']}/10000, "
              f"top1={metrics['top1_accuracy_percent']:.2f}%, CE={metrics['mean_cross_entropy']:.4f}", flush=True)
        del model, processor, loader
        if is_teacher:
            del bundle
    report["status"] = "passed"
    destination.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"\nReport: {destination.resolve()}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--model", choices=["teacher", "a30", "a50", "b30", "b50", "c30", "c50", "all", "b", "c", "compare"], default="all")
    selection.add_argument("--checkpoint", type=Path, help="Evaluate a compact checkpoint directory as saved.")
    parser.add_argument("--stage", choices=["recovered", "pruned"], default="recovered")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_MODEL_DIR / "datasets" / "cifar10")
    parser.add_argument("--recovered-root", type=Path, default=HERE / "artifacts" / "one_shot_recovery" / "steps100_seed0")
    parser.add_argument("--iterative-root", type=Path, default=HERE / "artifacts" / "iterative_magnitude" / "rounds2_steps100_seed0")
    parser.add_argument("--c-root", type=Path, default=HERE / "artifacts" / "group_soft_threshold" / "rounds5_steps500_seed0")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--report", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
