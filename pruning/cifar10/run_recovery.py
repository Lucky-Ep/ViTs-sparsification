"""Recover one-shot compact checkpoints and compare the two external test images."""

import argparse
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import transformers
from PIL import Image
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from pruning import load_compact_model
from recovery import ProcessorCollator, RecoveryImages, stratified_split, train_full_recovery
from run_one_shot import IMAGE_SUFFIXES, file_hash, infer, model_stats, top3
from teacher import DEFAULT_MODEL_DIR, load_teacher


HERE = Path(__file__).resolve().parent


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def run(args):
    if args.steps < 1 or args.batch_size < 1 or args.threads < 1:
        raise ValueError("Steps, batch size, and CPU thread count must be positive.")
    if not args.ratios or len(set(args.ratios)) != len(args.ratios):
        raise ValueError("Provide distinct pruning ratios.")
    if any(not 0 < ratio < 1 for ratio in args.ratios):
        raise ValueError("Pruning ratios must be in (0, 1).")
    torch.set_num_threads(args.threads)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    output_dir = args.output_dir or HERE / "artifacts" / "one_shot_recovery" / f"steps{args.steps}_seed{args.seed}"
    output_dir = output_dir.resolve()
    sources = [(ratio, args.pruned_dir.resolve() / f"ffn_removed_{ratio*100:g}pct") for ratio in args.ratios]
    protected_dirs = [args.model_dir.resolve()] + [path for _, path in sources]
    if output_dir == args.model_dir.resolve() or any(
        output_dir == path or output_dir.is_relative_to(path) for _, path in sources
    ):
        raise ValueError("Recovery output must be outside the source checkpoint directories.")
    source_hashes = {
        str(path / name): file_hash(path / name)
        for path in protected_dirs
        for name in ("config.json", "model.safetensors", "preprocessor_config.json")
    }
    # Only official TRAINING data are opened; the official test split is untouched.
    cifar = CIFAR10(root=str(args.data_root.resolve()), train=True, download=False)
    train_indices, validation_indices = stratified_split(cifar.targets, validation_per_class=500, seed=args.seed)
    bundle = load_teacher(args.model_dir, device=device)
    if cifar.classes != [bundle.model.config.id2label[i] for i in range(10)]:
        raise ValueError("Dataset label order differs from the teacher.")
    paths = sorted(path for path in args.image_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
    if len(paths) != 2:
        raise ValueError("This first recovery experiment expects exactly two external test images.")
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    pixels = bundle.processor(images=images, return_tensors="pt")["pixel_values"]
    teacher_logits = infer(bundle.model, pixels, batch_size=2)
    report = {
        "status": "running", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "fixed_budget_recovery_pilot_with_two_external_image_checks",
        "dataset_accuracy_evaluated": False, "official_test_split_used": False,
        "external_images_used_for_training_or_checkpoint_selection": False,
        "source_sha256": source_hashes,
        "environment": {"torch": torch.__version__, "transformers": transformers.__version__, "device": device, "cpu_threads": args.threads},
        "data": {"dataset": "CIFAR-10", "root": str(args.data_root.resolve()),
                 "training_pool": len(train_indices), "reserved_validation": len(validation_indices),
                 "split_seed": args.seed, "validation_evaluated": False,
                 "augmentation": "RandomCrop(32,padding=4),RandomHorizontalFlip,checkpoint_image_processor",
                 "original_checkpoint_training_split_unknown": True},
        "teacher": model_stats(bundle.model),
        "images": [{"path": str(path.resolve()), "teacher_top3": top3(row, bundle.model.config)} for path, row in zip(paths, teacher_logits)],
        "variants": [],
    }
    write_json(output_dir / "training_split.json", {"seed": args.seed, "train_indices": train_indices, "reserved_validation_indices": validation_indices})
    write_json(args.report, report)
    for ratio, source in sources:
        print(f"\nRecovering {ratio:.0%} one-shot pruning on {device}: {args.steps} updates x {args.batch_size} images", flush=True)
        model = load_compact_model(source, device=device)
        before_stats = model_stats(model)
        before_logits = infer(model, pixels, batch_size=2)
        tracked_names = [
            "vit.encoder.layer.0.intermediate.dense.weight",
            "vit.encoder.layer.0.attention.attention.query.weight", "classifier.weight",
        ]
        before_weights = {name: model.state_dict()[name].detach().cpu().clone() for name in tracked_names}
        # Reset AFTER model loading so both variants get identical sampling/augmentation seeds.
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device.startswith("cuda"):
            torch.cuda.manual_seed_all(args.seed)
        loader = DataLoader(
            RecoveryImages(cifar, train_indices), batch_size=args.batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(args.seed), drop_last=True, num_workers=0,
            collate_fn=ProcessorCollator(bundle.processor),
        )
        training = train_full_recovery(
            model, loader, steps=args.steps, learning_rate=args.lr,
            weight_decay=args.weight_decay, warmup_steps=args.warmup_steps,
        )
        after_logits = infer(model, pixels, batch_size=2)
        after_stats = model_stats(model)
        if before_stats != after_stats:
            raise RuntimeError("Recovery changed the compact model structure or parameter count.")
        updates = {
            name: float((model.state_dict()[name].detach().cpu() - before_weights[name]).abs().max())
            for name in tracked_names
        }
        if not all(value > 0 for value in updates.values()):
            raise RuntimeError("Expected FFN, attention, and classifier updates during full fine-tuning.")
        destination = output_dir / f"ffn_removed_{ratio*100:g}pct_recovered"
        destination.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(destination, safe_serialization=True)
        bundle.processor.save_pretrained(destination)
        manifest = json.loads((source / "pruning_manifest.json").read_text(encoding="utf-8"))
        write_json(destination / "pruning_manifest.json", manifest)
        reloaded = load_compact_model(destination, device=device)
        reload_logits = infer(reloaded, pixels, batch_size=2)
        torch.testing.assert_close(after_logits, reload_logits, rtol=1e-5, atol=1e-6)
        for name, value in model.state_dict().items():
            if not torch.equal(value, reloaded.state_dict()[name]):
                raise RuntimeError(f"Saved weights changed on reload: {name}")
        predictions = []
        for path, before, after in zip(paths, before_logits, after_logits):
            prediction = {"path": str(path.resolve()), "before_top3": top3(before, model.config), "after_top3": top3(after, model.config)}
            predictions.append(prediction)
            old, new = prediction["before_top3"][0], prediction["after_top3"][0]
            print(f"  {path.name}: {old['label']} ({old['probability']:.2%}) -> {new['label']} ({new['probability']:.2%})", flush=True)
        variant = {
            "ffn_neuron_removal_fraction": ratio, "source_checkpoint": str(source),
            "recovered_checkpoint": str(destination), "model": after_stats,
            "safetensors_bytes": (destination / "model.safetensors").stat().st_size,
            "training": training, "predictions": predictions,
            "tracked_max_abs_weight_updates": updates,
            "checks": {"parameter_count_and_widths_unchanged": True, "all_saved_weights_identical_on_reload": True,
                       "save_reload_max_abs_logit_difference": float((after_logits-reload_logits).abs().max())},
        }
        report["variants"].append(variant)
        write_json(destination / "recovery_info.json", variant)
        write_json(args.report, report)
        del model, reloaded, loader
    if len({variant["training"]["sample_order_sha256"] for variant in report["variants"]}) != 1:
        raise RuntimeError("Variants saw different training sample orders.")
    for path, digest in source_hashes.items():
        if file_hash(Path(path)) != digest:
            raise RuntimeError(f"Source checkpoint changed: {path}")
    torch.testing.assert_close(teacher_logits, infer(bundle.model, pixels, batch_size=2), rtol=0, atol=0)
    report["status"] = "passed"
    report["checks"] = {"same_training_sample_order": True, "source_checkpoints_unchanged": True, "teacher_outputs_unchanged": True}
    write_json(args.report, report)
    print(f"\nPASS: recovery completed. Two-image comparison only; no dataset accuracy evaluated.\nReport: {args.report}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--pruned-dir", type=Path, default=HERE / "artifacts" / "one_shot")
    parser.add_argument("--data-root", type=Path, default=DEFAULT_MODEL_DIR / "datasets" / "cifar10")
    parser.add_argument("--image-dir", type=Path, default=HERE / "sample_images")
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.3, 0.5])
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--report", type=Path, default=HERE / "reports" / "one_shot_recovery.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
