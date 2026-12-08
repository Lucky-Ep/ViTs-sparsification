"""Compare independent, unrecovered one-shot pruning runs with the dense teacher."""

import argparse
import hashlib
import json
import platform
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path

import torch
import transformers
from PIL import Image

from pruning import compact_model, load_compact_model, masked_reference, projections, select_groups
from teacher import DEFAULT_MODEL_DIR, load_teacher


HERE = Path(__file__).resolve().parent
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def file_hash(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def model_stats(model):
    return {
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "parameter_bytes": sum(parameter.numel() * parameter.element_size() for parameter in model.parameters()),
        "ffn_widths": [first.out_features for first, _ in projections(model)],
    }


def top3(logits, config):
    probabilities = logits.float().softmax(-1)
    values, indices = probabilities.topk(min(3, config.num_labels))
    return [
        {"class_id": int(index), "label": config.id2label[int(index)], "probability": float(value)}
        for value, index in zip(values, indices)
    ]


@torch.no_grad()
def infer(model, pixels, batch_size):
    outputs = []
    device = next(model.parameters()).device
    for batch in pixels.split(batch_size):
        logits = model(pixel_values=batch.to(device)).logits.cpu()
        if not torch.isfinite(logits).all():
            raise RuntimeError("Non-finite logits.")
        outputs.append(logits)
    return torch.cat(outputs)


@torch.no_grad()
def local_timing(model, pixels, repeats):
    if repeats == 0:
        return None
    device = next(model.parameters()).device
    sample = pixels[:1].to(device)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    for _ in range(3):
        model(pixel_values=sample)
    synchronize()
    times = []
    for _ in range(repeats):
        synchronize()
        start = time.perf_counter()
        model(pixel_values=sample)
        synchronize()
        times.append((time.perf_counter() - start) * 1000)
    return {
        "scope": "local_forward_only_shared_process_not_deployment_benchmark",
        "batch_size": 1, "warmup_runs": 3, "measured_runs": repeats,
        "median_ms": statistics.median(times), "minimum_ms": min(times),
        "excludes": ["image_loading", "preprocessing", "host_to_device_copy"],
    }


def run(args):
    if args.batch_size < 1 or args.timing_runs < 0 or args.threads < 1:
        raise ValueError("Batch size and threads must be positive; timing runs must be nonnegative.")
    if len(set(args.ratios)) != len(args.ratios) or any(not 0 <= value < 1 for value in args.ratios):
        raise ValueError("Ratios must be distinct finite values in [0, 1).")
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    model_dir = args.model_dir.resolve()
    source_hashes = {
        name: file_hash(model_dir / name)
        for name in ("config.json", "model.safetensors", "preprocessor_config.json")
    }
    bundle = load_teacher(model_dir, device=args.device)
    teacher = bundle.model
    paths = args.image or sorted(path for path in args.image_dir.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError("No images found. Supply --image or place images in --image-dir.")
    images = []
    for path in paths:
        with Image.open(path) as image:
            images.append(image.convert("RGB"))
    pixels = bundle.processor(images=images, return_tensors="pt")["pixel_values"]
    baseline_logits = infer(teacher, pixels, args.batch_size)
    baseline = model_stats(teacher)
    baseline["safetensors_bytes"] = (model_dir / "model.safetensors").stat().st_size
    baseline["local_forward_timing"] = local_timing(teacher, pixels, args.timing_runs)
    print(f"Dense teacher: {baseline['parameter_count']:,} parameters")
    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "status": "running", "accuracy_evaluated": False,
        "scope": "one_shot_structural_magnitude_pruning_before_recovery",
        "training_performed": False,
        "source_model_dir": str(model_dir), "source_sha256": source_hashes,
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "device": str(next(teacher.parameters()).device),
            "cpu_threads": torch.get_num_threads(), "processor": platform.processor(),
        },
        "baseline": baseline,
        "images": [{"path": str(path.resolve()), "baseline_top3": top3(row, teacher.config)} for path, row in zip(paths, baseline_logits)],
        "variants": [],
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for ratio in args.ratios:
        plan = select_groups(teacher, ratio, min_width=args.min_width)
        compact = compact_model(teacher, plan)
        compact_logits = infer(compact, pixels, args.batch_size)
        reference = masked_reference(teacher, plan)
        masked_logits = infer(reference, pixels, args.batch_size)
        # Compare against the masked model; original teacher predictions may change.
        torch.testing.assert_close(compact_logits, masked_logits, rtol=1e-4, atol=1e-5)
        compact_difference = float((compact_logits - masked_logits).abs().max())
        del reference
        artifact_dir = args.output_dir / f"ffn_removed_{ratio * 100:g}pct"
        artifact_dir.mkdir(parents=True, exist_ok=True)
        compact.save_pretrained(artifact_dir, safe_serialization=True)
        bundle.processor.save_pretrained(artifact_dir)
        (artifact_dir / "pruning_manifest.json").write_text(
            json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        reloaded = load_compact_model(artifact_dir, device=args.device)
        reloaded_logits = infer(reloaded, pixels, args.batch_size)
        torch.testing.assert_close(compact_logits, reloaded_logits, rtol=1e-5, atol=1e-6)
        stats = model_stats(compact)
        stats.update({
            "requested_ffn_neuron_removal_fraction": ratio,
            "achieved_ffn_neuron_removal_fraction": plan["achieved_ffn_neuron_removal_fraction"],
            "removed_neuron_count": plan["removed_neuron_count"],
            "whole_model_parameter_reduction_fraction": 1 - stats["parameter_count"] / baseline["parameter_count"],
            "safetensors_bytes": (artifact_dir / "model.safetensors").stat().st_size,
            "artifact_dir": str(artifact_dir.resolve()),
            "min_width": args.min_width,
            "compact_vs_masked_max_abs_logit_difference": compact_difference,
            "save_reload_max_abs_logit_difference": float((compact_logits - reloaded_logits).abs().max()),
            "local_forward_timing": local_timing(compact, pixels, args.timing_runs),
            "predictions": [
                {
                    "path": str(path.resolve()), "top3": top3(row, teacher.config),
                    "same_top1_as_teacher": bool(row.argmax() == original.argmax()),
                    "max_abs_logit_change_from_teacher": float((row - original).abs().max()),
                }
                for path, row, original in zip(paths, compact_logits, baseline_logits)
            ],
            "checks": {"masked_vs_compact_equivalence": True, "save_reload_equivalence": True},
        })
        expected_removed_parameters = plan["removed_neuron_count"] * (2 * teacher.config.hidden_size + 1)
        if baseline["parameter_count"] - stats["parameter_count"] != expected_removed_parameters:
            raise RuntimeError("Parameter reduction differs from the planned FFN group removal.")
        report["variants"].append(stats)
        print(f"\nRemove {ratio:.0%} FFN neurons: {stats['parameter_count']:,} parameters "
              f"({stats['whole_model_parameter_reduction_fraction']:.2%} whole-model reduction)")
        print(f"FFN widths: {stats['ffn_widths']}")
        for original, prediction in zip(report["images"], stats["predictions"]):
            before, after = original["baseline_top3"][0], prediction["top3"][0]
            print(f"  {Path(prediction['path']).name}: "
                  f"{before['label']} ({before['probability']:.2%}) -> "
                  f"{after['label']} ({after['probability']:.2%})")
        del compact, reloaded
    torch.testing.assert_close(baseline_logits, infer(teacher, pixels, args.batch_size), rtol=0, atol=0)
    if source_hashes != {name: file_hash(model_dir / name) for name in source_hashes}:
        raise RuntimeError("Source checkpoint files changed.")
    report["status"] = "passed"
    report["checks"] = {"teacher_outputs_unchanged": True, "source_files_unchanged": True}
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("\nPASS: compaction and save/reload checks passed. No recovery training or accuracy evaluation.")
    print(f"Report: {args.report.resolve()}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.3, 0.5])
    parser.add_argument("--min-width", type=int, default=128)
    parser.add_argument("--image-dir", type=Path, default=HERE / "sample_images")
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument("--batch-size", type=int, default=2, help="All images are processed; this controls chunk size only.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--timing-runs", type=int, default=20, help="Set to zero to skip local forward timing.")
    parser.add_argument("--output-dir", type=Path, default=HERE / "artifacts" / "one_shot")
    parser.add_argument("--report", type=Path, default=HERE / "reports" / "one_shot_pruning.json")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
