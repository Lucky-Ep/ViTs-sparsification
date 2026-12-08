"""Compare ISTA reconstruction with fixed-width magnitude pruning."""

import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # Reuse the project's checkpoint and data helpers.

from evaluate_cifar10 import evaluate_loader
from iterative_pruning import compact_preserving_rng
from pruning import projections
from recovery import ProcessorCollator, stratified_split
from run_iterative import save_and_verify, write_json
from run_one_shot import file_hash, infer, model_stats
from soft_threshold import group_norms
from sparsity_diagnostics import ValidationImages, diagnostic_indices
from sparse_fit import atom_gram, choose_support, reconstruction_metrics, refit_gates
from teacher import DEFAULT_MODEL_DIR, load_teacher


@torch.inference_mode()
def collect_gram(model, block, loader, expected_samples, *, measure_accuracy=False):
    layer = model.vit.encoder.layer[block]
    weight = layer.output.dense.weight
    width = weight.shape[1]
    cross = torch.zeros((width, width), dtype=torch.float64, device=weight.device)
    tokens = images = 0

    def collect(_module, _inputs, activation):
        nonlocal tokens, images
        flat = activation.reshape(-1, width).double()
        cross.addmm_(flat.T, flat)
        tokens += flat.shape[0]
        images += activation.shape[0]

    handle = layer.intermediate.register_forward_hook(collect)
    try:
        if measure_accuracy:
            metrics = evaluate_loader(model, loader, num_classes=model.config.num_labels,
                                      expected_samples=expected_samples, progress_every=0)
        else:
            for batch in loader:
                model(pixel_values=batch["pixel_values"].to(weight.device))
            metrics = None
    finally:
        handle.remove()
    if images != expected_samples or not tokens:
        raise RuntimeError(f"Expected activations from {expected_samples} images, saw {images}.")
    gram = atom_gram(cross / tokens, weight)
    if not torch.isfinite(gram).all():
        raise RuntimeError("FFN activation statistics are non-finite.")
    return gram, tokens, metrics


@torch.no_grad()
def compact_with_gates(teacher, block, keep, gates, method):
    widths = [first.out_features for first, _ in projections(teacher)]
    if len(gates) != widths[block] or not torch.isfinite(gates).all():
        raise ValueError("Gate vector does not match the target FFN.")
    entries = []
    for index, width in enumerate(widths):
        retained = list(keep) if index == block else list(range(width))
        removed = sorted(set(range(width)) - set(retained))
        entries.append({"layer": index, "original_width": width, "retained_width": len(retained),
                        "kept_indices": retained, "removed_indices": removed})
    if any(float(gates[index]) != 0 for index in entries[block]["removed_indices"]):
        raise ValueError("All removed gates must be zero before compaction.")
    plan = {"method": method, "layers": entries, "target_block": block, "kept_gates": gates[keep].tolist(),
            "removed_neuron_count": widths[block] - len(keep), "original_neuron_count": sum(widths)}
    compact = compact_preserving_rng(teacher, plan)
    output_weight = projections(compact)[block][1].weight
    output_weight.mul_(gates[keep].to(output_weight)[None, :])
    return compact, plan


def check_compaction(teacher, compact, block, gates, pixels):
    def apply_gates(_module, _inputs, activation):
        return activation * gates.to(activation)

    handle = teacher.vit.encoder.layer[block].intermediate.register_forward_hook(apply_gates)
    try:
        expected = infer(teacher, pixels, 2)
    finally:
        handle.remove()
    actual = infer(compact, pixels, 2)
    torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    return float((actual - expected).abs().max())


def magnitude_support(model, block, keep):
    scores = group_norms(model)[block]["group_l2"].cpu()
    return torch.argsort(scores, stable=True)[-keep:].sort().values.tolist()


def run_sequential(args, teacher, processor, calibration_loader, validation_loader, output, report):
    """Each method calibrates the next FFN on its own partially compacted prefix."""
    calibration_count = len(calibration_loader.dataset)
    validation_count = len(validation_loader.dataset)
    evaluation = dict(num_classes=teacher.config.num_labels, expected_samples=validation_count, progress_every=0)
    initial_stats = model_stats(teacher)
    report["teacher"] = {"model": initial_stats,
                         "heldout_classification": evaluate_loader(teacher, validation_loader, **evaluation)}
    pixels = next(iter(validation_loader))["pixel_values"][:2]
    report_path = output / "report.json"
    for name in ("magnitude", "magnitude_refit", "ista_refit"):
        current = teacher
        layer_entries = []
        result = {"method": name, "status": "running", "blocks": []}
        report["results"].append(result)
        for block in range(teacher.config.num_hidden_layers):
            started = perf_counter()
            calibration_gram, calibration_tokens, _ = collect_gram(
                current, block, calibration_loader, calibration_count)
            if name == "ista_refit":
                keep, fit = choose_support(calibration_gram, args.keep, lambda_ratio=args.lambda_ratio, steps=args.ista_steps)
            else:
                keep = magnitude_support(current, block, args.keep)
                fit = None
            if name == "magnitude":
                gates = torch.zeros(calibration_gram.shape[0], dtype=torch.float64)
                gates[keep] = 1.0
            else:
                gates = refit_gates(calibration_gram, keep, steps=args.refit_steps)
            fit_seconds = perf_counter() - started

            heldout_gram, heldout_tokens, before = collect_gram(
                current, block, validation_loader, validation_count, measure_accuracy=True)
            compact, plan = compact_with_gates(current, block, keep, gates, name)
            delta = check_compaction(current, compact, block, gates, pixels)
            entry = {**plan["layers"][block], "kept_gates": plan["kept_gates"]}
            layer_entries.append(entry)
            deployed_gates = gates.float().double()
            heldout_error = reconstruction_metrics(heldout_gram, deployed_gates, teacher.config.hidden_size)
            result["blocks"].append({**entry, "ista": fit, "calibration_seconds_including_fit": fit_seconds,
                                     "calibration_tokens": calibration_tokens, "heldout_tokens": heldout_tokens,
                                     "calibration_layer_error": reconstruction_metrics(
                                         calibration_gram, deployed_gates, teacher.config.hidden_size),
                                     "heldout_layer_error": heldout_error,
                                     "heldout_classification_before_block": before,
                                     "nonzero_gate_count": int(torch.count_nonzero(deployed_gates)),
                                     "compaction_max_logit_difference": delta})
            current = compact
            write_json(report_path, report)
            print(f"{name:16s} block {block:02d} | local relative MSE={heldout_error['relative_mse']} | "
                  f"top-1 before this block={before['top1_accuracy_percent']:.2f}%", flush=True)

        stats = model_stats(current)
        expected_widths = [args.keep] * teacher.config.num_hidden_layers
        if stats["ffn_widths"] != expected_widths:
            raise RuntimeError(f"Final FFN widths differ from the requested widths for {name}.")
        original_count = sum(initial_stats["ffn_widths"])
        final_plan = {"method": name, "layers": layer_entries, "original_neuron_count": original_count,
                      "removed_neuron_count": original_count - sum(expected_widths)}
        metrics = evaluate_loader(current, validation_loader, **evaluation)
        checkpoint = output / name
        reload_delta = save_and_verify(current, processor, checkpoint, final_plan, pixels, args.device)
        result.update(status="completed", model=stats, checkpoint=str(checkpoint),
                      heldout_classification=metrics, reload_max_logit_difference=reload_delta)
        write_json(report_path, report)
        print(f"{name:16s} FINAL | top-1={metrics['top1_accuracy_percent']:.2f}% | "
              f"parameters={stats['parameter_count']:,}", flush=True)


def run(args):
    model_dir = args.model_dir.resolve()
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    original_width = config["intermediate_size"]
    if not 0 <= args.block < config["num_hidden_layers"] or not 1 <= args.keep < original_width:
        raise ValueError(f"Block must exist and keep must be in [1, {original_width - 1}].")
    if min(args.ista_steps, args.refit_steps, args.batch_size, args.threads) < 1 or args.seed < 0:
        raise ValueError("Steps, batch size and threads must be positive and seed must be nonnegative.")
    if not (0 < args.lambda_ratio < 1 and 1 <= args.calibration_per_class <= 4500
            and 1 <= args.validation_per_class <= 500):
        raise ValueError("Invalid lambda ratio, calibration count or validation count.")
    blocks = list(range(config["num_hidden_layers"])) if args.all_blocks else [args.block]
    scope = "all_blocks" if args.all_blocks else f"block{args.block:02d}"
    run_name = f"{scope}_keep{args.keep}_seed{args.seed}"
    output = (args.output_dir or HERE / "artifacts" / run_name).resolve()
    settings = {"block_zero_based": None if args.all_blocks else args.block, "blocks_zero_based": blocks,
                "original_width": original_width, "keep": args.keep,
                "removed_ffn_neurons": len(blocks) * (original_width - args.keep), "seed": args.seed, "device": args.device,
                "calibration_per_class": args.calibration_per_class, "validation_per_class": args.validation_per_class,
                "batch_size": args.batch_size, "ista_steps_per_trial": args.ista_steps, "refit_steps": args.refit_steps,
                "lambda_ratio_start": args.lambda_ratio, "output_dir": str(output)}
    if args.plan_only:
        print(json.dumps(settings, indent=2))
        return
    if model_dir.is_relative_to(output):
        raise ValueError("Output directory must not contain or replace the teacher checkpoint.")
    if output.exists():
        raise FileExistsError(f"Output already exists: {output}. Choose a new --output-dir.")

    torch.set_num_threads(args.threads)
    source_files = ("config.json", "model.safetensors", "preprocessor_config.json")
    hashes = {name: file_hash(model_dir / name) for name in source_files}
    bundle = load_teacher(model_dir, device=args.device)
    teacher = bundle.model
    dataset = CIFAR10(root=str(args.data_root.resolve()), train=True, download=False)
    if dataset.classes != [teacher.config.id2label[i] for i in range(teacher.config.num_labels)]:
        raise ValueError("Dataset and teacher label order differ.")
    training, validation = stratified_split(dataset.targets, 500, args.seed)
    calibration_ids = diagnostic_indices(dataset.targets, training, args.calibration_per_class, args.seed)
    validation_ids = diagnostic_indices(dataset.targets, validation, args.validation_per_class, args.seed)
    collate = ProcessorCollator(bundle.processor)
    calibration_loader = DataLoader(ValidationImages(dataset, calibration_ids), batch_size=args.batch_size,
                                    shuffle=False, num_workers=0, collate_fn=collate)
    validation_loader = DataLoader(ValidationImages(dataset, validation_ids), batch_size=args.batch_size,
                                   shuffle=False, num_workers=0, collate_fn=collate)
    output.mkdir(parents=True, exist_ok=False)
    report_path = output / "report.json"
    report = {"status": "running", "settings": settings, "teacher_source": str(model_dir),
              "teacher_sha256": hashes, "data_root": str(args.data_root.resolve()),
              "calibration_indices": calibration_ids, "heldout_indices": validation_ids,
              "official_test_used": False, "full_network_finetune_updates": 0,
              "layer_error_definition": "full-width FFN output before shared fc2 bias, averaged over all tokens",
              "results": []}
    if args.all_blocks:
        report["layer_inputs"] = "each method's own already-compacted upstream blocks"
    write_json(report_path, report)
    try:
        if args.all_blocks:
            run_sequential(args, teacher, bundle.processor, calibration_loader, validation_loader, output, report)
        else:
            run_single(args, teacher, bundle.processor, calibration_loader, validation_loader, output, report)
        if hashes != {name: file_hash(model_dir / name) for name in source_files}:
            raise RuntimeError("Source checkpoint changed during the experiment.")
        report["status"] = "completed"
    except Exception as exc:
        report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
        raise
    finally:
        write_json(report_path, report)
    print(f"Report: {report_path}", flush=True)


def run_single(args, teacher, processor, calibration_loader, validation_loader, output, report):
    calibration_ids = report["calibration_indices"]
    validation_ids = report["heldout_indices"]
    original_width = report["settings"]["original_width"]
    report_path = output / "report.json"
    started = perf_counter()
    print(f"Collecting frozen FFN activations from {len(calibration_ids)} calibration images...", flush=True)
    calibration_gram, report["calibration_tokens"], _ = collect_gram(
        teacher, args.block, calibration_loader, len(calibration_ids))
    report["calibration_seconds"] = perf_counter() - started
    started = perf_counter()
    ista_keep, report["ista"] = choose_support(calibration_gram, args.keep,
                                              lambda_ratio=args.lambda_ratio, steps=args.ista_steps)
    report["ista"]["seconds"] = perf_counter() - started
    magnitude_keep = magnitude_support(teacher, args.block, args.keep)
    magnitude_gates = torch.zeros(original_width, dtype=torch.float64)
    magnitude_gates[magnitude_keep] = 1.0
    candidates = [("magnitude", magnitude_keep, magnitude_gates),
                  ("magnitude_refit", magnitude_keep, refit_gates(calibration_gram, magnitude_keep, steps=args.refit_steps)),
                  ("ista_refit", ista_keep, refit_gates(calibration_gram, ista_keep, steps=args.refit_steps))]
    report["support_overlap_count"] = len(set(magnitude_keep) & set(ista_keep))

    print(f"Evaluating teacher and compact models on {len(validation_ids)} held-out images...", flush=True)
    heldout_gram, report["heldout_tokens"], teacher_metrics = collect_gram(
        teacher, args.block, validation_loader, len(validation_ids), measure_accuracy=True)
    report["teacher"] = {"model": model_stats(teacher), "heldout_classification": teacher_metrics}
    pixels = next(iter(validation_loader))["pixel_values"][:2]
    for name, keep, gates in candidates:
        compact, plan = compact_with_gates(teacher, args.block, keep, gates, name)
        delta = check_compaction(teacher, compact, args.block, gates, pixels)
        # Evaluate the same FP32 gates that were folded into the checkpoint.
        deployed_gates = gates.float().double()
        heldout_error = reconstruction_metrics(heldout_gram, deployed_gates, teacher.config.hidden_size)
        metrics = evaluate_loader(compact, validation_loader, num_classes=teacher.config.num_labels,
                                  expected_samples=len(validation_ids), progress_every=0)
        checkpoint = output / name
        reload_delta = save_and_verify(compact, processor, checkpoint, plan, pixels, args.device)
        report["results"].append({"method": name, "model": model_stats(compact), "kept_indices": keep,
                                  "nonzero_gate_count": int(torch.count_nonzero(deployed_gates)),
                                  "calibration_layer_error": reconstruction_metrics(calibration_gram, deployed_gates, teacher.config.hidden_size),
                                  "heldout_layer_error": heldout_error, "heldout_classification": metrics,
                                  "compaction_max_logit_difference": delta, "reload_max_logit_difference": reload_delta,
                                  "checkpoint": str(checkpoint)})
        write_json(report_path, report)
        print(f"{name:16s} held-out relative MSE={heldout_error['relative_mse']} | "
              f"top-1={metrics['top1_accuracy_percent']:.2f}%", flush=True)
        del compact


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_MODEL_DIR / "datasets" / "cifar10")
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--block", type=int, default=0, help="Zero-based encoder block index.")
    scope.add_argument("--all-blocks", action="store_true", help="Calibrate and compact all FFNs in encoder order.")
    parser.add_argument("--keep", type=int, default=384)
    parser.add_argument("--calibration-per-class", type=int, default=16)
    parser.add_argument("--validation-per-class", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lambda-ratio", type=float, default=0.05)
    parser.add_argument("--ista-steps", type=int, default=600)
    parser.add_argument("--refit-steps", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--plan-only", action="store_true", help="Read config and print settings without running the experiment.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
