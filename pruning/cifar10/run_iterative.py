"""B: prune and recover over multiple rounds. Training runs only when invoked."""

import argparse
import gc
import json
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from iterative_pruning import ContinuousBatches, compact_preserving_rng, make_schedule, plan_round
from pruning import load_compact_model, masked_reference, projections
from recovery import ProcessorCollator, RecoveryImages, stratified_split, train_full_recovery
from run_one_shot import file_hash, infer, model_stats
from teacher import DEFAULT_MODEL_DIR, load_teacher


HERE = Path(__file__).resolve().parent


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def resolve_schedule(args):
    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    original_width = config["intermediate_size"]
    if args.min_width < 1 or args.min_width > original_width:
        raise ValueError("Minimum width must be between one and the initial FFN width.")
    if args.batch_size < 1 or args.threads < 1 or not np.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Batch size, threads, and learning rate must be positive.")
    if not np.isfinite(args.weight_decay) or args.weight_decay < 0 or args.warmup_steps < 0:
        raise ValueError("Invalid weight decay or warmup budget.")
    if not args.ratios or len(set(args.ratios)) != len(args.ratios):
        raise ValueError("Provide distinct final pruning fractions.")
    original_count = original_width * config["num_hidden_layers"]
    schedules = [{"final_fraction": fraction, "rounds": make_schedule(
        original_count, fraction, args.rounds, args.total_steps,
        args.min_width * config["num_hidden_layers"],
    )} for fraction in args.ratios]
    return config, original_count, schedules


def save_and_verify(model, processor, destination, plan, check_pixels, device):
    destination.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(destination, safe_serialization=True)
    processor.save_pretrained(destination)
    write_json(destination / "pruning_manifest.json", plan)
    # Reload constructors also must not disturb the augmentation RNG stream.
    with torch.random.fork_rng(devices=[]):
        reloaded = load_compact_model(destination, device=device)
    for name, value in model.state_dict().items():
        if not torch.equal(value, reloaded.state_dict()[name]):
            raise RuntimeError(f"Checkpoint round-trip changed tensor: {name}")
    original_logits = infer(model, check_pixels, batch_size=2)
    reloaded_logits = infer(reloaded, check_pixels, batch_size=2)
    torch.testing.assert_close(original_logits, reloaded_logits, rtol=1e-4, atol=1e-5)
    return float((original_logits - reloaded_logits).abs().max())


def run(args):
    args.model_dir = args.model_dir.resolve()
    config, original_count, schedules = resolve_schedule(args)
    if args.plan_only:
        print(json.dumps({"training_executed": False, "device_when_training": args.device,
                          "total_recovery_steps_per_variant": args.total_steps,
                          "original_neurons": original_count, "variants": schedules}, indent=2))
        return
    device = torch.device(args.device)
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("Choose cuda, cuda:N, or cpu explicitly.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(
            f"CUDA requested but torch={torch.__version__} cannot use CUDA. "
            "Install pruning/cifar10/requirements-cuda.txt. No CPU fallback or training was performed."
        )
    torch.set_num_threads(args.threads)
    run_name = f"rounds{args.rounds}_steps{args.total_steps}_seed{args.seed}"
    output = (args.output_dir or HERE / "artifacts" / "iterative_magnitude" / run_name).resolve()
    if output == args.model_dir:
        raise ValueError("Output directory must differ from the source checkpoint directory.")
    # Refuse silent replacement of a completed/partial B run.
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"B run directory already contains files: {output}. Choose another --output-dir.")
    report_path = args.report or HERE / "reports" / f"iterative_magnitude_{run_name}.json"
    hashes = {name: file_hash(args.model_dir / name) for name in ("config.json", "model.safetensors", "preprocessor_config.json")}
    cifar = CIFAR10(root=str(args.data_root.resolve()), train=True, download=False)
    train_indices, validation_indices = stratified_split(cifar.targets, validation_per_class=500, seed=args.seed)
    if args.batch_size > len(train_indices):
        raise ValueError("Batch size exceeds the training pool.")
    # Purely synthetic inputs check compaction, not external images or test labels.
    image_size = config["image_size"]
    height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
    check_pixels = torch.randn(2, config["num_channels"], height, width, generator=torch.Generator().manual_seed(712))
    report = {
        "status": "running", "method": "B_iterative_global_group_magnitude_pruning",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_model_dir": str(args.model_dir), "source_sha256": hashes,
        "run_name": run_name, "output_dir": str(output),
        "training_settings": {"rounds": args.rounds, "total_steps_per_variant": args.total_steps,
                              "batch_size": args.batch_size, "learning_rate": args.lr,
                              "weight_decay": args.weight_decay, "warmup_steps_each_round": args.warmup_steps,
                              "seed": args.seed, "min_width": args.min_width,
                              "optimizer_and_lr_restart_each_round": True},
        "data": {"training_pool": len(train_indices), "reserved_validation": len(validation_indices),
                 "official_test_used": False, "external_images_used": False,
                 "original_checkpoint_training_split_unknown": True},
        "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        "variants": [],
    }
    write_json(output / "training_split.json", {"seed": args.seed, "train_indices": train_indices, "reserved_validation_indices": validation_indices})
    write_json(report_path, report)
    for variant_schedule in schedules:
        fraction = variant_schedule["final_fraction"]
        bundle = load_teacher(args.model_dir, device=str(device))
        if cifar.classes != [bundle.model.config.id2label[index] for index in range(10)]:
            raise ValueError("Dataset and checkpoint labels differ.")
        current, processor = bundle.model, bundle.processor
        del bundle
        baseline_count = sum(parameter.numel() for parameter in current.parameters())
        original_maps = [list(range(first.out_features)) for first, _ in projections(current)]
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(args.seed)
        loader = DataLoader(
            RecoveryImages(cifar, train_indices), batch_size=args.batch_size, shuffle=True,
            generator=torch.Generator().manual_seed(args.seed), drop_last=True, num_workers=0,
            collate_fn=ProcessorCollator(processor),
        )
        stream = ContinuousBatches(loader)
        variant_dir = output / f"ffn_removed_{fraction*100:g}pct"
        variant = {"final_fraction": fraction, "rounds": [], "status": "running"}
        report["variants"].append(variant)
        for step in variant_schedule["rounds"]:
            last_round = step["round"] == args.rounds
            round_dir = variant_dir / f"round_{step['round']:02d}"
            pruned_path = variant_dir / "final_pruned" if last_round else round_dir / "pruned"
            recovered_path = variant_dir / "final" if last_round else round_dir / "recovered"
            print(f"\nB {fraction:.0%}, round {step['round']}/{args.rounds}: "
                  f"cumulative removal={step['cumulative_removal_fraction']:.2%}, recovery={step['recovery_steps']} steps", flush=True)
            plan, next_maps = plan_round(current, step, original_maps, args.min_width)
            compact = compact_preserving_rng(current, plan)
            reference = masked_reference(current, plan)
            torch.testing.assert_close(infer(compact, check_pixels, 2), infer(reference, check_pixels, 2), rtol=1e-4, atol=1e-5)
            del reference, current
            original_maps = next_maps
            before_stats = model_stats(compact)
            if sum(before_stats["ffn_widths"]) != step["remaining_neurons"]:
                raise RuntimeError("Cumulative neuron count does not match the initial-model target.")
            expected_count = baseline_count - step["cumulative_removed_neurons"] * (2 * config["hidden_size"] + 1)
            if before_stats["parameter_count"] != expected_count:
                raise RuntimeError("Parameter count differs from the pruning schedule.")
            before_reload_error = save_and_verify(compact, processor, pruned_path, plan, check_pixels, str(device))
            training = train_full_recovery(
                compact, stream, steps=step["recovery_steps"], learning_rate=args.lr,
                weight_decay=args.weight_decay, warmup_steps=args.warmup_steps,
            )
            if model_stats(compact) != before_stats:
                raise RuntimeError("Recovery changed the pruned structure.")
            reload_error = save_and_verify(compact, processor, recovered_path, plan, check_pixels, str(device))
            row = {**step, "model": before_stats, "training": training,
                   "pruned_checkpoint": str(pruned_path), "recovered_checkpoint": str(recovered_path),
                   "checks": {"compact_matches_masked": True, "structure_unchanged_during_recovery": True,
                              "pruned_reload_max_abs_difference": before_reload_error,
                              "recovered_reload_max_abs_difference": reload_error}}
            variant["rounds"].append(row)
            current = compact
            write_json(variant_dir / "iterative_info.json", variant)
            write_json(report_path, report)
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
        variant.update(status="passed", final_checkpoint=str(variant_dir / "final"),
                       final_model=model_stats(current), total_samples_seen=stream.samples_seen,
                       sample_order_sha256=stream.sample_order_sha256,
                       kept_initial_model_indices_per_layer=original_maps)
        if sum(row["training"]["steps"] for row in variant["rounds"]) != args.total_steps:
            raise RuntimeError("Recovery update budget was not matched.")
        write_json(variant_dir / "iterative_info.json", variant)
        write_json(report_path, report)
        del current, compact, loader, stream, processor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if len({variant["sample_order_sha256"] for variant in report["variants"]}) != 1:
        raise RuntimeError("B variants used different training sample orders.")
    if hashes != {name: file_hash(args.model_dir / name) for name in hashes}:
        raise RuntimeError("Source teacher checkpoint changed.")
    report["status"] = "passed"
    report["checks"] = {"source_unchanged": True, "matched_total_update_budget": True, "same_training_sample_order": True}
    write_json(report_path, report)
    write_json(output / "run_info.json", report)
    print(f"\nB completed. Test-set evaluation is a separate command.\nReport: {report_path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_MODEL_DIR / "datasets" / "cifar10")
    parser.add_argument("--ratios", type=float, nargs="+", default=[0.3, 0.5])
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--total-steps", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-steps", type=int, default=10)
    parser.add_argument("--min-width", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--plan-only", action="store_true", help="Print schedule only; never load models, train, or use CUDA.")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--report", type=Path)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
