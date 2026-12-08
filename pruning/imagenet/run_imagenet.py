"""Compare structured FFN pruning across DeiT-Tiny, Small and Base."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import sys
from time import perf_counter

import torch
import torch.nn.functional as F

from deit_models import CHECKPOINTS, load_deit
from imagenet_data import ROOT, cached_subset, check_access, make_loader
from ista import prune_ista, synchronize

sys.path.insert(0, str(ROOT.parent / "cifar10"))
from iterative_pruning import ContinuousBatches, compact_preserving_rng, make_schedule, plan_round
from pruning import load_compact_model, projections, select_groups
from recovery import train_full_recovery


@torch.inference_mode()
def evaluate(model, loader):
    device = next(model.parameters()).device
    model.eval()
    totals = torch.zeros(3, dtype=torch.float64, device=device)
    for batch in loader:
        labels = batch["labels"].to(device)
        logits = model(pixel_values=batch["pixel_values"].to(device)).logits
        top = logits.topk(5, dim=1).indices.eq(labels[:, None])
        totals[0] += top[:, 0].sum()
        totals[1] += top.any(dim=1).sum()
        totals[2] += F.cross_entropy(logits, labels, reduction="sum")
    count = len(loader.dataset)
    correct, correct5, loss = totals.tolist()
    return {"images": count, "top1_percent": 100 * correct / count,
            "top5_percent": 100 * correct5 / count, "mean_cross_entropy": loss / count}


def magnitude_recovery(model, method, dataset, args, device):
    widths = [first.out_features for first, _ in projections(model)]
    floor = args.min_width
    rounds = 1 if method == "a" else args.rounds
    schedule = make_schedule(sum(widths), args.prune_fraction, rounds,
                             args.recovery_steps, len(widths) * floor)
    maps = [list(range(width)) for width in widths]
    batches = ContinuousBatches(make_loader(dataset, args.batch_size, shuffle=True, seed=args.seed))
    history = []
    elapsed = 0.0
    for step in schedule:
        synchronize(device)
        start = perf_counter()
        if method == "a":
            plan = select_groups(model, args.prune_fraction, min_width=floor)
        else:
            plan, maps = plan_round(model, step, maps, floor)
        model = compact_preserving_rng(model, plan)
        synchronize(device)
        pruning_seconds = perf_counter() - start
        elapsed += pruning_seconds
        seconds_left = None
        if args.budget_seconds is not None:
            seconds_left = args.budget_seconds * step["round"] / rounds - elapsed
        if seconds_left is None or seconds_left > 0:
            recovery = train_full_recovery(model, batches, steps=step["recovery_steps"],
                                           learning_rate=args.recovery_lr, progress_every=100,
                                           max_wall_seconds=seconds_left)
        else:
            recovery = {"steps": 0, "samples_seen": 0, "wall_seconds": 0.0, "history": []}
        elapsed += recovery["wall_seconds"]
        history.append({"schedule": step, "pruning_seconds": pruning_seconds, "recovery": recovery,
                        "widths": [first.out_features for first, _ in projections(model)]})
        if seconds_left is not None:
            print(f"  round {step['round']}/{rounds} | {recovery['steps']} updates | "
                  f"{elapsed:.2f}s elapsed", flush=True)
    return model, history


def benchmark(args, device):
    methods = set(args.methods)
    validation = cached_subset("validation", args.eval_samples, args.seed, args.revision)
    validation_loader = make_loader(validation, args.batch_size)
    calibration_loader = None
    if "ista" in methods:
        calibration = cached_subset("train", args.calibration_samples, args.seed, args.revision)
        calibration_loader = make_loader(calibration, args.batch_size)
    recovery = None
    if methods & {"a", "b"}:
        recovery = cached_subset("train", args.recovery_samples, args.seed, args.revision)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ")
    output = args.output_dir or ROOT / "runs" / timestamp
    output.mkdir(parents=True, exist_ok=False)
    report = {"settings": vars(args), "device_name": (
        torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
    ), "results": []}
    for size in args.sizes:
        original = 12 * 4 * CHECKPOINTS[size][1]
        for method in args.methods:
            print(f"{size} | {method}", flush=True)
            torch.manual_seed(args.seed)
            model = load_deit(size, device)
            details = []
            pruning_seconds = recovery_seconds = 0.0
            if method in {"ista", "magnitude"}:
                synchronize(device)
                start = perf_counter()
                if method == "ista":
                    details = prune_ista(model, calibration_loader, args)
                else:
                    plan = select_groups(model, args.prune_fraction, min_width=args.min_width)
                    model = compact_preserving_rng(model, plan)
                synchronize(device)
                pruning_seconds = perf_counter() - start
            elif method in {"a", "b"}:
                model, details = magnitude_recovery(model, method, recovery, args, device)
                pruning_seconds = sum(row["pruning_seconds"] for row in details)
                recovery_seconds = sum(row["recovery"]["wall_seconds"] for row in details)

            start = perf_counter()
            metrics = evaluate(model, validation_loader)
            widths = [first.out_features for first, _ in projections(model)]
            result = {
                "size": size, "method": method, "widths": widths,
                "parameters": sum(parameter.numel() for parameter in model.parameters()),
                "removed_ffn_neurons": original - sum(widths),
                "removed_ffn_fraction": 1 - sum(widths) / original,
                "pruning_seconds": pruning_seconds, "recovery_seconds": recovery_seconds,
                "evaluation_seconds": perf_counter() - start, **metrics, "details": details,
            }
            if method == "b" and args.budget_seconds is not None:
                result.update(
                    budget_seconds=args.budget_seconds,
                    budget_delta_seconds=pruning_seconds + recovery_seconds - args.budget_seconds,
                    recovery_updates=sum(row["recovery"]["steps"] for row in details),
                    recovery_samples_seen=sum(row["recovery"]["samples_seen"] for row in details),
                )
            if args.save_models and method != "teacher":
                destination = output / f"{size}-{method}"
                model.save_pretrained(destination)
                result["checkpoint"] = str(destination)
            report["results"].append(result)
            report_path = output / "report.json"
            pending = report_path.with_suffix(".tmp")
            pending.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
            pending.replace(report_path)
            print(f"  top-1 {metrics['top1_percent']:.2f}% | "
                  f"top-5 {metrics['top5_percent']:.2f}% | "
                  f"{pruning_seconds:.2f}s pruning + {recovery_seconds:.2f}s recovery", flush=True)
            del model
    print(f"Report: {output / 'report.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    action = parser.add_mutually_exclusive_group()
    action.add_argument("--check-data", action="store_true", help="Read one ImageNet validation sample.")
    action.add_argument("--check-models", action="store_true", help="Strict-load and forward local checkpoints.")
    action.add_argument("--checkpoint", type=Path, help="Evaluate a saved compact checkpoint.")
    parser.add_argument("--sizes", nargs="+", choices=CHECKPOINTS, default=list(CHECKPOINTS))
    parser.add_argument("--methods", nargs="+", choices=("teacher", "ista", "magnitude", "a", "b"),
                        default=["teacher", "ista"],
                        help="magnitude applies one-shot group-L2 pruning with zero recovery updates.")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--revision", default="main", help="Hugging Face dataset commit or branch.")
    parser.add_argument("--eval-samples", type=int, default=1024)
    parser.add_argument("--calibration-samples", type=int, default=160)
    parser.add_argument("--recovery-samples", type=int, default=8000)
    parser.add_argument("--prune-fraction", type=float, default=0.5)
    parser.add_argument("--min-width", type=int, default=128)
    parser.add_argument("--ista-steps", type=int, default=600)
    parser.add_argument("--refit-steps", type=int, default=600)
    parser.add_argument("--lambda-ratio", type=float, default=0.05)
    parser.add_argument("--gram-rank", type=int, default=0, help="0 uses the exact dense Gram.")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--recovery-steps", type=int, default=500)
    parser.add_argument("--budget-seconds", type=float,
                        help="B only. Wall-clock target for pruning plus recovery per model.")
    parser.add_argument("--recovery-lr", type=float, default=1e-4)
    parser.add_argument("--save-models", action="store_true")
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if args.budget_seconds is not None and (
        args.methods != ["b"] or not 0 < args.budget_seconds < float("inf")
        or args.check_data or args.check_models or args.checkpoint
    ):
        parser.error("--budget-seconds requires --methods b and a finite positive time target.")

    if not args.check_models:
        try:
            version("datasets")
        except PackageNotFoundError:
            parser.error(f"Install Hugging Face datasets in this Python environment with "
                         f'python -m pip install -r "{ROOT / "requirements.txt"}".')
    if args.check_data:
        check_access(args.revision)
        return

    if min(args.batch_size, args.threads) < 1 or not 1 <= args.eval_samples <= 50000:
        parser.error("Use positive batch size and thread count, and 1–50,000 validation images.")
    if args.seed < 0 or len(args.sizes) != len(set(args.sizes)) or len(args.methods) != len(set(args.methods)):
        parser.error("Use a nonnegative seed and distinct sizes and methods.")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment. Use its CUDA Python or --device cpu.")
    torch.set_num_threads(args.threads)
    if args.check_models:
        for size in args.sizes:
            model = load_deit(size, device)
            with torch.inference_mode():
                logits = model(pixel_values=torch.zeros(1, 3, 224, 224, device=device)).logits
            if logits.shape != (1, 1000) or not torch.isfinite(logits).all():
                raise RuntimeError(f"Invalid classifier output for {size}.")
            print(f"{size}: strict load OK | logits {tuple(logits.shape)}", flush=True)
            del model
        return
    if args.checkpoint:
        validation = cached_subset("validation", args.eval_samples, args.seed, args.revision)
        model = load_compact_model(args.checkpoint, device=device)
        print(json.dumps(evaluate(model, make_loader(validation, args.batch_size)), indent=2))
        return

    methods = set(args.methods)
    width = 4 * min(CHECKPOINTS[size][1] for size in args.sizes)
    valid_fraction = 0 < args.prune_fraction < 1
    removed = round(12 * width * args.prune_fraction) if valid_fraction else 0
    remaining = width - (removed + 11) // 12
    if methods - {"teacher"} and (removed < 1 or remaining < 1):
        parser.error("Choose a pruning fraction that removes at least one neuron and leaves at least one per layer.")
    if "ista" in methods and (
        not 1 <= args.calibration_samples <= 1281167 or not 0 <= args.gram_rank < width
        or min(args.ista_steps, args.refit_steps) < 1 or not 0 < args.lambda_ratio < 1
    ):
        parser.error("Invalid ISTA sample count, Gram rank, iteration count or lambda ratio.")
    if methods & {"magnitude", "a", "b"} and not 1 <= args.min_width <= remaining:
        parser.error("The per-layer minimum width must fit the requested magnitude pruning budget.")
    if methods & {"a", "b"} and (
        not 1 <= args.recovery_samples <= 1281167
        or args.recovery_steps < 1 or not 0 < args.recovery_lr < float("inf")
        or ("b" in methods and not 1 <= args.rounds <= min(args.recovery_steps, removed))
    ):
        parser.error("Invalid A/B recovery budget, learning rate or sample count.")
    benchmark(args, device)


if __name__ == "__main__":
    main()
