"""C: quota-protected FFN group soft-thresholding, compaction, and recovery."""

import argparse
import gc
import json
import math
import random
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import transformers
from torch.utils.data import DataLoader
from torchvision.datasets import CIFAR10

from iterative_pruning import ContinuousBatches, compact_preserving_rng, make_schedule
from joint_soft_threshold import make_adamw, train_joint, transfer_adamw_state
from pruning import projections
from recovery import ProcessorCollator, RecoveryImages, step_learning_rate, stratified_split, train_full_recovery
from run_iterative import save_and_verify
from run_one_shot import file_hash, infer, model_stats
from soft_threshold import cuda_peak, estimate_lambda, hard_prune_to_quota, train_sparse, zero_group_plan
from sparsity_diagnostics import ValidationImages, diagnose, diagnostic_indices
from teacher import DEFAULT_MODEL_DIR, load_teacher


HERE = Path(__file__).resolve().parent
SOURCE_FILES = ("config.json", "model.safetensors", "preprocessor_config.json")


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def resolve_schedule(args):
    config = json.loads((args.model_dir / "config.json").read_text(encoding="utf-8"))
    joint = getattr(args, "schedule", "legacy-blocks") == "joint"
    if joint and args.sparse_steps is not None:
        raise ValueError("Joint steps already include shrinkage and recovery. Omit --sparse-steps.")
    if joint and args.hard_top_up:
        raise ValueError("Joint C+ needs a separately specified recovery budget; --hard-top-up is supported only with --schedule legacy-blocks.")
    if not joint and args.sparse_steps is None:
        args.sparse_steps = 30
    if not args.ratios or len(set(args.ratios)) != len(args.ratios):
        raise ValueError("Provide distinct removal fractions.")
    if not 1 <= args.min_width <= config["intermediate_size"]:
        raise ValueError("Invalid minimum FFN width.")
    if (not joint and args.sparse_steps < 1) or args.batch_size < 1 or args.threads < 1:
        raise ValueError("Sparse steps, batch size, and threads must be positive.")
    if not 1 <= args.validation_per_class <= 500 or args.diagnostic_every < 0 or args.warmup_steps < 0:
        raise ValueError("Invalid validation size, diagnostic interval, or warmup.")
    for name in ("sparse_lr", "recovery_lr"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            raise ValueError(f"{name} must be finite and positive.")
    for name in ("lambda_scale", "weight_decay"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) < 0:
            raise ValueError(f"{name} must be finite and nonnegative.")
    if args.lambda_value is not None and (not math.isfinite(args.lambda_value) or args.lambda_value < 0):
        raise ValueError("Lambda must be finite and nonnegative.")
    if args.mode == "magnitude-control" and args.hard_top_up:
        raise ValueError("Magnitude control already hard-prunes every round; omit --hard-top-up.")
    initial_count = config["intermediate_size"] * config["num_hidden_layers"]
    variants = []
    for fraction in args.ratios:
        schedule = make_schedule(initial_count, fraction, args.rounds, args.total_steps,
                                 args.min_width * config["num_hidden_layers"])
        for row in schedule:
            total = row["recovery_steps"]
            if not joint and total <= args.sparse_steps:
                raise ValueError("Each round must leave at least one AdamW recovery step after sparse SGD.")
            if joint:
                row.update(total_steps=total, joint_steps=total, adamw_updates=total,
                           step_definition="one_shrink_plus_one_AdamW_update_on_one_batch")
                del row["recovery_steps"]
            else:
                row.update(total_steps=total, sparse_steps=args.sparse_steps, recovery_steps=total - args.sparse_steps)
        variants.append({"requested_final_fraction": fraction, "rounds": schedule})
    return config, initial_count, variants


def run_variant(args, config, initial_count, schedule, cifar, train_indices, chosen_validation,
                output, report, report_path, device, check_pixels):
    fraction = schedule["requested_final_fraction"]
    joint = getattr(args, "schedule", "legacy-blocks") == "joint"
    bundle = load_teacher(args.model_dir, device=str(device))
    current, processor = bundle.model, bundle.processor
    del bundle
    if cifar.classes != [current.config.id2label[index] for index in range(10)]:
        raise ValueError("Checkpoint and CIFAR-10 label order differ.")
    if current.config.hidden_act != "gelu":
        raise ValueError("This C experiment assumes GELU(0)=0; validate other activations separately.")
    baseline_count = sum(parameter.numel() for parameter in current.parameters())
    original_maps = [list(range(first.out_features)) for first, _ in projections(current)]
    current.config.ffn_intermediate_sizes = list(map(len, original_maps))
    current.config.pruning_method = "C_group_soft_threshold"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    loader = DataLoader(RecoveryImages(cifar, train_indices), batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed), drop_last=True, num_workers=0,
                        collate_fn=ProcessorCollator(processor))
    validation_loader = DataLoader(ValidationImages(cifar, chosen_validation), batch_size=args.batch_size,
                                   shuffle=False, drop_last=False, num_workers=0,
                                   generator=torch.Generator().manual_seed(args.seed + 701),
                                   collate_fn=ProcessorCollator(processor))
    stream = ContinuousBatches(loader)
    optimizer = make_adamw(current, args.recovery_lr, args.weight_decay) if joint else None
    variant_dir = output / f"ffn_removed_{fraction * 100:g}pct"
    variant = {"requested_final_fraction": fraction, "status": "running", "rounds": []}
    report["variants"].append(variant)
    start_path = variant_dir / "initial"
    save_and_verify(current, processor, start_path,
                    {"stage": "dense_start", "initial_model_neuron_count": initial_count,
                     "initial_neuron_indices_per_layer": original_maps}, check_pixels, str(device))
    variant["last_complete_checkpoint"] = str(start_path)
    for step in schedule["rounds"]:
        round_number = step["round"]
        round_dir = variant_dir / f"round_{round_number:02d}"
        is_final = round_number == args.rounds
        current_count = sum(map(len, original_maps))
        already_removed = initial_count - current_count
        round_quota = step["cumulative_removed_neurons"] - already_removed
        if round_quota < 0:
            raise RuntimeError("Previous round exceeded the current cumulative quota.")
        row = {**step, "start_checkpoint": variant["last_complete_checkpoint"],
               "already_removed_before_round": already_removed, "current_round_zero_group_quota": round_quota,
               "status": "running", "diagnostics": []}
        variant["rounds"].append(row)

        def record_diagnostic(stage, gradient_rows=None):
            result = diagnose(current, validation_loader, original_maps, len(chosen_validation))
            if gradient_rows is not None:
                for layer, gradients in zip(result["layers"], gradient_rows):
                    layer["last_training_batch_group_gradient_l2_before_clipping"] = gradients.tolist()
            path = round_dir / "diagnostics" / f"{stage}.json"
            write_json(path, result)
            entry = {"stage": stage, "path": str(path), **result["summary"]}
            row["diagnostics"].append(entry)
            write_json(report_path, report)
            print(f"  validation {stage}: top1={entry['top1_accuracy']:.2%}, "
                  f"CE={entry['mean_cross_entropy']:.4f}, zero groups={entry['zero_groups']}", flush=True)

        budget = f"joint AdamW steps={step['joint_steps']}" if joint else f"SGD={step['sparse_steps']}, AdamW={step['recovery_steps']}"
        print(f"\n{args.mode} {fraction:.0%}, round {round_number}/{args.rounds}: "
              f"cumulative quota={step['cumulative_removed_neurons']}, {budget}", flush=True)
        record_diagnostic("before_sparse")
        if args.mode == "magnitude-control":
            estimate = {"lambda": 0., "rule": "lambda_zero_matched_SGD_then_magnitude_pruning"}
        elif args.lambda_value is not None:
            estimate = {"lambda": args.lambda_value, "rule": "user_fixed_absolute_lambda"}
        else:
            penalty_steps = step["joint_steps"] if joint else step["sparse_steps"]
            average_rate = (sum(step_learning_rate(index, penalty_steps, args.warmup_steps, args.recovery_lr)
                                for index in range(1, penalty_steps + 1)) / penalty_steps) if joint else args.sparse_lr
            estimate = estimate_lambda(current, round_quota, args.min_width,
                                       penalty_steps, average_rate, args.lambda_scale)
            estimate["learning_rate_sum_used_for_estimate"] = penalty_steps * average_rate
        row["penalty_estimate"] = estimate
        if joint:
            row["joint_training"] = train_joint(
                current, stream, optimizer, steps=step["joint_steps"], learning_rate=args.recovery_lr,
                warmup_steps=args.warmup_steps, penalty=estimate["lambda"], max_zero_groups=round_quota,
                min_width=args.min_width, mode=args.mode, diagnostic_every=args.diagnostic_every,
                diagnostic=lambda index, gradients: record_diagnostic(f"joint_step_{index:03d}", gradients))
        else:
            row["sparse_training"] = train_sparse(
                current, stream, steps=step["sparse_steps"], learning_rate=args.sparse_lr,
                penalty=estimate["lambda"], max_zero_groups=round_quota, min_width=args.min_width,
                diagnostic_every=args.diagnostic_every,
                diagnostic=lambda index, gradients: record_diagnostic(f"sparse_step_{index:03d}", gradients))
        row["hard_pruning"] = row["joint_training"]["hard_pruning"] if joint else {"additional_nonzero_groups_removed": 0}
        natural_plan, _ = zero_group_plan(current, original_maps, initial_count, args.min_width)
        row["natural_zero_groups_before_hard_pruning"] = (natural_plan["removed_neuron_count"] -
            row["hard_pruning"]["additional_nonzero_groups_removed"])
        if not joint and (args.mode == "magnitude-control" or (is_final and args.hard_top_up)):
            row["hard_pruning"] = hard_prune_to_quota(current, round_quota, args.min_width)
            record_diagnostic("after_hard_pruning_before_recovery")
        if row["hard_pruning"].get("additional_local_indices_per_layer") is not None:
            row["hard_pruning"]["additional_initial_indices_per_layer"] = [
                [mapping[index] for index in local]
                for mapping, local in zip(original_maps, row["hard_pruning"]["additional_local_indices_per_layer"])
            ]
        plan, next_maps = zero_group_plan(current, original_maps, initial_count, args.min_width)
        plan.update(round=round_number, schedule=step, mode=args.mode,
                    requested_final_fraction=fraction, hard_pruning=row["hard_pruning"])
        if joint:
            plan["method"] = "C_stepwise_group_shrink_then_AdamW"
            plan["checkpoint_stage"] = "after_joint_training_and_exact_zero_compaction"
        if args.mode == "magnitude-control":
            plan["method"] = "joint_AdamW_iterative_group_magnitude" if joint else "matched_SGD_then_iterative_group_magnitude"
        elif is_final and args.hard_top_up:
            plan["method"] += "_with_explicit_final_hard_top_up"
        compact = compact_preserving_rng(current, plan)
        before_logits, after_logits = infer(current, check_pixels, 2), infer(compact, check_pixels, 2)
        torch.testing.assert_close(before_logits, after_logits, rtol=1e-4, atol=1e-5)
        stats = model_stats(compact)
        actual_removed = plan["cumulative_removed_neurons"]
        if stats["parameter_count"] != baseline_count - actual_removed * (2 * config["hidden_size"] + 1):
            raise RuntimeError("Compact parameter count differs from achieved group removal.")
        if actual_removed > step["cumulative_removed_neurons"]:
            raise RuntimeError("Actual cumulative removal exceeds the round quota.")
        row["checks"] = {"compact_matches_sparse_max_abs_difference": float((before_logits - after_logits).abs().max())}
        row.update(model=stats, achieved_cumulative_removed_neurons=actual_removed,
                   achieved_initial_ffn_removal_fraction=actual_removed / initial_count,
                   target_shortfall_neurons=step["cumulative_removed_neurons"] - actual_removed)
        if joint:
            optimizer = transfer_adamw_state(current, compact, optimizer, plan)
        del current
        current, original_maps = compact, next_maps
        del compact
        pruned_path = variant_dir / "final_pruned" if is_final else round_dir / "pruned"
        recovered_path = variant_dir / "final" if is_final else round_dir / "recovered"
        if not joint:
            row["checks"]["pruned_reload_max_abs_difference"] = save_and_verify(
                current, processor, pruned_path, plan, check_pixels, str(device))
            row["pruned_checkpoint"] = str(pruned_path)
            variant["last_complete_checkpoint"] = str(pruned_path)
            write_json(report_path, report)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)
            row["recovery_training"] = train_full_recovery(
                current, stream, steps=step["recovery_steps"], learning_rate=args.recovery_lr,
                weight_decay=args.weight_decay, warmup_steps=args.warmup_steps)
            row["recovery_training"]["peak_training_cuda_memory_shared_process"] = cuda_peak(device)
        if model_stats(current) != stats:
            raise RuntimeError("Recovery unexpectedly changed the compact structure.")
        record_diagnostic("after_joint_compaction" if joint else "after_recovery")
        row["checks"]["recovered_reload_max_abs_difference"] = save_and_verify(
            current, processor, recovered_path, plan, check_pixels, str(device))
        row.update(status="completed", recovered_checkpoint=str(recovered_path))
        variant["last_complete_checkpoint"] = str(recovered_path)
        write_json(variant_dir / "iterative_info.json", variant)
        write_json(report_path, report)
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    actual_steps = sum(row["joint_training"]["steps"] if joint else
                       row["sparse_training"]["steps"] + row["recovery_training"]["steps"] for row in variant["rounds"])
    if actual_steps != args.total_steps or stream.samples_seen != args.total_steps * args.batch_size:
        raise RuntimeError("Training update/data exposure budget differs from the requested budget.")
    achieved = initial_count - sum(map(len, original_maps))
    variant.update(status="completed", final_checkpoint=str(variant_dir / "final"), final_model=model_stats(current),
                   achieved_removed_neurons=achieved, achieved_initial_ffn_removal_fraction=achieved / initial_count,
                   target_reached=achieved == schedule["rounds"][-1]["cumulative_removed_neurons"],
                   total_steps=actual_steps, total_samples_seen=stream.samples_seen,
                   sample_order_sha256=stream.sample_order_sha256,
                   kept_initial_model_indices_per_layer=original_maps)
    if joint:
        variant.update(adamw_updates=sum(row["joint_training"]["adamw_updates"] for row in variant["rounds"]),
                       shrink_operations=sum(row["joint_training"]["shrink_operations"] for row in variant["rounds"]),
                       forward_backward_passes=sum(row["joint_training"]["forward_backward_passes"] for row in variant["rounds"]))
        if variant["adamw_updates"] != args.total_steps or variant["forward_backward_passes"] != args.total_steps:
            raise RuntimeError("Joint budget must contain one AdamW update and one forward/backward pass per step.")
    write_json(variant_dir / "iterative_info.json", variant)
    print(f"  achieved removal={achieved}/{initial_count} ({achieved / initial_count:.2%}); "
          f"target reached={variant['target_reached']}", flush=True)
    del current, processor, loader, validation_loader, stream
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def run(args):
    args.model_dir = args.model_dir.resolve()
    config, initial_count, schedules = resolve_schedule(args)
    joint = args.schedule == "joint"
    if args.plan_only:
        print(json.dumps({"training_executed": False, "mode": args.mode, "device_when_training": args.device,
                          "total_updates_per_variant": args.total_steps, "variants": schedules,
                          "schedule": args.schedule,
                          "adamw_updates_per_variant": args.total_steps if joint else sum(row["recovery_steps"] for row in schedules[0]["rounds"]),
                          "training_samples_per_variant": args.total_steps * args.batch_size,
                          "optimizer_learning_rate_initial_unvalidated": args.recovery_lr if joint else args.sparse_lr,
                          "lambda_rule": "lambda_scale * per_round_boundary_norm / learning_rate_sum",
                          "lambda_scale": args.lambda_scale, "lambda_value": args.lambda_value,
                          "final_hard_top_up": args.hard_top_up}, indent=2))
        return
    device = torch.device(args.device)
    if device.type not in {"cuda", "cpu"}:
        raise ValueError("Choose cuda, cuda:N, or cpu explicitly.")
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"CUDA requested but unavailable in torch {torch.__version__}. Use your existing CUDA Python environment.")
    torch.set_num_threads(args.threads)
    method = "group_magnitude_control" if args.mode == "magnitude-control" else "group_soft_threshold"
    if joint:
        method += "_joint"
    if args.hard_top_up:
        method += "_topup"
    run_name = f"rounds{args.rounds}_steps{args.total_steps}_seed{args.seed}"
    output = (args.output_dir or HERE / "artifacts" / method / run_name).resolve()
    report_path = (args.report or HERE / "reports" / f"{method}_{run_name}.json").resolve()
    if output == args.model_dir or args.model_dir.is_relative_to(output):
        raise ValueError("Output must not replace or contain the source model directory.")
    if output.exists() or report_path.exists():
        raise FileExistsError("Output/report already exists. Choose new --output-dir and --report paths.")
    hashes = {name: file_hash(args.model_dir / name) for name in SOURCE_FILES}
    cifar = CIFAR10(root=str(args.data_root.resolve()), train=True, download=False)
    train_indices, validation_indices = stratified_split(cifar.targets, 500, args.seed)
    if args.batch_size > len(train_indices):
        raise ValueError("Batch size exceeds the training pool.")
    chosen_validation = diagnostic_indices(cifar.targets, validation_indices, args.validation_per_class, args.seed)
    image_size = config["image_size"]
    height, width = (image_size, image_size) if isinstance(image_size, int) else image_size
    check_pixels = torch.randn(2, config["num_channels"], height, width, generator=torch.Generator().manual_seed(712))
    # Creating an exclusive run directory also prevents two processes sharing its checkpoints.
    output.mkdir(parents=True, exist_ok=False)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    # Reserve a custom report too, even when two runs use different output roots.
    with report_path.open("x", encoding="utf-8"):
        pass
    report = {"status": "running", "method": method, "created_at_utc": datetime.now(timezone.utc).isoformat(),
              "source_model_dir": str(args.model_dir), "source_sha256": hashes, "output_dir": str(output),
              "training_settings": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
              "data": {"training_pool": len(train_indices), "reserved_validation": len(validation_indices),
                       "diagnostic_samples": len(chosen_validation), "diagnostic_augmentation": False,
                       "official_test_used": False, "external_images_used": False,
                       "original_checkpoint_training_split_unknown": True},
              "environment": {"torch": torch.__version__, "transformers": transformers.__version__,
                              "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
              "limitations": ["learning rate and norm-based lambda estimate are initial trial settings, not tuned results",
                              "joint shrink-then-AdamW is a hybrid method, not an exact weighted-Adam proximal operator",
                              "adaptive quota/layer caps are not fixed-lambda proximal gradient on a fixed objective",
                              "diagnostic validation is a fixed subset of the reserved split; official test is separate",
                              "CUDA peaks are measured in a shared process, not isolated deployment memory"],
              "variants": []}
    write_json(output / "training_split.json", {"seed": args.seed, "train_indices": train_indices,
                                               "reserved_validation_indices": validation_indices,
                                               "diagnostic_validation_indices": chosen_validation})
    started = time.perf_counter()
    write_json(report_path, report)
    try:
        for schedule in schedules:
            run_variant(args, config, initial_count, schedule, cifar, train_indices, chosen_validation,
                        output, report, report_path, device, check_pixels)
        if len({variant["sample_order_sha256"] for variant in report["variants"]}) != 1:
            raise RuntimeError("Variants used different training sample orders.")
        if hashes != {name: file_hash(args.model_dir / name) for name in SOURCE_FILES}:
            raise RuntimeError("Source checkpoint changed.")
        report.update(status="completed", checks={"source_unchanged": True, "matched_total_update_budget": True,
                                                  "same_training_sample_order": True})
    except Exception as error:
        report.update(status="failed", error_type=type(error).__name__, error=str(error))
        raise
    finally:
        report["total_wall_seconds_including_validation_and_checkpoint_checks"] = time.perf_counter() - started
        write_json(report_path, report)
        write_json(output / "run_info.json", report)
    print(f"\nC run completed. Report: {report_path}\nOfficial test evaluation is a separate command.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--data-root", type=Path, default=DEFAULT_MODEL_DIR / "datasets" / "cifar10")
    parser.add_argument("--ratios", type=float, nargs="+", default=[.5])
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--total-steps", type=int, default=500)
    parser.add_argument("--schedule", choices=["joint", "legacy-blocks"], default="joint",
                        help="Joint: every step contains shrinkage AND one AdamW update. Legacy: separate SGD/AdamW phases.")
    parser.add_argument("--sparse-steps", type=int, help="Legacy schedule only: SGD updates per round, default 30.")
    parser.add_argument("--mode", choices=["soft-threshold", "magnitude-control"], default="soft-threshold")
    parser.add_argument("--sparse-lr", type=float, default=1e-3, help="Initial trial SGD LR; validate before scientific comparisons.")
    penalty = parser.add_mutually_exclusive_group()
    penalty.add_argument("--lambda-scale", type=float, default=.1, help="Conservative initial multiplier for the per-round norm/budget estimate.")
    penalty.add_argument("--lambda-value", type=float, help="Override estimate with one absolute lambda for all rounds.")
    parser.add_argument("--hard-top-up", action="store_true", help="Explicit C+ final-round magnitude top-up before recovery.")
    parser.add_argument("--recovery-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=.01, help="AdamW recovery only.")
    parser.add_argument("--warmup-steps", type=int, default=10, help="AdamW warmup at the start of each round; joint Adam states persist.")
    parser.add_argument("--min-width", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--validation-per-class", type=int, default=25, help="Fixed diagnostic subset; 500 uses all reserved validation.")
    parser.add_argument("--diagnostic-every", type=int, default=10, help="Sparse-step diagnostic interval; 0 uses phase endpoints only.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--plan-only", action="store_true", help="Print budgets only; never load weights/data or execute training.")
    run(parser.parse_args())


if __name__ == "__main__":
    main()
