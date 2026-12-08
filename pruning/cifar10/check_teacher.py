"""Exercise real local teacher weights; synthetic input checks are not accuracy tests."""

import argparse
import hashlib
import json
import platform
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import transformers
from PIL import Image

from teacher import DEFAULT_MODEL_DIR, ffn_structure, load_teacher, predict_logits


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def check_teacher(model_dir: Path, device: str, batch_size: int, image_paths: list[Path]) -> dict:
    if batch_size < 1:
        raise ValueError("batch_size must be at least one.")
    torch.manual_seed(0)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    source_hashes = {
        name: sha256(model_dir / name)
        for name in ("config.json", "preprocessor_config.json", "model.safetensors")
    }
    bundle = load_teacher(model_dir, device=device)
    model = bundle.model
    if image_paths:
        images = []
        for path in image_paths:
            with Image.open(path) as source:
                images.append(source.convert("RGB"))
        input_kind = "user_images_without_ground_truth"
    else:
        # Two distinct 32x32 images exercise CIFAR-sized input and checkpoint resize.
        rng = np.random.default_rng(0)
        images = [Image.fromarray(rng.integers(0, 256, (32, 32, 3), dtype=np.uint8)) for _ in range(2)]
        input_kind = "synthetic_images_not_an_accuracy_evaluation"
    batch_images = [images[index % len(images)] for index in range(batch_size)]

    processed = bundle.processor(images=batch_images, return_tensors="pt")["pixel_values"]
    size = bundle.processor.size
    expected_pixels = (batch_size, model.config.num_channels, size["height"], size["width"])
    if tuple(processed.shape) != expected_pixels or not torch.isfinite(processed).all():
        raise RuntimeError(f"Invalid preprocessed input: {tuple(processed.shape)}")
    if (size["height"], size["width"]) != model.vit.embeddings.patch_embeddings.image_size:
        raise RuntimeError("Processor image size differs from model image size.")

    # Independently check resize, rescaling, and normalization for one RGB image.
    reference = np.asarray(
        batch_images[0].resize((size["width"], size["height"]), resample=bundle.processor.resample),
        dtype=np.float64,
    )
    if bundle.processor.do_rescale:
        reference *= bundle.processor.rescale_factor
    reference = reference.astype(np.float32)
    if bundle.processor.do_normalize:
        reference = (reference - np.asarray(bundle.processor.image_mean, dtype=np.float32)) / np.asarray(
            bundle.processor.image_std, dtype=np.float32
        )
    torch.testing.assert_close(processed[0], torch.from_numpy(reference.transpose(2, 0, 1)), rtol=0, atol=1e-6)

    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise RuntimeError("Model contains non-finite parameters.")
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    if trainable != 0 or any(module.training for module in model.modules()):
        raise RuntimeError("Teacher is not fully frozen and in eval mode.")

    logits = predict_logits(bundle, batch_images)
    repeated = predict_logits(bundle, batch_images)
    single = predict_logits(bundle, [batch_images[0]])
    if tuple(logits.shape) != (batch_size, model.config.num_labels):
        raise RuntimeError(f"Unexpected logits shape: {tuple(logits.shape)}")
    if not torch.isfinite(logits).all() or logits.requires_grad:
        raise RuntimeError("Teacher logits are non-finite or require gradients.")
    torch.testing.assert_close(logits, repeated, rtol=1e-5, atol=1e-6)
    torch.testing.assert_close(logits[:1], single, rtol=1e-4, atol=1e-5)
    probabilities = logits.softmax(dim=-1)
    torch.testing.assert_close(probabilities.sum(dim=-1), torch.ones(batch_size), rtol=1e-5, atol=1e-6)
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError("Teacher unexpectedly has parameter gradients.")
    if source_hashes != {name: sha256(model_dir / name) for name in source_hashes}:
        raise RuntimeError("A source checkpoint file changed during validation.")

    predictions = []
    for row in probabilities:
        values, indices = row.topk(min(3, model.config.num_labels))
        predictions.append([
            {"class_id": int(index), "label": model.config.id2label[int(index)], "probability": float(value)}
            for value, index in zip(values, indices)
        ])
    return {
        "status": "passed",
        "checked_at_utc": datetime.now(timezone.utc).isoformat(),
        "scope": "checkpoint_loading_preprocessing_and_forward_inference_only",
        "accuracy_evaluated": False,
        "input_kind": input_kind,
        "model_dir": str(model_dir),
        "source_sha256": source_hashes,
        "environment": {
            "python": platform.python_version(), "torch": torch.__version__,
            "transformers": transformers.__version__, "device": str(next(model.parameters()).device),
        },
        "model": {
            "class": type(model).__name__,
            "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
            "trainable_parameter_count": trainable,
            "hidden_size": model.config.hidden_size,
            "num_attention_heads": model.config.num_attention_heads,
            "num_labels": model.config.num_labels,
            "labels": model.config.id2label,
            "ffn_layers": ffn_structure(model),
        },
        "loading_info": bundle.loading_info,
        "checks": {
            "exact_checkpoint_load": True, "parameters_finite": True,
            "frozen_eval_teacher": True, "checkpoint_preprocessing": True,
            "preprocessing_matches_reference": True, "logits_finite": True,
            "no_gradients": True, "repeat_consistency": True,
            "single_vs_batch_consistency": True, "source_files_unchanged": True,
        },
        "pixel_values_shape": list(processed.shape),
        "logits_shape": list(logits.shape),
        "repeat_max_abs_difference": float((logits - repeated).abs().max()),
        "single_vs_batch_max_abs_difference": float((logits[:1] - single).abs().max()),
        "top3_predictions_not_accuracy": predictions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--image", type=Path, action="append", default=[], help="Optional image; may be repeated.")
    parser.add_argument("--report", type=Path, default=Path(__file__).resolve().parent / "reports" / "teacher_check.json")
    args = parser.parse_args()
    report = check_teacher(args.model_dir.resolve(), args.device, args.batch_size, args.image)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"PASS: {report['model']['class']} ({report['model']['parameter_count']:,} parameters)")
    print(f"Frozen parameters: {report['model']['trainable_parameter_count']} trainable")
    print(f"Input: {report['pixel_values_shape']}; logits: {report['logits_shape']}")
    print(f"Repeat difference: {report['repeat_max_abs_difference']:.3g}")
    print(f"Single/batch difference: {report['single_vs_batch_max_abs_difference']:.3g}")
    print("Accuracy was NOT evaluated; no training was performed.")
    print(f"Report: {args.report.resolve()}")


if __name__ == "__main__":
    main()
