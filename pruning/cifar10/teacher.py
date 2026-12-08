"""Load the local Transformers ViT checkpoint as a frozen teacher.

No training, pruning, model download, or label-head replacement happens here.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor


DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent


@dataclass
class TeacherBundle:
    model: ViTForImageClassification
    processor: ViTImageProcessor
    model_dir: Path
    loading_info: dict


def ffn_structure(model: ViTForImageClassification) -> list[dict]:
    """Inspect the FFNs using this checkpoint's original Transformers layout."""
    if not hasattr(model.vit, "encoder"):
        raise ValueError(
            "Unexpected ViT layout. Install the versions in requirements.txt; "
            "this project uses vit.encoder.layer, not timm or newer ViT layouts."
        )
    layers = model.vit.encoder.layer
    if len(layers) != model.config.num_hidden_layers:
        raise ValueError("Transformer block count does not match config.json.")
    result = []
    for index, layer in enumerate(layers):
        first = layer.intermediate.dense
        second = layer.output.dense
        if not isinstance(first, torch.nn.Linear) or not isinstance(second, torch.nn.Linear):
            raise ValueError(f"Block {index} does not contain standard Linear FFNs.")
        if (
            first.in_features != model.config.hidden_size
            or first.out_features != model.config.intermediate_size
            or second.in_features != first.out_features
            or second.out_features != model.config.hidden_size
        ):
            raise ValueError(f"Block {index} FFN dimensions do not match the dense configuration.")
        result.append({
            "layer": index,
            "first_projection": f"vit.encoder.layer.{index}.intermediate.dense",
            "second_projection": f"vit.encoder.layer.{index}.output.dense",
            "first_weight_shape": list(first.weight.shape),
            "second_weight_shape": list(second.weight.shape),
            "intermediate_width": first.out_features,
        })
    return result


def load_teacher(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    device: str = "cpu",
) -> TeacherBundle:
    """Load exact local weights, reject incomplete loads, then freeze the teacher."""
    model_dir = Path(model_dir).expanduser().resolve()
    for name in ("config.json", "model.safetensors", "preprocessor_config.json"):
        if not (model_dir / name).is_file():
            raise FileNotFoundError(f"Missing local checkpoint file: {model_dir / name}")

    target_device = torch.device(device)
    if target_device.type not in {"cpu", "cuda"}:
        raise ValueError("Supported devices are cpu, cuda, or cuda:N.")
    if target_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable in this environment. Use --device cpu.")

    config = ViTConfig.from_pretrained(str(model_dir), local_files_only=True)
    if config.model_type != "vit" or config.architectures != ["ViTForImageClassification"]:
        raise ValueError("Expected the local ViTForImageClassification checkpoint.")

    model, loading_info = ViTForImageClassification.from_pretrained(
        str(model_dir),
        config=config,
        local_files_only=True,
        use_safetensors=True,
        ignore_mismatched_sizes=False,
        output_loading_info=True,
    )
    problems = {
        key: loading_info.get(key, [])
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
        if loading_info.get(key)
    }
    if problems:
        raise RuntimeError(f"Checkpoint was not loaded exactly: {problems}")
    if model.classifier.out_features != config.num_labels:
        raise ValueError("Classifier size does not match the checkpoint labels.")
    ffn_structure(model)

    processor = ViTImageProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model.to(device=target_device, dtype=torch.float32)
    model.requires_grad_(False)
    model.eval()
    return TeacherBundle(model, processor, model_dir, loading_info)


@torch.no_grad()
def predict_logits(bundle: TeacherBundle, images: Sequence[Image.Image]) -> torch.Tensor:
    """Return detached CPU logits using checkpoint preprocessing and eval mode."""
    if not images:
        raise ValueError("At least one image is required.")
    bundle.model.eval()
    inputs = bundle.processor(
        images=[image.convert("RGB") for image in images], return_tensors="pt"
    )
    device = next(bundle.model.parameters()).device
    return bundle.model(pixel_values=inputs["pixel_values"].to(device)).logits.cpu()
