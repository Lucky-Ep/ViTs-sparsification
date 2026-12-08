"""Load the official non-distilled DeiT checkpoints into Transformers ViT."""

from pathlib import Path

import torch
from transformers import ViTConfig, ViTForImageClassification

ROOT = Path(__file__).resolve().parent
CHECKPOINTS = {
    "tiny": ("deit_tiny_patch16_224-a1311bcf.pth", 192, 3),
    "small": ("deit_small_patch16_224-cd65a155.pth", 384, 6),
    "base": ("deit_base_patch16_224-b5f2ef4d.pth", 768, 12),
}

ROOT_KEYS = {
    "cls_token": "vit.embeddings.cls_token",
    "pos_embed": "vit.embeddings.position_embeddings",
    "patch_embed.proj": "vit.embeddings.patch_embeddings.projection",
    "norm": "vit.layernorm",
    "head": "classifier",
}
BLOCK_KEYS = {
    "norm1": "layernorm_before",
    "norm2": "layernorm_after",
    "attn.proj": "attention.output.dense",
    "mlp.fc1": "intermediate.dense",
    "mlp.fc2": "output.dense",
}


def convert_state(source):
    state = {}
    for key, tensor in source.items():
        if not key.startswith("blocks."):
            if key in ROOT_KEYS:
                state[ROOT_KEYS[key]] = tensor
            else:
                module, field = key.rsplit(".", 1)
                state[f"{ROOT_KEYS[module]}.{field}"] = tensor
            continue
        _, index, remainder = key.split(".", 2)
        prefix = f"vit.encoder.layer.{index}."
        module, field = remainder.rsplit(".", 1)
        if module == "attn.qkv":
            for name, value in zip(("query", "key", "value"), tensor.chunk(3, dim=0)):
                state[f"{prefix}attention.attention.{name}.{field}"] = value.clone()
        else:
            state[f"{prefix}{BLOCK_KEYS[module]}.{field}"] = tensor
    return state


def load_deit(size, device):
    filename, hidden, heads = CHECKPOINTS[size]
    checkpoint = torch.load(ROOT / filename, map_location="cpu", weights_only=True)
    config = ViTConfig(image_size=224, patch_size=16, hidden_size=hidden,
                       intermediate_size=4 * hidden, num_hidden_layers=12,
                       num_attention_heads=heads, num_labels=1000, qkv_bias=True,
                       layer_norm_eps=1e-6, hidden_act="gelu")
    # Skip allocating random parameters. Strict loading still verifies every shape and key.
    with torch.device("meta"):
        model = ViTForImageClassification(config)
    # Cloning the QKV views gives safetensors independent storage for each parameter.
    state = convert_state(checkpoint["model"])
    model.load_state_dict(state, strict=True, assign=True)
    return model.to(device).eval().requires_grad_(False)
