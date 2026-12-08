"""Pruned DeiT/ViT rebuilt from safetensors. Every layer width is read from the tensor
shapes, so ISTA-compacted checkpoints with different per-layer dims load directly.
Accepts Hugging Face ViT/DeiT key names (old and new) and timm names."""
import json, re
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

from quant import QLinear, QConv, FakeQuant

ALIASES = [  # (regex, canonical)
    (r"^(module\.|model\.)", ""),
    (r"^(vit|deit)\.", ""),
    (r"^embeddings\.patch_embeddings\.projection\.", "patch."),
    (r"^patch_embed\.proj\.", "patch."),
    (r"^embeddings\.(cls_token|position_embeddings|distillation_token)$", r"\1"),
    (r"^pos_embed$", "position_embeddings"),
    (r"^dist_token$", "distillation_token"),
    (r"^(encoder\.layer|encoder\.layers|layers)\.", "blocks."),
    (r"\.attention\.attention\.query\.", ".q."), (r"\.attention\.attention\.key\.", ".k."),
    (r"\.attention\.attention\.value\.", ".v."), (r"\.attention\.output\.dense\.", ".proj."),
    (r"\.attention\.q_proj\.", ".q."), (r"\.attention\.k_proj\.", ".k."),
    (r"\.attention\.v_proj\.", ".v."), (r"\.attention\.(o_proj|out_proj)\.", ".proj."),
    (r"\.attn\.proj\.", ".proj."),
    (r"\.intermediate\.dense\.", ".fc1."), (r"(blocks\.\d+)\.output\.dense\.", r"\1.fc2."),
    (r"\.mlp\.", "."),
    (r"\.layernorm_before\.", ".norm1."), (r"\.layernorm_after\.", ".norm2."),
    (r"^(layernorm|layer_norm)\.", "norm."),
    (r"^(classifier|cls_classifier)\.", "head."),
    (r"^distillation_classifier\.", "head_dist."),
]


def canonical(sd):
    out = {}
    for key, val in sd.items():
        new = key
        for pat, rep in ALIASES:
            new = re.sub(pat, rep, new)
        m = re.match(r"(blocks\.\d+)\.attn\.qkv\.(weight|bias)$", new)
        if m:  # timm packs q, k, v into one matrix
            for name, part in zip("qkv", val.chunk(3, dim=0)):
                out[f"{m[1]}.{name}.{m[2]}"] = part.clone()
        else:
            out[new] = val
    return out


class Block(nn.Module):
    def __init__(self, sd, p, heads, eps):
        super().__init__()
        def linear(n):
            o, i = sd[f"{p}.{n}.weight"].shape
            return QLinear(i, o, bias=f"{p}.{n}.bias" in sd)
        dim = sd[f"{p}.norm1.weight"].shape[0]
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=eps), nn.LayerNorm(dim, eps=eps)
        self.q, self.k, self.v, self.proj = (linear(n) for n in ("q", "k", "v", "proj"))
        self.fc1, self.fc2 = linear("fc1"), linear("fc2")
        self.heads = heads
        if self.q.out_features % heads:
            raise ValueError(f"{p}: attention width {self.q.out_features} not divisible by {heads} heads")
        self.aq_q, self.aq_k, self.aq_v, self.aq_p = (FakeQuant() for _ in range(4))

    def forward(self, x):
        B, N, _ = x.shape
        h = self.norm1(x)
        q, k, v = (f(h).view(B, N, self.heads, -1).transpose(1, 2) for f in (self.q, self.k, self.v))
        q, k, v = self.aq_q(q), self.aq_k(k), self.aq_v(v)
        att = (q @ k.transpose(-2, -1)) * (q.shape[-1] ** -0.5)
        att = self.aq_p(att.float().softmax(-1)).to(v.dtype)
        x = x + self.proj((att @ v).transpose(1, 2).reshape(B, N, -1))
        return x + self.fc2(F.gelu(self.fc1(self.norm2(x))))


class PrunedViT(nn.Module):
    def __init__(self, sd, cfg, heads_override=None):
        super().__init__()
        eps = cfg.get("layer_norm_eps", 1e-6 if cfg.get("architecture") else 1e-12)
        w = sd["patch.weight"]
        dim, self.patch_size = w.shape[0], w.shape[-1]
        self.patch = QConv(w.shape[1], dim, self.patch_size, stride=self.patch_size,
                           bias="patch.bias" in sd)
        self.cls_token = nn.Parameter(torch.zeros_like(sd["cls_token"]))
        self.position_embeddings = nn.Parameter(torch.zeros_like(sd["position_embeddings"]))
        self.distillation_token = (nn.Parameter(torch.zeros_like(sd["distillation_token"]))
                                   if "distillation_token" in sd else None)
        n = 1 + max(int(k.split(".")[1]) for k in sd if k.startswith("blocks."))
        heads = heads_override or cfg.get("num_attention_heads") or cfg.get("num_heads") or dim // 64
        heads = heads if isinstance(heads, list) else [heads] * n
        self.blocks = nn.ModuleList(Block(sd, f"blocks.{i}", int(heads[i]), eps) for i in range(n))
        self.norm = nn.LayerNorm(dim, eps=eps)
        def head(name):
            o, i = sd[f"{name}.weight"].shape
            return QLinear(i, o, bias=f"{name}.bias" in sd)
        self.head = head("head") if "head.weight" in sd else None
        self.head_dist = head("head_dist") if "head_dist.weight" in sd else None

    def forward(self, x):
        x = self.patch(x).flatten(2).transpose(1, 2)
        tokens = [self.cls_token] + ([self.distillation_token] if self.distillation_token is not None else [])
        x = torch.cat([t.expand(x.shape[0], -1, -1) for t in tokens] + [x], 1) + self.position_embeddings
        for b in self.blocks:
            x = b(x)
        x = self.norm(x)
        out = self.head(x[:, 0])
        if self.head_dist is not None:
            out = (out + self.head_dist(x[:, 1])) / 2
        return out


def load_model(folder, num_classes=1000, heads=None):
    """Returns (model, info). A missing or non-1000-class head is replaced and flagged."""
    folder = Path(folder)
    cfg = json.loads((folder / "config.json").read_text())
    sd = canonical(load_file(str(folder / "model.safetensors")))
    model = PrunedViT(sd, cfg, heads)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    missing = [k for k in missing if not k.startswith("head")]
    unexpected = [k for k in unexpected if not (k.startswith("pooler.") or k.endswith("mask_token"))]
    if missing or unexpected:
        raise RuntimeError(f"{folder}: checkpoint mismatch\n missing={missing[:12]}\n unexpected={unexpected[:12]}")
    new_head = model.head is None or model.head.out_features != num_classes
    if new_head:
        model.head = QLinear(model.norm.normalized_shape[0], num_classes)
        nn.init.trunc_normal_(model.head.weight, std=0.02)
        nn.init.zeros_(model.head.bias)
        model.head_dist = None
    info = {"new_head": new_head, "depth": len(model.blocks),
            "params": sum(p.numel() for p in model.parameters()),
            "mlp_widths": [b.fc1.out_features for b in model.blocks],
            "attn_widths": [b.q.out_features for b in model.blocks],
            "heads": [b.heads for b in model.blocks]}
    return model, info
