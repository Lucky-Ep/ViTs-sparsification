"""LoRA layers and simulated (fake-quant) INT8 that runs on CUDA.

Weights: signed INT8, symmetric, per-tensor or per-channel.
Activations: unsigned 8-bit, affine, per-tensor, on every linear/conv input and on the
attention q, k, v and probability tensors. LayerNorm, softmax and GELU stay in float."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def ste_round(x):
    return x + (x.round() - x).detach()


def fake_quant_weight(w, per_channel):
    w32 = w.float()
    dims = tuple(range(1, w.dim()))
    amax = w32.detach().abs().amax(dim=dims, keepdim=True) if per_channel else w32.detach().abs().max()
    scale = amax.clamp_min(1e-8) / 127.0
    return (ste_round(w32 / scale).clamp(-127, 127) * scale).to(w.dtype)


class FakeQuant(nn.Module):
    """mode: off | observe (PTQ calibration) | ptq (frozen range) | qat (EMA range + STE)"""
    def __init__(self):
        super().__init__()
        self.mode, self.observer, self.pct, self.momentum = "off", "minmax", 99.99, 0.01
        self.register_buffer("lo", torch.tensor(float("inf")), persistent=False)
        self.register_buffer("hi", torch.tensor(float("-inf")), persistent=False)

    def reset(self):
        self.lo.fill_(float("inf"))
        self.hi.fill_(float("-inf"))

    def _range(self, x):
        if self.observer == "minmax":
            return x.amin(), x.amax()
        flat = x.flatten()
        if flat.numel() > 1_000_000:
            flat = flat[:: flat.numel() // 1_000_000 + 1]
        q = torch.tensor([1 - self.pct / 100, self.pct / 100], device=x.device)
        lo, hi = torch.quantile(flat, q)
        return lo, hi

    def forward(self, x):
        if self.mode == "off":
            return x
        x32 = x.float()
        if self.mode == "observe":
            lo, hi = self._range(x32.detach())
            self.lo.copy_(torch.minimum(self.lo, lo))
            self.hi.copy_(torch.maximum(self.hi, hi))
            return x
        if self.mode == "qat" and self.training:
            lo, hi = self._range(x32.detach())
            if torch.isinf(self.lo):
                self.lo.copy_(lo)
                self.hi.copy_(hi)
            else:
                self.lo.lerp_(lo, self.momentum)
                self.hi.lerp_(hi, self.momentum)
        lo, hi = self.lo.clamp(max=0), self.hi.clamp(min=0)
        scale = (hi - lo).clamp_min(1e-8) / 255.0
        zero = (-lo / scale).round()
        q = (ste_round(x32 / scale) + zero).clamp(0, 255)
        return ((q - zero) * scale).to(x.dtype)


class QLinear(nn.Linear):
    def __init__(self, i, o, bias=True):
        super().__init__(i, o, bias=bias)
        self.lora_A = self.lora_B = None
        self.lora_scale, self.lora_drop = 1.0, nn.Identity()
        self.wq, self.per_channel, self.aq = False, True, FakeQuant()

    def add_lora(self, rank, alpha, dropout):
        r = min(rank, self.in_features, self.out_features)
        self.lora_A = nn.Parameter(torch.empty(r, self.in_features, device=self.weight.device))
        self.lora_B = nn.Parameter(torch.zeros(self.out_features, r, device=self.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.lora_scale, self.lora_drop = alpha / r, nn.Dropout(dropout)

    def forward(self, x):
        x = self.aq(x)
        w = self.weight
        if self.wq:
            # quantize the *effective* weight so LoRA-QAT sees the merged matrix
            if self.lora_A is not None:
                w = w + (self.lora_B @ self.lora_A) * self.lora_scale
            return F.linear(x, fake_quant_weight(w, self.per_channel), self.bias)
        out = F.linear(x, w, self.bias)
        if self.lora_A is not None:
            out = out + F.linear(F.linear(self.lora_drop(x), self.lora_A), self.lora_B) * self.lora_scale
        return out


class QConv(nn.Conv2d):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.wq, self.per_channel, self.aq = False, True, FakeQuant()

    def forward(self, x):
        w = fake_quant_weight(self.weight, self.per_channel) if self.wq else self.weight
        return self._conv_forward(self.aq(x), w, self.bias)


def inject_lora(model, rank, alpha, dropout, train_head):
    for p in model.parameters():
        p.requires_grad_(False)
    for b in model.blocks:
        for m in (b.q, b.k, b.v, b.proj, b.fc1, b.fc2):
            m.add_lora(rank, alpha, dropout)
            m.lora_A.requires_grad_(True)
            m.lora_B.requires_grad_(True)
    if train_head:
        for h in (model.head, model.head_dist):
            if h is not None:
                h.requires_grad_(True)


def set_quant(model, mode, per_channel=True, observer="minmax", pct=99.99):
    for m in model.modules():
        if isinstance(m, (QLinear, QConv)):
            m.wq, m.per_channel = mode in ("ptq", "qat"), per_channel
        if isinstance(m, FakeQuant):
            m.mode, m.observer, m.pct = mode, observer, pct


def reset_observers(model):
    for m in model.modules():
        if isinstance(m, FakeQuant):
            m.reset()


def size_mb(model, int8):
    """Estimated deployed size. LoRA factors count as merged into their base weight."""
    quantized = {id(m.weight): m for m in model.modules() if isinstance(m, (QLinear, QConv))}
    total = 0
    for name, p in model.named_parameters():
        if "lora_" in name:
            continue
        if int8 and id(p) in quantized:
            m = quantized[id(p)]
            total += p.numel() + 4 * (p.shape[0] if m.per_channel else 1)
        else:
            total += 4 * p.numel()
    return total / 1e6
