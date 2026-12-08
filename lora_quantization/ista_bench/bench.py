#!/usr/bin/env python3
"""LoRA vs full fine-tuning recovery, then PTQ vs QAT, grid searched per pruned model.

Stage 0  baseline: the pruned checkpoint as-is (FP32)
Stage 1  recovery: LoRA grid and full fine-tuning grid
Stage 2  quantization: PTQ grid and QAT grid on the best recovery of each type
Hyperparameters are chosen on a tuning split carved from train; val is only reported."""
import argparse, copy, gc, itertools, json, math, random, time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from model import load_model
from quant import FakeQuant, inject_lora, reset_observers, set_quant, size_mb

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def amp(enabled=True):
    dtype = torch.bfloat16 if DEVICE == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    return torch.autocast(DEVICE, dtype=dtype, enabled=enabled and dtype != torch.float32)


def sync():
    if DEVICE == "cuda":
        torch.cuda.synchronize()


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    top1 = top5 = n = 0
    for x, y in loader:
        x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
        with amp():
            logits = model(x)
        hit = logits.topk(5, 1).indices == y[:, None]
        top1 += hit[:, 0].sum().item(); top5 += hit.any(1).sum().item(); n += len(y)
    return 100 * top1 / n, 100 * top5 / n


def train(model, loader, epochs, lr, wd, accum, label):
    """Returns wall-clock training seconds (data loading included, evaluation excluded)."""
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": [p for p in params if p.ndim >= 2], "weight_decay": wd},
              {"params": [p for p in params if p.ndim < 2], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(groups, lr=lr)
    steps = max(1, math.ceil(len(loader) / accum) * epochs)
    warm = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else
                                              0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    sync(); start = time.perf_counter()
    for ep in range(epochs):
        model.train()
        total = 0.0
        opt.zero_grad(set_to_none=True)
        for i, (x, y) in enumerate(loader):
            x, y = x.to(DEVICE, non_blocking=True), y.to(DEVICE, non_blocking=True)
            with amp():
                logits = model(x)
            loss = F.cross_entropy(logits.float(), y, label_smoothing=0.1)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"{label}: loss became {loss.item()}")
            group = min(accum, len(loader) - (i // accum) * accum)
            (loss / group).backward()
            total += loss.item()
            if (i + 1) % accum == 0 or i + 1 == len(loader):
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
        print(f"  {label} epoch {ep + 1}/{epochs} loss {total / len(loader):.4f}", flush=True)
    sync()
    return time.perf_counter() - start


def trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


class Bench:
    def __init__(self, name, args, cfg, loaders):
        self.name, self.args, self.cfg, self.data = name, args, cfg, loaders
        self.out = Path(args.out) / name
        self.out.mkdir(parents=True, exist_ok=True)
        self.path = self.out / "results.jsonl"
        self.rows = {}
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                r = json.loads(line); self.rows[r["run_id"]] = r
        self.mc = cfg["models"][name]
        self.bs = self.mc["batch_size"]
        self.accum = self.mc.get("accum_steps", 1)

    def base(self):
        seed_all(self.args.seed)
        model, info = load_model(Path(self.args.ckpt_root) / self.mc["dir"], heads=self.mc.get("num_heads"))
        return model.to(DEVICE), info

    def build(self, recovery, hp):
        model, info = self.base()
        if recovery == "lora":
            inject_lora(model, hp["rank"], hp.get("alpha", hp["rank"]), hp.get("dropout", 0.0),
                        self.cfg["lora_train_head"] or info["new_head"])
        elif recovery == "none":
            for p in model.parameters():
                p.requires_grad_(False)
        return model, info

    def record(self, model, run_id, **row):
        tune = evaluate(model, self.data.tune(self.bs * 2))
        val = evaluate(model, self.data.val(self.bs * 2))
        row.update(run_id=run_id, model=self.name, tune_top1=tune[0], val_top1=val[0], val_top5=val[1])
        self.rows[run_id] = row
        with self.path.open("a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"[{self.name}] {run_id}: val top1 {val[0]:.2f} top5 {val[1]:.2f} "
              f"time {row['train_time_s']:.1f}s trainable {row['trainable_params']:,}", flush=True)

    def baseline(self):
        if "baseline" in self.rows:
            return
        model, info = self.build("none", {})
        print(f"[{self.name}] {json.dumps(info)}", flush=True)
        if info["new_head"]:
            print(f"[{self.name}] WARNING: no 1000-class head; baseline is chance level and "
                  "both recovery methods train a new head", flush=True)
        self.record(model, "baseline", stage="baseline", recovery="none", quant="fp32", hparams={},
                    train_time_s=0.0, trainable_params=0, total_params=info["params"],
                    size_mb=size_mb(model, False))

    def recover(self, kind):
        grid = self.cfg["recovery"][kind]
        keys = list(grid["grid"])
        ids = []
        for values in itertools.product(*(grid["grid"][k] for k in keys)):
            hp = dict(zip(keys, values))
            run_id = f"{kind}_" + "_".join(f"{k}{v}" for k, v in hp.items())
            ids.append(run_id)
            ckpt = self.out / f"{run_id}.pt"
            if run_id in self.rows and ckpt.exists():
                continue
            model, info = self.build(kind, hp)
            n = trainable(model)
            if DEVICE == "cuda":
                torch.cuda.reset_peak_memory_stats()
            secs = train(model, self.data.train(self.bs, self.args.seed), self.args.epochs or grid["epochs"],
                         hp["lr"], grid["weight_decay"], self.accum, f"{self.name}/{run_id}")
            torch.save(model.state_dict(), ckpt)
            self.record(model, run_id, stage="recovery", recovery=kind, quant="fp32", hparams=hp,
                        train_time_s=secs, trainable_params=n, total_params=info["params"],
                        size_mb=size_mb(model, False),
                        peak_gpu_gb=torch.cuda.max_memory_allocated() / 1e9 if DEVICE == "cuda" else None)
            del model; gc.collect()
        return ids

    def restore(self, recovery, run_id):
        hp = self.rows[run_id]["hparams"] if recovery != "none" else {}
        model, info = self.build(recovery, hp)
        if recovery != "none":
            model.load_state_dict(torch.load(self.out / f"{run_id}.pt", map_location=DEVICE), strict=False)
        elif info["new_head"]:
            return None, info
        return model, info

    def ptq(self, recovery, source):
        g = self.cfg["quantization"]["ptq"]
        for pc, obs, n in itertools.product(g["per_channel"], g["observer"], self.args.calib_sizes):
            run_id = f"ptq|{source}|pc{int(pc)}_{obs}_cal{n}"
            if run_id in self.rows:
                continue
            model, info = self.restore(recovery, source)
            if model is None:
                return
            model.eval()
            reset_observers(model)
            set_quant(model, "off", pc)
            for m in model.modules():
                if isinstance(m, FakeQuant):
                    m.mode, m.observer, m.pct = "observe", obs, g["percentile"]
            sync(); start = time.perf_counter()
            seen = 0
            with torch.no_grad():
                for x, _ in self.data.calib(self.bs):
                    x = x[: n - seen].to(DEVICE)
                    with amp():
                        model(x)
                    seen += len(x)
                    if seen >= n:
                        break
            sync(); secs = time.perf_counter() - start
            set_quant(model, "ptq", pc, obs, g["percentile"])
            self.record(model, run_id, stage="quant", recovery=recovery, quant="ptq", source=source,
                        hparams={"per_channel": pc, "observer": obs, "calib": seen},
                        train_time_s=secs, trainable_params=0, total_params=info["params"],
                        size_mb=size_mb(model, True))

    def qat(self, recovery, source):
        g = self.cfg["quantization"]["qat"]
        lrs = g["lr_lora"] if recovery == "lora" else g["lr_full"]
        epochs = self.args.qat_epochs or g["epochs"]
        for pc, lr in itertools.product(g["per_channel"], lrs):
            run_id = f"qat|{source}|pc{int(pc)}_lr{lr}_ep{epochs}"
            if run_id in self.rows:
                continue
            model, info = self.restore(recovery, source)
            if model is None:
                return
            # LoRA branch keeps training only adapters (+head); full branch trains everything
            if recovery == "none":
                for p in model.parameters():
                    p.requires_grad_(True)
            n = trainable(model)
            set_quant(model, "qat", pc)
            secs = train(model, self.data.train(self.bs, self.args.seed), epochs, lr,
                         g["weight_decay"], self.accum, f"{self.name}/{run_id}")
            self.record(model, run_id, stage="quant", recovery=recovery, quant="qat", source=source,
                        hparams={"per_channel": pc, "lr": lr, "epochs": epochs},
                        train_time_s=secs, trainable_params=n, total_params=info["params"],
                        size_mb=size_mb(model, True))
            del model; gc.collect()

    def run(self):
        self.baseline()
        sources = {}
        for kind in ("lora", "full"):
            ids = self.recover(kind)
            sources[kind] = ids if self.args.quantize_all else [max(ids, key=lambda i: self.rows[i]["tune_top1"])]
        if self.cfg["quantization"]["include_unrecovered"]:
            sources["none"] = ["baseline"]
        for kind, ids in sources.items():
            for src in ids:
                self.ptq(kind, src)
                self.qat(kind, src)
        report(self.args.out)


def report(out):
    rows = {}
    for f in Path(out).glob("*/results.jsonl"):
        for line in f.read_text().splitlines():
            r = json.loads(line); rows[(r["model"], r["run_id"])] = r
    if not rows:
        return print("no results yet")
    df = pd.DataFrame(rows.values())
    df.to_csv(Path(out) / "all_runs.csv", index=False)
    best = df.loc[df.groupby(["model", "recovery", "quant"])["tune_top1"].idxmax()].copy()
    for i, r in best.iterrows():
        grid = df[(df.model == r.model) & (df.recovery == r.recovery) & (df["quant"] == r["quant"])]
        best.loc[i, "n_trials"] = len(grid)
        best.loc[i, "grid_time_s"] = grid.train_time_s.sum()
        src = rows.get((r.model, r.get("source"))) if r.stage == "quant" else None
        best.loc[i, "pipeline_time_s"] = r.train_time_s + (src["train_time_s"] if src else 0)
    cols = ["model", "recovery", "quant", "val_top1", "val_top5", "train_time_s", "pipeline_time_s",
            "grid_time_s", "n_trials", "trainable_params", "total_params", "size_mb", "hparams"]
    best = best.sort_values(["model", "recovery", "quant"])[cols]
    best.to_csv(Path(out) / "summary.csv", index=False)
    def cell(v):
        return f"{v:.2f}" if isinstance(v, float) else str(v)
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(cell(v) for v in r) + " |" for r in best.itertuples(index=False)]
    (Path(out) / "summary.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=str(Path(__file__).with_name("grid.yaml")))
    ap.add_argument("--ckpt-root", default="ISTA pruning")
    ap.add_argument("--out", default="results")
    ap.add_argument("--models", nargs="+")
    ap.add_argument("--inspect", action="store_true", help="load checkpoints, print shapes, exit")
    ap.add_argument("--baseline-only", action="store_true")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--quantize-all", action="store_true", help="quantize every recovery trial, not only the best")
    ap.add_argument("--train-shards", type=int, default=0,
                    help="0 = load_dataset('ILSVRC/imagenet-1k'); N = download only N train shards")
    ap.add_argument("--train-per-class", type=int, default=100)
    ap.add_argument("--tune-per-class", type=int, default=5)
    ap.add_argument("--val-limit", type=int, default=0, help="0 = all 50k")
    ap.add_argument("--calib-sizes", type=int, nargs="+", default=[1024])
    ap.add_argument("--epochs", type=int, help="override recovery epochs")
    ap.add_argument("--qat-epochs", type=int)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = yaml.safe_load(Path(args.config).read_text())
    # PyYAML reads "1e-5" as a string; coerce all learning rates
    for g in cfg["recovery"].values():
        g["grid"]["lr"] = [float(v) for v in g["grid"]["lr"]]
    for k in ("lr_full", "lr_lora"):
        cfg["quantization"]["qat"][k] = [float(v) for v in cfg["quantization"]["qat"][k]]
    names = args.models or list(cfg["models"])
    if args.report:
        return report(args.out)
    if args.inspect:
        for n in names:
            m, info = load_model(Path(args.ckpt_root) / cfg["models"][n]["dir"],
                                 heads=cfg["models"][n].get("num_heads"))
            with torch.no_grad():
                shape = tuple(m.eval()(torch.zeros(1, 3, 224, 224)).shape)
            print(n, json.dumps(info), "output", shape)
        return
    from data import Loaders
    pp = cfg["preprocess"]
    loaders = Loaders(args, pp["size"], pp["mean"], pp["std"])
    torch.backends.cuda.matmul.allow_tf32 = True
    for n in names:
        b = Bench(n, args, cfg, loaders)
        if args.baseline_only:
            b.baseline(); report(args.out)
        else:
            b.run()


if __name__ == "__main__":
    main()
