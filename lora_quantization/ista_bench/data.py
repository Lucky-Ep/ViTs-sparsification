"""ImageNet-1k from Hugging Face (gated: accept the terms and set HF_TOKEN)."""
import random
from collections import defaultdict

import torch
from datasets import Image, load_dataset
from huggingface_hub import HfApi, snapshot_download
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T
from torchvision.transforms import InterpolationMode as IM

REPO = "ILSVRC/imagenet-1k"


def _files(split, limit=0):
    names = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if f.endswith(".parquet") and f.split("/")[-1].startswith(split))
    if not names:
        raise RuntimeError(f"no parquet files for split '{split}' in {REPO}")
    if limit and limit < len(names):  # spread the picked shards across the whole split
        names = [names[int(i * len(names) / limit)] for i in range(limit)]
    root = snapshot_download(REPO, repo_type="dataset", allow_patterns=names)
    return [f"{root}/{n}" for n in names]


def load_splits(train_shards):
    if not train_shards:  # default: the standard full-dataset load
        ds = load_dataset(REPO)
        return ds["train"], ds["validation"]
    out = {}  # optional: fetch only some train shards to save disk and time
    for split, limit in (("train", train_shards), ("validation", 0)):
        ds = load_dataset("parquet", data_files={split: _files(split, limit)}, split=split)
        out[split] = ds.cast_column("image", Image())
    return out["train"], out["validation"]


def split_indices(labels, train_per_class, tune_per_class, seed):
    """Disjoint, class-balanced train and tuning indices, both drawn from the train split."""
    by_class = defaultdict(list)
    for i, y in enumerate(labels):
        by_class[y].append(i)
    rng, train, tune, short = random.Random(seed), [], [], 0
    for y in sorted(by_class):
        idx = by_class[y]
        rng.shuffle(idx)
        tune += idx[:tune_per_class]
        picked = idx[tune_per_class:tune_per_class + train_per_class]
        short += len(picked) < train_per_class
        train += picked
    print(f"[data] classes={len(by_class)} train={len(train)} tune={len(tune)} "
          f"classes_below_{train_per_class}={short}", flush=True)
    return train, tune


class HFImages(Dataset):
    def __init__(self, ds, indices, tf):
        self.ds, self.indices, self.tf = ds, indices, tf

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        row = self.ds[int(self.indices[i])]
        return self.tf(row["image"].convert("RGB")), row["label"]


def transforms(train, size=224, mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)):
    head = ([T.RandomResizedCrop(size, interpolation=IM.BICUBIC), T.RandomHorizontalFlip()] if train
            else [T.Resize(int(size / 0.875), interpolation=IM.BICUBIC), T.CenterCrop(size)])
    return T.Compose(head + [T.ToTensor(), T.Normalize(mean, std)])


class Loaders:
    def __init__(self, args, size, mean, std):
        train, val = load_splits(args.train_shards)
        tr_idx, tune_idx = split_indices(train["label"], args.train_per_class, args.tune_per_class, args.seed)
        rng = random.Random(args.seed + 1)
        calib_idx = rng.sample(tr_idx, min(max(args.calib_sizes), len(tr_idx)))
        val_idx = list(range(len(val)))
        if args.val_limit:
            val_idx = random.Random(args.seed).sample(val_idx, min(args.val_limit, len(val_idx)))
        ev = transforms(False, size, mean, std)
        self.train_ds = HFImages(train, tr_idx, transforms(True, size, mean, std))
        self.calib_ds = HFImages(train, calib_idx, ev)
        self.tune_ds = HFImages(train, tune_idx, ev)
        self.val_ds = HFImages(val, val_idx, ev)
        self.workers = args.workers

    def _dl(self, ds, bs, shuffle=False, seed=0):
        g = torch.Generator().manual_seed(seed)
        return DataLoader(ds, batch_size=bs, shuffle=shuffle, num_workers=self.workers, generator=g,
                          pin_memory=torch.cuda.is_available(), drop_last=shuffle and len(ds) >= bs)

    def train(self, bs, seed): return self._dl(self.train_ds, bs, True, seed)
    def calib(self, bs): return self._dl(self.calib_ds, bs)
    def tune(self, bs): return self._dl(self.tune_ds, bs)
    def val(self, bs): return self._dl(self.val_ds, bs)
