"""ImageNet streaming and reusable local subsets."""

from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
TOKEN_FILE = ROOT / ".hf_token"
CACHE = ROOT / ".cache"
DATASET_ID = "ILSVRC/imagenet-1k"

PREPROCESS = transforms.Compose([
    transforms.Resize(256, interpolation=transforms.InterpolationMode.BICUBIC),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
])


def read_token():
    token = TOKEN_FILE.read_text(encoding="utf-8-sig").strip() if TOKEN_FILE.exists() else ""
    if not token.startswith("hf_") or any(char.isspace() for char in token):
        raise SystemExit(f"Paste your Hugging Face token on one line in {TOKEN_FILE}")
    return token


def open_stream(split, revision):
    token = read_token()
    from datasets import load_dataset

    stream = load_dataset(DATASET_ID, split=split, revision=revision,
                          streaming=True, token=token, cache_dir=str(CACHE / "hub"))
    if stream.features is None or set(stream.features) != {"image", "label"}:
        raise ValueError("Expected ImageNet image and label columns.")
    if getattr(stream.features["label"], "num_classes", None) != 1000:
        raise ValueError("Expected the ImageNet-1K (1,000-class) label mapping.")
    return stream


def check_access(revision):
    sample = next(iter(open_stream("validation", revision)))
    image = sample["image"].convert("RGB")
    print(f"ImageNet validation access OK | image {image.size} | label index {sample['label']}")


def sample_rows(split, count, seed, revision):
    from datasets import Image

    stream = open_stream(split, revision).cast_column("image", Image(decode=False))
    if count < (1281167 if split == "train" else 50000):
        stream = stream.shuffle(seed=seed, buffer_size=2048)
    total = 0
    for sample in islice(stream, count):
        label = int(sample["label"])
        if not 0 <= label < 1000:
            raise ValueError(f"Unexpected ImageNet label index {label} in {split}.")
        yield {"image": sample["image"], "label": label}
        total += 1
    if total != count:
        raise RuntimeError(f"Expected {count} samples in {split}, received {total}.")


def cached_subset(split, count, seed, revision):
    from datasets import Dataset, Features, Image, Value

    # The token is read inside the generator, so it is absent from cache keys and metadata.
    return Dataset.from_generator(
        sample_rows, cache_dir=str(CACHE / "subsets"),
        gen_kwargs={"split": split, "count": count, "seed": seed, "revision": revision},
        features=Features({"image": Image(), "label": Value("int64")}),
    )


def collate(samples):
    return {
        "pixel_values": torch.stack([PREPROCESS(sample["image"].convert("RGB")) for sample in samples]),
        "labels": torch.tensor([sample["label"] for sample in samples], dtype=torch.long),
        "indices": torch.tensor([sample["index"] for sample in samples], dtype=torch.long),
    }


def make_loader(dataset, batch_size, *, shuffle=False, seed=0):
    dataset = dataset.add_column("index", list(range(len(dataset))))
    return DataLoader(dataset, batch_size=batch_size, collate_fn=collate, shuffle=shuffle,
                      generator=torch.Generator().manual_seed(seed), num_workers=0)
