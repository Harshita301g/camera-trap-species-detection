"""Dataset utilities for camera-trap images.

Expected folder layout (one sub-folder per class / species):

    data/raw/
        deer/  img001.jpg ...
        fox/   ...
        empty/ ...
"""
import json
import random
from pathlib import Path

from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def scan_folder(data_dir):
    """Return (samples, classes); samples = [(path, class_index), ...]."""
    root = Path(data_dir)
    if not root.exists():
        raise FileNotFoundError(f"Data folder not found: {root}")
    classes = sorted(d.name for d in root.iterdir() if d.is_dir())
    if not classes:
        raise RuntimeError(
            f"No class sub-folders in {root}. Run `python scripts/make_demo_data.py` "
            "for demo data, or add your own images."
        )
    samples = []
    for idx, cls in enumerate(classes):
        for p in sorted((root / cls).rglob("*")):
            if p.suffix.lower() in IMG_EXT:
                samples.append((str(p), idx))
    if not samples:
        raise RuntimeError(f"No images found under {root}")
    return samples, classes


def split_samples(samples, val_frac=0.15, test_frac=0.15, seed=42):
    """Stratified split so every species appears in train/val/test."""
    rng = random.Random(seed)
    by_class = {}
    for path, label in samples:
        by_class.setdefault(label, []).append((path, label))
    train, val, test = [], [], []
    for items in by_class.values():
        rng.shuffle(items)
        n = len(items)
        n_test = int(round(n * test_frac))
        n_val = int(round(n * val_frac))
        test += items[:n_test]
        val += items[n_test:n_test + n_val]
        train += items[n_test + n_val:]
    for s in (train, val, test):
        rng.shuffle(s)
    return {"train": train, "val": val, "test": test}


def save_splits(splits, classes, path):
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"classes": classes, "splits": splits}, f, indent=1)


def load_splits(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    splits = {k: [tuple(x) for x in v] for k, v in d["splits"].items()}
    return splits, d["classes"]


def get_transforms(img_size=224, train=True):
    if train:
        # Augmentations chosen for camera traps: day/night (IR) lighting, flips, partial views
        return transforms.Compose([
            transforms.RandomResizedCrop(img_size, scale=(0.6, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(10),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
            transforms.RandomGrayscale(p=0.15),
            transforms.ToTensor(),
            transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
        ])
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


class CameraTrapDataset(Dataset):
    def __init__(self, samples, transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, label


def build_loader(samples, img_size, batch_size, train, num_workers=0):
    ds = CameraTrapDataset(samples, get_transforms(img_size, train))
    return DataLoader(ds, batch_size=batch_size, shuffle=train, num_workers=num_workers)
