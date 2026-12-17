"""Generate a small SYNTHETIC camera-trap-like dataset so the whole pipeline runs
without downloading anything. Replace with real data for your final results.

Usage: python scripts/make_demo_data.py [--per-class 60]
"""
import argparse
import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

SIZE = 224


def background(rng):
    base = rng.randint(60, 140)
    arr = np.random.default_rng(rng.randint(0, 10**6)).normal(base, 18, (SIZE, SIZE, 3)).clip(0, 255)
    img = Image.fromarray(arr.astype("uint8")).filter(ImageFilter.GaussianBlur(2))
    if rng.random() < 0.3:                      # night / infrared look
        img = img.convert("L").convert("RGB")
    return img


def draw_animal(img, cls, rng):
    d = ImageDraw.Draw(img)
    x, y = rng.randint(40, 120), rng.randint(40, 120)
    s = rng.randint(50, 80)
    if cls == "deer":
        d.ellipse([x, y, x + s + 20, y + s], fill=(139, 90, 43))
        d.line([x + s, y, x + s + 10, y - 25], fill=(90, 60, 30), width=4)
    elif cls == "fox":
        d.polygon([(x, y + s), (x + s, y + s), (x + s // 2, y)], fill=(210, 110, 30))
    elif cls == "boar":
        d.rectangle([x, y, x + s + 25, y + s - 15], fill=(55, 55, 60))
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()
    rng = random.Random(0)
    for cls in ["deer", "fox", "boar", "empty"]:
        d = Path(args.out) / cls
        d.mkdir(parents=True, exist_ok=True)
        for i in range(args.per_class):
            img = background(rng)
            if cls != "empty":
                img = draw_animal(img, cls, rng)
            img.save(d / f"{cls}_{i:03d}.jpg", quality=90)
    print(f"Demo dataset written to {args.out} (4 classes x {args.per_class} images)")


if __name__ == "__main__":
    main()
