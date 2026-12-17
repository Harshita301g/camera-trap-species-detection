"""Predict species for one image or a whole folder.

Usage:
    python -m src.predict --image path/to/img.jpg
    python -m src.predict --folder path/to/images --csv outputs/predictions.csv
"""
import argparse
from pathlib import Path

import pandas as pd
import torch
from PIL import Image

from src.dataset import IMG_EXT, get_transforms
from src.model import load_checkpoint
from src.utils import get_device, load_config


@torch.no_grad()
def predict_image(model, classes, img_size, image, device, topk=3):
    """image: path or PIL.Image. Returns list of (class, probability), best first."""
    if not isinstance(image, Image.Image):
        image = Image.open(image)
    x = get_transforms(img_size, train=False)(image.convert("RGB")).unsqueeze(0).to(device)
    probs = torch.softmax(model(x), dim=1)[0]
    k = min(topk, len(classes))
    p, idx = probs.topk(k)
    return [(classes[i], float(v)) for v, i in zip(p.cpu(), idx.cpu())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--image")
    ap.add_argument("--folder")
    ap.add_argument("--csv", default="outputs/predictions.csv")
    args = ap.parse_args()
    if not args.image and not args.folder:
        ap.error("Provide --image or --folder")

    cfg = load_config(args.config)
    device = get_device()
    model, classes, img_size = load_checkpoint(cfg["model_path"], device)
    thr = cfg["conf_threshold"]

    paths = [Path(args.image)] if args.image else sorted(
        p for p in Path(args.folder).rglob("*") if p.suffix.lower() in IMG_EXT)
    rows = []
    for p in paths:
        top = predict_image(model, classes, img_size, p, device)
        label, conf = top[0]
        rows.append({"image": str(p), "prediction": label if conf >= thr else "uncertain",
                     "confidence": round(conf, 4), "top3": "; ".join(f"{c}:{s:.2f}" for c, s in top)})
        print(f"{p.name}: {rows[-1]['prediction']} ({conf:.2%})")
    if args.folder:
        Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(args.csv, index=False)
        print(f"Saved {len(rows)} predictions -> {args.csv}")


if __name__ == "__main__":
    main()
