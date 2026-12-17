"""Evaluate the best checkpoint on the held-out test split.

Usage: python -m src.evaluate
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix

from src.dataset import build_loader, load_splits
from src.model import load_checkpoint
from src.train import run_epoch
from src.utils import ensure_dir, get_device, load_config


def plot_confusion(cm, classes, path):
    cmn = cm.astype(float) / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(1.2 * len(classes) + 3, 1.0 * len(classes) + 2.5))
    im = ax.imshow(cmn, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(classes))); ax.set_yticks(range(len(classes)))
    ax.set_xticklabels(classes, rotation=45, ha="right"); ax.set_yticklabels(classes)
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cmn[i, j] > 0.5 else "black")
    ax.set_xlabel("Predicted"); ax.set_ylabel("True"); ax.set_title("Confusion matrix (test)")
    fig.colorbar(im); fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = get_device()
    out_dir = ensure_dir(cfg["output_dir"])

    model, classes, img_size = load_checkpoint(cfg["model_path"], device)
    splits, _ = load_splits(out_dir / "splits.json")
    loader = build_loader(splits["test"], img_size, cfg["batch_size"], False, cfg["num_workers"])
    loss, acc, preds, labels = run_epoch(model, loader, nn.CrossEntropyLoss(), device)

    print(f"Test loss {loss:.4f}  accuracy {acc:.4f}  (n={len(labels)})")
    labels_idx = list(range(len(classes)))
    report = classification_report(labels, preds, labels=labels_idx, target_names=classes,
                                   zero_division=0, output_dict=True)
    print(classification_report(labels, preds, labels=labels_idx, target_names=classes, zero_division=0))
    cm = confusion_matrix(labels, preds, labels=labels_idx)
    plot_confusion(cm, classes, out_dir / "confusion_matrix.png")
    with open(out_dir / "metrics.json", "w") as f:
        json.dump({"test_loss": loss, "test_accuracy": acc, "report": report}, f, indent=1)
    print(f"Saved metrics + confusion matrix to {out_dir}/")


if __name__ == "__main__":
    main()
