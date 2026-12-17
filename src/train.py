"""Train a species classifier.

Usage:
    python -m src.train                       # uses config.yaml
    python -m src.train --epochs 3 --no-pretrained
"""
import argparse
import json
from collections import Counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
from tqdm import tqdm

from src.dataset import build_loader, save_splits, scan_folder, split_samples
from src.model import build_model, save_checkpoint
from src.utils import ensure_dir, get_device, load_config, set_seed


def run_epoch(model, loader, criterion, device, optimizer=None):
    train = optimizer is not None
    model.train(train)
    total_loss, correct, n = 0.0, 0, 0
    all_preds, all_labels = [], []
    with torch.set_grad_enabled(train):
        for x, y in tqdm(loader, leave=False, desc="train" if train else "eval"):
            x, y = x.to(device), y.to(device)
            out = model(x)
            loss = criterion(out, y)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            total_loss += loss.item() * x.size(0)
            preds = out.argmax(1)
            correct += (preds == y).sum().item()
            n += x.size(0)
            all_preds += preds.cpu().tolist()
            all_labels += y.cpu().tolist()
    return total_loss / n, correct / n, all_preds, all_labels


def plot_history(history, path):
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(history["train_loss"], label="train")
    ax[0].plot(history["val_loss"], label="val")
    ax[0].set_title("Loss"); ax[0].set_xlabel("epoch"); ax[0].legend()
    ax[1].plot(history["train_acc"], label="train")
    ax[1].plot(history["val_acc"], label="val")
    ax[1].set_title("Accuracy"); ax[1].set_xlabel("epoch"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config.yaml")
    p.add_argument("--data-dir")
    p.add_argument("--arch")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--lr", type=float)
    p.add_argument("--no-pretrained", action="store_true")
    args = p.parse_args()

    cfg = load_config(args.config)
    for key in ("data_dir", "arch", "epochs", "batch_size", "lr"):
        v = getattr(args, key)
        if v is not None:
            cfg[key] = v
    if args.no_pretrained:
        cfg["pretrained"] = False

    set_seed(cfg["seed"])
    device = get_device()
    out_dir = ensure_dir(cfg["output_dir"])
    ensure_dir("models")
    print(f"Device: {device}")

    samples, classes = scan_folder(cfg["data_dir"])
    splits = split_samples(samples, cfg["val_frac"], cfg["test_frac"], cfg["seed"])
    save_splits(splits, classes, out_dir / "splits.json")
    print(f"Classes ({len(classes)}): {classes}")
    print({k: len(v) for k, v in splits.items()})

    train_loader = build_loader(splits["train"], cfg["img_size"], cfg["batch_size"], True, cfg["num_workers"])
    val_loader = build_loader(splits["val"], cfg["img_size"], cfg["batch_size"], False, cfg["num_workers"])

    # Class-weighted loss: wildlife datasets are heavily imbalanced
    counts = Counter(l for _, l in splits["train"])
    weights = torch.tensor([len(splits["train"]) / (len(classes) * max(counts.get(i, 1), 1))
                            for i in range(len(classes))], dtype=torch.float32).to(device)
    criterion = nn.CrossEntropyLoss(weight=weights)

    model = build_model(cfg["arch"], len(classes), cfg["pretrained"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg["epochs"])

    history = {"train_loss": [], "train_acc": [], "val_loss": [], "val_acc": []}
    best_acc = -1.0
    for epoch in range(1, cfg["epochs"] + 1):
        tl, ta, _, _ = run_epoch(model, train_loader, criterion, device, optimizer)
        vl, va, _, _ = run_epoch(model, val_loader, criterion, device)
        scheduler.step()
        for k, v in zip(history, (tl, ta, vl, va)):
            history[k].append(v)
        print(f"Epoch {epoch}/{cfg['epochs']}  train loss {tl:.4f} acc {ta:.3f} | val loss {vl:.4f} acc {va:.3f}")
        if va > best_acc:
            best_acc = va
            save_checkpoint(model, classes, cfg["arch"], cfg["img_size"], cfg["model_path"])
            print(f"  saved best model -> {cfg['model_path']}")

    with open(out_dir / "history.json", "w") as f:
        json.dump(history, f, indent=1)
    plot_history(history, out_dir / "training_curves.png")
    print(f"Done. Best val accuracy: {best_acc:.3f}")


if __name__ == "__main__":
    main()
