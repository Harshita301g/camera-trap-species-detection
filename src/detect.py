"""MegaDetector-style pipeline: DETECT (animal / person / vehicle) -> CLASSIFY species.

Outputs (in --out-dir, default outputs/detections):
    annotated/<image>.jpg   boxes + species labels drawn on each image
    detections.json         MegaDetector-format batch results
    detections.csv          one row per detection (easy to open in Excel)

Backends:
    --backend sparrow   MegaDetector v6 through Sparrow Engine (pip install sparrow-engine)
    --backend yolo      generic COCO YOLOv8 (animals only; pip install ultralytics)

Usage:
    python -m src.detect --input data/test_images
    python -m src.detect --input photo.jpg --backend yolo --det-conf 0.3
"""
import argparse
import json
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from src.dataset import IMG_EXT
from src.model import load_checkpoint
from src.predict import predict_image
from src.utils import ensure_dir, get_device, load_config

# MegaDetector category ids
CATEGORIES = {"1": "animal", "2": "person", "3": "vehicle"}
CAT_BY_NAME = {v: k for k, v in CATEGORIES.items()}
COLORS = {"animal": "lime", "person": "red", "vehicle": "cyan"}


def detect_sparrow(path, model_name, conf):
    import sparrow_engine
    res = sparrow_engine.detect(str(path), model=model_name)[0]
    out = []
    for d in res.detections:
        if d.confidence < conf:
            continue
        b = d.bbox  # normalised [0,1]
        x2 = getattr(b, "x_max", None)
        y2 = getattr(b, "y_max", None)
        if x2 is None:
            x2, y2 = b.x_min + b.width, b.y_min + b.height
        out.append((str(d.label).lower(), float(d.confidence), (b.x_min, b.y_min, x2, y2)))
    return out


_YOLO = None
COCO_ANIMALS = set(range(14, 24))


def detect_yolo(path, _model_name, conf):
    global _YOLO
    from ultralytics import YOLO
    if _YOLO is None:
        _YOLO = YOLO("yolov8n.pt")
    r = _YOLO(str(path), conf=conf, verbose=False)[0]
    out = []
    for b in r.boxes:
        c = int(b.cls)
        name = "animal" if c in COCO_ANIMALS else "person" if c == 0 else \
            "vehicle" if c in (2, 5, 7) else None
        if name:
            x1, y1, x2, y2 = b.xyxy[0].tolist()
            h, w = r.orig_shape
            out.append((name, float(b.conf), (x1 / w, y1 / h, x2 / w, y2 / h)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--input", required=True, help="image file or folder")
    ap.add_argument("--out-dir", default="outputs/detections")
    ap.add_argument("--backend", choices=["sparrow", "yolo"], default="sparrow")
    ap.add_argument("--detector", default="MDV6-yolov10-c", help="Sparrow Engine model name")
    ap.add_argument("--det-conf", type=float, default=0.2)
    args = ap.parse_args()

    try:
        detect = detect_sparrow if args.backend == "sparrow" else detect_yolo
        if args.backend == "sparrow":
            import sparrow_engine  # noqa: F401
        else:
            import ultralytics  # noqa: F401
    except ImportError:
        raise SystemExit("Backend not installed. Run: pip install -r requirements-optional.txt")

    cfg = load_config(args.config)
    device = get_device()
    clf = None
    if Path(cfg["model_path"]).exists():
        clf, classes, img_size = load_checkpoint(cfg["model_path"], device)
    else:
        print("No trained classifier found - animals will be labelled 'animal' only.")

    src = Path(args.input)
    paths = [src] if src.is_file() else sorted(
        p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT)
    out_dir = ensure_dir(args.out_dir)
    ann_dir = ensure_dir(out_dir / "annotated")

    images_json, rows = [], []
    for p in paths:
        img = Image.open(p).convert("RGB")
        W, H = img.size
        draw = ImageDraw.Draw(img)
        dets_json = []
        for name, conf, (x1, y1, x2, y2) in detect(p, args.detector, args.det_conf):
            if name not in CAT_BY_NAME:
                continue
            px = [int(x1 * W), int(y1 * H), int(x2 * W), int(y2 * H)]
            species, sp_conf = None, None
            if name == "animal" and clf is not None and px[2] > px[0] and px[3] > px[1]:
                label, sp_conf = predict_image(clf, classes, img_size, img.crop(px), device, 1)[0]
                species = label if sp_conf >= cfg["conf_threshold"] else "uncertain"
            text = f"{species or name} {conf:.0%}"
            draw.rectangle(px, outline=COLORS[name], width=max(2, W // 300))
            draw.text((px[0] + 4, px[1] + 4), text, fill=COLORS[name])
            det = {"category": CAT_BY_NAME[name], "conf": round(conf, 4),
                   "bbox": [round(x1, 4), round(y1, 4), round(x2 - x1, 4), round(y2 - y1, 4)]}
            if species:
                det["species"] = species
                det["species_conf"] = round(sp_conf, 4)
            dets_json.append(det)
            rows.append({"image": str(p), "category": name, "detection_conf": round(conf, 4),
                         "species": species, "species_conf": None if sp_conf is None else round(sp_conf, 4),
                         "x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2})
        images_json.append({"file": str(p), "max_detection_conf": max([d["conf"] for d in dets_json], default=0.0),
                            "detections": dets_json})
        img.save(ann_dir / f"{p.stem}.jpg")
        summary = ", ".join(f"{d.get('species', CATEGORIES[d['category']])}({d['conf']:.2f})" for d in dets_json)
        print(f"{p.name}: {summary or 'empty'}")

    with open(out_dir / "detections.json", "w") as f:
        json.dump({"info": {"detector": args.detector if args.backend == "sparrow" else "yolov8n",
                            "detector_threshold": args.det_conf},
                   "detection_categories": CATEGORIES, "images": images_json}, f, indent=1)
    pd.DataFrame(rows).to_csv(out_dir / "detections.csv", index=False)
    print(f"\n{len(paths)} images processed -> {out_dir}/ (annotated/, detections.json, detections.csv)")


if __name__ == "__main__":
    main()
