<div align="center">

![Banner](docs/images/banner.png)

# 🦌 Camera-Trap Species Detection

**Open-source AI for wildlife monitoring and conservation.**

Detect animals, people and vehicles in camera-trap images, then identify the species, using transfer learning in PyTorch.

[![CI](https://github.com/Harshita301g/camera-trap-species-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Harshita301g/camera-trap-species-detection/actions)
![Python](https://img.shields.io/badge/python-3.9%2B-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

[Quick start](#-quick-start) · [Projects](#projects) · [Results](#results) · [Cite us](#cite-us) · [Contributing](#contributing)

</div>

---

## 📣 Announcements

### Detect → Classify: one pipeline for camera-trap review
Reviewing camera-trap photos by hand takes conservationists thousands of hours, and most images are empty. This project automates the first pass: a detector finds animals, people and vehicles, and a species classifier trained on your own data names each animal. Low-confidence predictions are flagged `uncertain` so a person can review them.

### Built on the SPARROW ecosystem
Detection uses **MegaDetector v6 through [Sparrow Engine](https://github.com/microsoft/SPARROW-Engine)** (`pip install sparrow-engine`), the inference engine from the Microsoft AI for Good Lab that replaces the retired PyTorch-Wildlife package. A generic YOLOv8 backend is available as a fallback.

### Recent updates
- **Detect → Classify pipeline** with MegaDetector-format output (`detections.json`, `detections.csv`, annotated images)
- **Species classifier** with ResNet18 / MobileNetV3 / EfficientNet-B0, class-weighted loss and camera-trap-aware augmentation
- **Streamlit demo**, unit tests and GitHub Actions CI

---

## Projects

Not sure where to start? Pick the task you need.

### This repository

| Component | What it is | Run it |
|-----------|------------|--------|
| **Species classifier** | Transfer-learning image classifier trained on your species folders | `python -m src.train` |
| **Evaluation** | Accuracy, per-species precision/recall/F1, confusion matrix | `python -m src.evaluate` |
| **Batch prediction** | Classify a folder of images to CSV, with an `uncertain` flag | `python -m src.predict --folder <dir>` |
| **Detect → Classify** | Boxes for animal / person / vehicle, species on each animal crop | `python -m src.detect --input <dir>` |
| **Web demo** | Upload photos and see species probabilities | `streamlit run app/streamlit_app.py` |

### Related open-source projects used or recommended

| Repo | What it is |
|------|------------|
| [microsoft/MegaDetector](https://github.com/microsoft/MegaDetector) | AI model for detecting animals, people and vehicles in camera-trap images |
| [microsoft/SPARROW-Engine](https://github.com/microsoft/SPARROW-Engine) | Inference engine (Rust, ONNX Runtime) with the model zoo; Python package `sparrow-engine` |
| [microsoft/MegaDetector-Classifier](https://github.com/microsoft/MegaDetector-Classifier) | Camera-trap species classification and fine-tuning for your own regions |
| [microsoft/SPARROW-Playground](https://github.com/microsoft/SPARROW-Playground) | Notebooks and scripts for trying the SPARROW tools on your own data |
| [microsoft/Biodiversity](https://github.com/microsoft/Biodiversity) | Hub and project catalogue for the whole ecosystem |

---

## 🚀 Quick start

**1. Set up** (open the folder that directly contains `requirements.txt`)

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

**2. Run the whole pipeline on synthetic demo data** (no downloads)

```bash
python scripts/make_demo_data.py
python -m src.train --epochs 5 --no-pretrained
python -m src.evaluate
python -m src.predict --folder data/raw
streamlit run app/streamlit_app.py
```

> The demo images are synthetic shapes, only for checking that the code runs. Do not report demo numbers as results.

Outputs: `models/best.pt`, `outputs/training_curves.png`, `outputs/confusion_matrix.png`, `outputs/metrics.json`.

### Using real data

Put images in one folder per species:

```
data/raw/
├── leopard/*.jpg
├── deer/*.jpg
└── empty/*.jpg        # keep an "empty" class: most camera-trap images have no animal
```

```bash
python -m src.train        # ImageNet-pretrained weights (internet needed once)
python -m src.evaluate
```

Public datasets: [Snapshot Serengeti](https://lila.science/datasets/snapshot-serengeti) · [Caltech Camera Traps](https://lila.science/datasets/caltech-camera-traps) · [LILA BC](https://lila.science)

### Detect animals, people and vehicles, then name the species

```bash
pip install -r requirements-optional.txt                # installs sparrow-engine
python -m src.detect --input path/to/images             # MegaDetector v6 + your classifier
python -m src.detect --input photo.jpg --backend yolo   # fallback without Sparrow Engine
```

Sparrow Engine reads models from `~/.sparrow-engine/models`. Download the MegaDetector model from the Sparrow Model Zoo (see the [project catalogue](https://microsoft.github.io/Biodiversity/ecosystem/)). Without a trained classifier, animals are labelled `animal` only.

Output follows the MegaDetector batch format; `bbox` is `[x_min, y_min, width, height]`, normalised to 0–1:

```json
{"detection_categories": {"1": "animal", "2": "person", "3": "vehicle"},
 "images": [{"file": "IMG_0001.jpg", "max_detection_conf": 0.97,
   "detections": [{"category": "1", "conf": 0.97, "bbox": [0.31, 0.42, 0.25, 0.30],
                   "species": "deer", "species_conf": 0.94}]}]}
```

### Configuration

Edit `config.yaml` or override from the command line: `--arch mobilenet_v3_small --epochs 15 --lr 0.0005`.

---

## Repository layout

```
.
├── config.yaml                # hyper-parameters
├── data/raw/<species>/*.jpg   # your dataset
├── docs/images/               # README images
├── src/                       # dataset, model, train, evaluate, predict, detect, utils
├── scripts/make_demo_data.py  # synthetic demo data
├── app/streamlit_app.py       # web demo
├── tests/                     # unit tests (pytest -q)
└── .github/workflows/ci.yml   # CI
```

---

## Results

Replace `TBD` with your numbers from `outputs/metrics.json` after training on real data.

| Model | Dataset | Test accuracy | Macro-F1 |
|-------|---------|---------------|----------|
| ResNet18 (pretrained) | _TBD_ | _TBD_ | _TBD_ |

### Training curves

![Training curves](docs/images/training_curves.png)

### Confusion matrix

![Confusion matrix](docs/images/confusion_matrix.png)

> These figures come from the synthetic demo dataset. Replace them after training on real camera-trap images.

## Limitations

- The classifier only recognises the species it was trained on; any other animal is forced into the closest known class. The `uncertain` threshold helps but does not eliminate this.
- A random image split can leak near-duplicate frames from one camera sequence into train and test, inflating accuracy. Prefer location-aware splits.
- Accuracy drops on night/IR images and partly visible animals unless the training data covers them.
- Predictions should be reviewed by a person before informing conservation decisions.

---

## Cite us

If you use detection results from this project, please cite the underlying work:

- Beery, Morris, Yang 2019, *Efficient Pipeline for Camera Trap Image Review* ([arXiv:1907.06772](https://arxiv.org/abs/1907.06772)), for any use of MegaDetector
- Hernandez et al. 2024, *Pytorch-Wildlife: A Collaborative Deep Learning Framework for Conservation* ([arXiv:2405.12930](https://arxiv.org/abs/2405.12930)), for Sparrow Engine and models accessed through it

## Contributing

Contributions are welcome. Fork the repo, create a branch, run `pytest -q`, and open a pull request. Bug reports and ideas can go in [Issues](https://github.com/Harshita301g/camera-trap-species-detection/issues).

## Future work

- Location-aware train/test splits
- Fine-tuning with [MegaDetector-Classifier](https://github.com/microsoft/MegaDetector-Classifier)
- Grad-CAM explainability and ONNX export for edge devices

## About

Capstone project on AI for wildlife conservation, by [Harshita301g](https://github.com/Harshita301g). Detection models are by the Microsoft AI for Good Lab; this project is not affiliated with or endorsed by Microsoft.

Licensed under the [MIT License](LICENSE).