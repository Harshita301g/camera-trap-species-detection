# 🦌 Camera-Trap Species Detection for Wildlife Conservation

Deep-learning pipeline that identifies animal species in camera-trap photos using
transfer learning (PyTorch). Automating this step saves conservationists thousands of
hours of manual image labelling and enables faster population monitoring.

## Features
- **Detect -> Classify pipeline (MegaDetector-style):** finds animals, people and vehicles with bounding boxes, then names the species on each animal crop
- Detection backend: **MegaDetector v6 via [Sparrow Engine](https://github.com/microsoft/SPARROW-Engine)** (`pip install sparrow-engine`) or a generic YOLOv8 fallback
- Custom species classifier trained by transfer learning (ResNet18 / MobileNetV3 / EfficientNet-B0), class-weighted for imbalanced species
- Camera-trap-aware augmentation (night/IR grayscale, brightness, flips, crops)
- Evaluation: accuracy, per-species precision/recall/F1, confusion matrix
- Low-confidence predictions flagged "uncertain" for human review
- Outputs: annotated images, MegaDetector-format `detections.json`, `detections.csv`
- Streamlit demo, unit tests, GitHub Actions CI

## Example output
```
IMG_0001.jpg: deer(0.97)
IMG_0002.jpg: empty
IMG_0003.jpg: person(0.91), fox(0.88)
```
`outputs/detections/detections.json` (MegaDetector batch format):
```json
{"detection_categories": {"1": "animal", "2": "person", "3": "vehicle"},
 "images": [{"file": "IMG_0001.jpg", "max_detection_conf": 0.97,
   "detections": [{"category": "1", "conf": 0.97, "bbox": [0.31, 0.42, 0.25, 0.30],
                   "species": "deer", "species_conf": 0.94}]}]}
```
`bbox` is `[x_min, y_min, width, height]`, normalised to 0-1.

## Project structure
```
.
├── config.yaml              # all hyper-parameters
├── data/raw/<species>/*.jpg # your dataset (one folder per species)
├── src/
│   ├── dataset.py  model.py  train.py  evaluate.py  predict.py  detect.py  utils.py
├── scripts/make_demo_data.py
├── app/streamlit_app.py
├── tests/test_pipeline.py
├── .vscode/                 # launch + settings for VS Code
└── .github/workflows/ci.yml
```

## Setup (VS Code)
1. Install Python 3.9+ and VS Code (with the *Python* extension).
2. Clone or unzip the project, then **File -> Open Folder** and select the folder that
   directly contains `requirements.txt` (not its parent).
3. Open the terminal (Ctrl+`) and run:

**Windows**
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```
**macOS / Linux**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
4. `Ctrl+Shift+P` -> *Python: Select Interpreter* -> choose `.venv`.

## Quick start (synthetic demo data, no downloads)
```bash
python scripts/make_demo_data.py
python -m src.train --epochs 5 --no-pretrained
python -m src.evaluate
python -m src.predict --folder data/raw
streamlit run app/streamlit_app.py
```
Or use the **Run and Debug** panel (F5) - launch configs are included.
Outputs: `models/best.pt`, `outputs/training_curves.png`, `outputs/confusion_matrix.png`, `outputs/metrics.json`.

> The demo images are synthetic shapes, only for checking that the pipeline runs.
> Do not use demo numbers as results.

## Using real data
Put images in `data/raw/<species_name>/`, e.g. `data/raw/leopard/…`, `data/raw/empty/…`, then:
```bash
python -m src.train          # uses ImageNet-pretrained weights (internet needed once)
python -m src.evaluate
```
Free public datasets (download a subset and arrange into class folders):
- **Snapshot Serengeti** - https://lila.science/datasets/snapshot-serengeti
- **Caltech Camera Traps** - https://lila.science/datasets/caltech-camera-traps
- **Idaho Camera Traps / WCS Camera Traps** - https://lila.science
- **Kaggle: Animal Image Datasets** (search "camera trap")

Tip: keep an `empty` class - most real camera-trap images contain no animal.
For realistic evaluation, split by camera location/sequence rather than random images
to avoid leakage (see *Future work*).

## Configuration
Edit `config.yaml` or override from CLI: `--arch mobilenet_v3_small --epochs 15 --lr 0.0005`.

## Detect animals, people & vehicles + name the species
```bash
pip install -r requirements-optional.txt                # installs sparrow-engine
python -m src.detect --input path/to/images             # MegaDetector v6 + your classifier
python -m src.detect --input photo.jpg --backend yolo   # fallback without Sparrow Engine
```
Sparrow Engine reads models from `~/.sparrow-engine/models` - download the MegaDetector
model from the Sparrow Model Zoo (see the [project catalogue](https://microsoft.github.io/Biodiversity/ecosystem/)).
If you haven't trained a classifier yet, animals are labelled `animal` only.

## Run tests
```bash
pytest -q
```

## Results
Replace the `TBD` values after training on your real dataset (`outputs/metrics.json`).

| Model | Dataset | Test accuracy | Macro-F1 |
|-------|---------|---------------|----------|
| ResNet18 (pretrained) | _TBD_ | _TBD_ | _TBD_ |

<!-- After training on real data, run:
     git add -f outputs/confusion_matrix.png outputs/training_curves.png
   then uncomment these lines:
![Training curves](outputs/training_curves.png)
![Confusion matrix](outputs/confusion_matrix.png)
-->

## Limitations
- The classifier only recognises the species it was trained on; any other animal is forced into the closest known class (a zebra photo scored as "deer" with the demo model). The "uncertain" threshold helps but does not eliminate this.
- A random image split can leak near-duplicate frames from the same camera sequence into train and test, inflating accuracy.
- Accuracy drops on night/IR images and partially visible animals unless the training data covers them.
- Predictions should be reviewed by a human before informing conservation decisions.

## Future work
- Location-aware train/test splits to test generalisation to unseen cameras
- Fine-tune with [MegaDetector-Classifier](https://github.com/microsoft/MegaDetector-Classifier)
- Grad-CAM explainability, model export (ONNX) for edge devices

## Acknowledgements
Detection models by the Microsoft AI for Good Lab ([Biodiversity hub](https://github.com/microsoft/Biodiversity)).
If you use MegaDetector, cite Beery, Morris, Yang 2019, *Efficient Pipeline for Camera Trap Image Review* (arXiv:1907.06772).

## License
MIT