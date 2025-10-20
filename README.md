# YOLOv11 – Minimal Object Detector in PyTorch

This repository implements a lightweight object detector inspired by the
Ultralytics YOLO series.  It is **not** a drop‑in replacement for YOLOv11
from Ultralytics, but rather a clean room re‑implementation for
educational purposes.  The goal is to provide a complete training and
inference pipeline that resembles Ultralytics in terms of data
formatting, command‑line interface and output structures.

The code is organised into a Python package (`yolo`) which exposes
modules for the backbone, neck, detection head, anchor generation,
losses, data loading, augmentation, training, inference and metrics.

## Quick start

### Installation

1. Ensure you have Python ≥3.10 and PyTorch ≥2.2 installed.  To
   install the required dependencies run:

   ```bash
   pip install -r requirements.txt
   ```

2. Clone this repository or copy the `yolo11` directory into your
   project.  All scripts are runnable as modules:

   - `python -m yolo.train` for training
   - `python -m yolo.infer` for inference
   - `python -m scripts.export_onnx` for ONNX export

### Dataset

This project expects YOLO‑format text labels.  Each image should have a
corresponding `.txt` file with the same basename.  Each line of the
label file contains:

```
<class> <cx> <cy> <w> <h>
```

where `cx`, `cy`, `w` and `h` are floating point values between 0 and 1
representing the bounding box centre coordinates and width/height
relative to the image dimensions.  For a dataset definition create a
YAML file similar to:

```yaml
path: ./data
train: images/train
val: images/val
nc: 2
names: ["object0", "object1"]
```

See `data/toy.yaml` and the images under `data/images/` for a minimal
example dataset.

### Training

Training is launched with the `yolo.train` module.  For example:

```bash
python -m yolo.train \
  --data data/toy.yaml \
  --img 640 \
  --batch 4 \
  --epochs 5 \
  --device 0 \
  --weights '' \
  --hyp configs/default.yaml \
  --project runs/train \
  --name toy
```

During training the script will automatically generate anchors if
necessary, apply basic augmentations (hsv, flip, mosaic, mixup), log
losses via `tqdm` and save checkpoints under `runs/train/<name>`.

### Validation

You can evaluate a trained checkpoint on a validation set using
``--val-only``:

```bash
python -m yolo.train --data data/toy.yaml --weights runs/train/toy/weights/best.pt --val-only
```

### Inference

Run inference on images or a directory of images:

```bash
python -m yolo.infer \
  --weights runs/train/toy/weights/best.pt \
  --source data/images/val \
  --img 640 \
  --conf 0.25 \
  --iou 0.45 \
  --device 0 \
  --save --save-txt
```

Detections are saved as images with bounding boxes under
`runs/predict/<exp>` and corresponding text files in YOLO format.

### Export to ONNX

Use the provided script to export a trained model to ONNX:

```bash
python -m scripts.export_onnx \
  --weights runs/train/toy/weights/best.pt \
  --img 640 \
  --dynamic
```

The exported model will be written to `runs/onnx/` with dynamic input
sizes if `--dynamic` is passed.  The ONNX graph optionally includes the
post‑processing (NMS) layers when `--include-nms` is specified.

## Project structure

```
yolo11/
├── configs/default.yaml      # default hyperparameters and model config
├── data/                     # toy dataset and yaml file
├── yolo/                     # python package
│   ├── __init__.py
│   ├── anchors.py            # auto‑anchor generation
│   ├── augment.py            # data augmentation helpers
│   ├── dataloaders.py        # dataset and dataloader logic
│   ├── loss.py               # loss computation
│   ├── metrics.py            # mAP calculation
│   ├── models/               # backbone, neck, head and YOLO wrapper
│   │   ├── backbone.py
│   │   ├── neck.py
│   │   ├── head.py
│   │   └── yolo.py
│   ├── train.py              # training CLI
│   ├── infer.py              # inference CLI
│   └── utils.py              # common utilities
├── scripts/export_onnx.py    # ONNX export script
└── tests/test_shapes.py      # simple shape tests for model
```

## Notes

This implementation prioritises clarity and modularity over raw speed.
The architecture loosely resembles YOLOv5/YOLOv8 with CSP/ELAN style
blocks and a PAN‑FPN neck.  Auto‑anchors are computed on demand via
k‑means clustering on the target boxes.  Augmentations include HSV
jitter, horizontal flip, mosaic and mixup, although they are kept
simple compared to the full Ultralytics stack.

Please file issues or suggestions if you find problems.