"""Top level package for YOLOv11 implementation.

This module exposes convenience functions and classes from the
subpackages.  Importing from `yolo` will load the model, anchors,
training and inference utilities.
"""

from .models.yolo import YOLO
from .anchors import auto_anchors
from .dataloaders import build_dataloaders
from .train import train
from .infer import predict

__all__ = [
    "YOLO",
    "auto_anchors",
    "build_dataloaders",
    "train",
    "predict",
]