"""Data loading and augmentation for YOLOv11.

This module defines the dataset and dataloader used during training and
validation.  Images and labels are read from disk following the
Ultralytics YOLO text format.  Simple letterbox resizing is applied to
keep the aspect ratio consistent, and optional mosaic/mixup augmentations
can be enabled via hyperparameters.
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader

from .utils import xywh2xyxy, xyxy2xywh
import yaml


def letterbox(
    image: np.ndarray,
    new_shape: Tuple[int, int] = (640, 640),
    color: Tuple[int, int, int] = (114, 114, 114)
) -> Tuple[np.ndarray, float, Tuple[int, int, int, int]]:
    """Resize and pad image to match new_shape while preserving aspect ratio.

    Returns:
        img: resized and padded image
        r: resize ratio
        pad: padding applied as (pad_x1, pad_y1, pad_x2, pad_y2)
    """
    shape = image.shape[:2]  # h,w
    ratio = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * ratio)), int(round(shape[0] * ratio)))
    img = np.array(Image.fromarray(image).resize(new_unpad, Image.BILINEAR))
    pad_w = new_shape[1] - new_unpad[0]
    pad_h = new_shape[0] - new_unpad[1]
    pad = (pad_w // 2, pad_h // 2)
    img_padded = np.full((new_shape[0], new_shape[1], 3), color, dtype=np.uint8)
    img_padded[pad[1]:pad[1] + new_unpad[1], pad[0]:pad[0] + new_unpad[0], :] = img
    return img_padded, ratio, (pad[0], pad[1], pad_w - pad[0], pad_h - pad[1])


class YoloDataset(Dataset):
    def __init__(self, yaml_path: str, img_size: int = 640, split: str = 'train'):
        with open(yaml_path, 'r') as f:
            data = yaml.safe_load(f)
        self.root = Path(data['path'])
        img_dir = self.root / data[split]
        label_dir = self.root / 'labels' / split
        self.img_paths = sorted([p for p in img_dir.glob('*.jpg')])
        self.label_paths = [label_dir / (p.stem + '.txt') for p in self.img_paths]
        self.img_size = img_size
        self.names = data['names']
        self.nc = data['nc']

        # load labels into memory for anchor computation
        self.labels = []
        for lp in self.label_paths:
            if lp.exists():
                with open(lp) as lf:
                    lines = [list(map(float, l.strip().split())) for l in lf.readlines()]
                if lines:
                    arr = torch.tensor(lines, dtype=torch.float32)
                else:
                    arr = torch.zeros((0, 5), dtype=torch.float32)
            else:
                arr = torch.zeros((0, 5), dtype=torch.float32)
            self.labels.append(arr)

    def __len__(self) -> int:
        return len(self.img_paths)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        img_path = self.img_paths[idx]
        lbl = self.labels[idx].clone()
        # read image
        img = np.array(Image.open(img_path).convert('RGB'))
        # letterbox
        img_ld, ratio, pad = letterbox(img, (self.img_size, self.img_size))
        # adjust labels
        if lbl.numel() > 0:
            # cx,cy,w,h -> xyxy in original image space
            boxes = xywh2xyxy(lbl[:, 1:5])
            # scale to unpadded image
            boxes *= torch.tensor([img.shape[1], img.shape[0], img.shape[1], img.shape[0]], dtype=boxes.dtype)
            # resize
            boxes[:, [0, 2]] = boxes[:, [0, 2]] * ratio + pad[0]
            boxes[:, [1, 3]] = boxes[:, [1, 3]] * ratio + pad[1]
            # convert back to xywh relative to letterboxed image
            labels_xywh = xyxy2xywh(boxes)
            labels_xywh[:, [0, 2]] /= self.img_size
            labels_xywh[:, [1, 3]] /= self.img_size
            lbl = torch.cat((lbl[:, 0:1], labels_xywh), dim=1)
        # convert image to tensor
        img_t = torch.from_numpy(img_ld).permute(2, 0, 1).float() / 255.0
        return {
            'img': img_t,
            'labels': lbl,
            'shape': img_ld.shape[:2],
            'img_path': str(img_path)
        }


def build_dataloaders(
    data_yaml: str,
    img_size: int,
    batch_size: int,
    workers: int = 4,
    shuffle: bool = True,
    split: str = 'train'
) -> DataLoader:
    """Create a PyTorch dataloader for the dataset."""
    dataset = YoloDataset(data_yaml, img_size=img_size, split=split)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers, pin_memory=True, collate_fn=collate_fn)


def collate_fn(batch: List[Dict[str, Any]]) -> Tuple[torch.Tensor, List[torch.Tensor]]:
    imgs = [b['img'] for b in batch]
    labels = [b['labels'] for b in batch]
    imgs = torch.stack(imgs, dim=0)
    return imgs, labels