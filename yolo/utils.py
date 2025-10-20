"""Utility functions for YOLOv11.

This file collects helpers for bounding box conversion, non‑maximum
suppression, colour generation and logging.  Utilities are kept free of
side effects and can be imported by other modules.
"""

from __future__ import annotations

import math
from typing import List, Tuple, Optional

import torch
import torchvision


def xywh2xyxy(x: torch.Tensor) -> torch.Tensor:
    """Convert boxes from centre x, centre y, width, height
    (normalised) to x1, y1, x2, y2 (absolute) format.

    Args:
        x: Tensor of shape (..., 4) with [cx, cy, w, h].

    Returns:
        Tensor of shape (..., 4) with [x1, y1, x2, y2].
    """
    y = x.clone() if isinstance(x, torch.Tensor) else torch.tensor(x)
    # centre to top‑left and bottom‑right
    y[..., 0] = x[..., 0] - x[..., 2] / 2.0
    y[..., 1] = x[..., 1] - x[..., 3] / 2.0
    y[..., 2] = x[..., 0] + x[..., 2] / 2.0
    y[..., 3] = x[..., 1] + x[..., 3] / 2.0
    return y


def xyxy2xywh(x: torch.Tensor) -> torch.Tensor:
    """Convert boxes from x1, y1, x2, y2 to centre x, centre y,
    width, height.
    """
    y = x.clone() if isinstance(x, torch.Tensor) else torch.tensor(x)
    y[..., 0] = (x[..., 0] + x[..., 2]) / 2.0
    y[..., 1] = (x[..., 1] + x[..., 3]) / 2.0
    y[..., 2] = x[..., 2] - x[..., 0]
    y[..., 3] = x[..., 3] - x[..., 1]
    return y


def clip_boxes(boxes: torch.Tensor, img_shape: Tuple[int, int]) -> torch.Tensor:
    """Clip bounding boxes to image boundaries.

    Args:
        boxes: Tensor of shape (..., 4) with [x1, y1, x2, y2].
        img_shape: (height, width).
    """
    boxes[..., 0] = boxes[..., 0].clamp(0, img_shape[1])
    boxes[..., 1] = boxes[..., 1].clamp(0, img_shape[0])
    boxes[..., 2] = boxes[..., 2].clamp(0, img_shape[1])
    boxes[..., 3] = boxes[..., 3].clamp(0, img_shape[0])
    return boxes


def non_max_suppression(
    prediction: torch.Tensor,
    conf_thres: float = 0.25,
    iou_thres: float = 0.45,
    classes: Optional[List[int]] = None,
    agnostic: bool = False,
    max_det: int = 300,
) -> List[torch.Tensor]:
    """Perform non‑maximum suppression on inference results.

    Args:
        prediction: Tensor of shape [batch, n, 5 + nc] with
            [x1, y1, x2, y2, obj_conf, cls_conf ...].  Coordinates
            should already be in pixel space.
        conf_thres: confidence threshold.
        iou_thres: IoU threshold for NMS.
        classes: optional list of class indices to filter.
        agnostic: class‑agnostic NMS if True.
        max_det: maximum number of detections per image.

    Returns:
        List of Tensors with shape [num_dets, 6] containing
            [x1, y1, x2, y2, conf, cls] per detection.
    """
    assert prediction.ndim == 3, "Expect [batch, num_boxes, 5+num_classes] prediction"
    device = prediction.device
    bs = prediction.shape[0]  # batch size
    nc = prediction.shape[2] - 5  # number of classes
    output = [torch.zeros((0, 6), device=device)] * bs
    for xi, pred in enumerate(prediction):
        # compute conf = obj_conf * max_cls_conf and mask
        scores, labels = pred[:, 5:].max(dim=1)
        conf = pred[:, 4] * scores
        mask = conf > conf_thres
        pred = pred[mask]
        scores = scores[mask]
        labels = labels[mask]
        conf = conf[mask]
        if pred.shape[0] == 0:
            continue
        # filter by class
        if classes is not None:
            class_mask = torch.zeros_like(labels, dtype=torch.bool)
            for c in classes:
                class_mask |= labels == c
            pred = pred[class_mask]
            labels = labels[class_mask]
            scores = scores[class_mask]
            conf = conf[class_mask]
            if pred.shape[0] == 0:
                continue
        # boxes in x1,y1,x2,y2
        boxes = pred[:, :4]
        # apply nms for each class or across all classes
        # Use torchvision.ops.nms for NMS
        keep = torchvision.ops.nms(boxes, conf if agnostic else conf * 1.0, iou_thres)
        keep = keep[:max_det]
        det = torch.cat((boxes[keep], conf[keep, None], labels[keep, None].float()), 1)
        output[xi] = det
    return output


def compute_iou(box1: torch.Tensor, box2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Compute the pairwise IoU between two sets of boxes.  Boxes should
    be in [x1, y1, x2, y2] format.  Returns a matrix of shape
    [len(box1), len(box2)].
    """
    area1 = (box1[:, 2] - box1[:, 0]).clamp(min=0) * (box1[:, 3] - box1[:, 1]).clamp(min=0)
    area2 = (box2[:, 2] - box2[:, 0]).clamp(min=0) * (box2[:, 3] - box2[:, 1]).clamp(min=0)
    lt = torch.max(box1[:, None, :2], box2[:, :2])  # [N,M,2]
    rb = torch.min(box1[:, None, 2:], box2[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area1[:, None] + area2 - inter + eps
    return inter / union


def colors(i: int, bgr: bool = False) -> Tuple[int, int, int]:
    """Deterministic colour palette for plotting.  Based off Ultralytics
    palette.  Returns (b, g, r) if bgr=True otherwise (r, g, b).
    """
    palette = [
        (255, 56, 56), (255, 157, 151), (255, 112, 31), (255, 178, 29),
        (207, 210, 49), (72, 249, 10), (146, 204, 23), (61, 219, 134),
        (26, 147, 52), (0, 212, 187), (44, 153, 168), (0, 194, 255),
        (52, 69, 147), (100, 115, 255), (0, 24, 236), (132, 56, 255),
        (82, 0, 133), (203, 56, 255), (255, 149, 200), (255, 55, 199),
    ]
    c = palette[i % len(palette)]
    return (c[2], c[1], c[0]) if bgr else c