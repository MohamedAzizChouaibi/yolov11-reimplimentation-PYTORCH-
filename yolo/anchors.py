"""Anchor generation for YOLOv11.

This module implements k‑means++ based anchor box generation on the
training dataset.  Anchors are expressed as width/height ratios
normalised to the image dimensions.  The function `auto_anchors` can be
called at the beginning of training to compute anchors that achieve
high recall (≥0.98) on the ground truth boxes.  The computed anchors
are returned and can also be saved to a JSON file for inspection.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import torch

from .utils import compute_iou


def _kmeans_pp(points: np.ndarray, k: int, seed: int = 0) -> np.ndarray:
    """Perform k‑means++ initialisation on 2D points.

    Args:
        points: array of shape [n, 2] with widths and heights.
        k: number of clusters.
        seed: random seed.

    Returns:
        array of shape [k, 2] with initial centroids.
    """
    rng = np.random.default_rng(seed)
    n = len(points)
    centroids = np.empty((k, 2), dtype=points.dtype)
    # choose first centroid randomly
    centroids[0] = points[rng.integers(n)]
    distances = np.full(n, np.inf)
    for i in range(1, k):
        # update distances to nearest centroid
        d = np.linalg.norm(points - centroids[i-1], axis=1)
        distances = np.minimum(distances, d)
        # select new centroid weighted by squared distance
        probs = distances**2 / np.sum(distances**2)
        centroids[i] = points[rng.choice(n, p=probs)]
    return centroids


def kmeans_anchors(boxes: np.ndarray, k: int = 9, seed: int = 0, iterations: int = 100) -> np.ndarray:
    """Run k‑means clustering on bounding box widths and heights.

    Args:
        boxes: array of shape [n,2] containing [w,h] of ground truth boxes
            normalised to [0,1].
        k: number of clusters/anchors.
        seed: random seed for initialisation.
        iterations: maximum number of k‑means iterations.

    Returns:
        array of shape [k,2] with cluster centres sorted by area.
    """
    assert boxes.ndim == 2 and boxes.shape[1] == 2
    # initial centroids
    centroids = _kmeans_pp(boxes, k, seed)
    assignments = np.zeros(len(boxes), dtype=np.int64)
    for _ in range(iterations):
        # assign boxes to nearest centroid (distance metric 1 - IoU)
        iou = 1 - _box_iou_np(torch.tensor(boxes), torch.tensor(centroids))
        assignments_new = iou.argmin(axis=1).numpy()
        if np.array_equal(assignments, assignments_new):
            break
        assignments = assignments_new
        for i in range(k):
            cluster = boxes[assignments == i]
            if len(cluster):
                centroids[i] = cluster.mean(axis=0)
    # sort by area (w*h) ascending
    areas = centroids[:, 0] * centroids[:, 1]
    order = np.argsort(areas)
    return centroids[order]


def _box_iou_np(box1: torch.Tensor, box2: torch.Tensor) -> torch.Tensor:
    """Compute IoU between two sets of boxes given width/height only.
    Boxes are expressed as [w, h]; they are assumed to be anchored at
    the origin.  IoU of boxes is computed by intersecting width and height.
    """
    box1 = box1.to(torch.float32)
    box2 = box2.to(torch.float32)
    area1 = box1[:, 0] * box1[:, 1]
    area2 = box2[:, 0] * box2[:, 1]
    w_min = torch.min(box1[:, None, 0], box2[:, 0])
    h_min = torch.min(box1[:, None, 1], box2[:, 1])
    inter = w_min * h_min
    union = area1[:, None] + area2 - inter + 1e-9
    return inter / union


def anchor_recall(boxes: np.ndarray, anchors: np.ndarray) -> Tuple[float, float]:
    """Compute best possible recall and mean IoU between anchors and boxes.

    Returns:
        (recall, mean_iou).
    """
    ious = _box_iou_np(torch.tensor(boxes), torch.tensor(anchors)).numpy()
    max_iou = ious.max(axis=1)
    return (max_iou > 0.5).mean(), max_iou.mean()


def auto_anchors(
    dataset, img_size: int, n_anchors: int = 9, thresh: float = 0.98,
    save_dir: Path | None = None
) -> List[List[Tuple[float, float]]]:
    """Compute anchors automatically using k‑means on the dataset.

    Args:
        dataset: iterable of annotations, each item must have a
            `.labels` attribute containing a tensor of shape [n,5] with
            [class, cx, cy, w, h] normalised.
        img_size: target image size (square).
        n_anchors: total number of anchors (divisible by number of
            detection layers, typically 3).
        thresh: recall threshold; warnings emitted if below this value.
        save_dir: optional directory to save anchors as JSON.

    Returns:
        List of lists of anchors per detection layer, sorted by area
        descending (largest stride first).  Each anchor is a tuple
        (width, height) in pixels.
    """
    whs = []
    for idx in range(len(dataset)):
        labels = dataset.labels[idx]
        if labels.numel() == 0:
            continue
        # width/height in pixels (normalised -> multiply by img_size)
        wh = labels[:, 3:5] * img_size
        whs.append(wh)
    if not whs:
        raise ValueError("Dataset contains no labels for anchor computation")
    whs = torch.cat(whs, dim=0).cpu().numpy()
    anchors = kmeans_anchors(whs / img_size, k=n_anchors)
    # compute recall
    r, m = anchor_recall(whs / img_size, anchors)
    if r < thresh:
        print(f"WARNING: Anchor recall {r:.3f} below threshold {thresh:.2f}.\n"
              f"Consider increasing n_anchors or checking your dataset.")
    # map anchors to detection layers: e.g. 3 layers
    nl = 3
    per_layer = n_anchors // nl
    anchors_sorted = anchors[::-1] * img_size  # largest first
    layers = [anchors_sorted[i*per_layer:(i+1)*per_layer].tolist() for i in range(nl)]
    # save anchors
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
        anchor_dict = {str(i): layers[i] for i in range(len(layers))}
        with open(save_dir / 'anchors.json', 'w') as f:
            json.dump(anchor_dict, f, indent=2)
    return layers