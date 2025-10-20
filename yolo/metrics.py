"""Metrics computation for YOLOv11.

Includes simple mAP@0.5 calculation using a per‑class average
precision.  This is a lightweight implementation and is not intended
for benchmarking on full COCO datasets, but suffices for toy examples.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from .utils import xywh2xyxy, compute_iou


def average_precision(detections: List[Dict], targets: List[Dict], nc: int) -> Dict[str, float]:
    """Compute mean average precision at IoU 0.5 across classes.

    Args:
        detections: list of dicts with keys 'boxes', 'scores', 'labels'
        targets: list of dicts with keys 'boxes', 'labels'
        nc: number of classes

    Returns:
        dict with mAP50 and per class AP.
    """
    ap_per_class = np.zeros(nc)
    for cls in range(nc):
        cls_dets = []
        cls_gts = []
        n_gt = 0
        for det, gt in zip(detections, targets):
            det_mask = det['labels'] == cls
            gt_mask = gt['labels'] == cls
            det_boxes = det['boxes'][det_mask]
            det_scores = det['scores'][det_mask]
            gt_boxes = gt['boxes'][gt_mask]
            n_gt += len(gt_boxes)
            if len(det_boxes):
                cls_dets.append((det_scores, det_boxes, gt_boxes))
            else:
                cls_dets.append((torch.tensor([]), torch.empty((0,4)), gt_boxes))
        if n_gt == 0:
            ap_per_class[cls] = 0.0
            continue
        # concatenate detections across images
        scores = torch.cat([d[0] for d in cls_dets])
        if scores.numel() == 0:
            ap_per_class[cls] = 0.0
            continue
        boxes = torch.cat([d[1] for d in cls_dets])
        image_ids = np.concatenate([np.full(len(d[0]), i) for i, d in enumerate(cls_dets)])
        gt_boxes_all = [d[2] for d in cls_dets]
        # sort by score descending
        order = scores.argsort(descending=True)
        boxes = boxes[order]
        image_ids = image_ids[order.cpu().numpy()]
        scores = scores[order]
        tp = np.zeros(len(boxes))
        fp = np.zeros(len(boxes))
        assigned = [set() for _ in cls_dets]
        for i, (box, img_id) in enumerate(zip(boxes, image_ids)):
            gts = gt_boxes_all[img_id]
            if len(gts) == 0:
                fp[i] = 1
                continue
            ious = compute_iou(box.unsqueeze(0), xywh2xyxy(gts)).squeeze(0).cpu().numpy()
            max_iou = ious.max() if len(ious) else 0.0
            max_idx = ious.argmax() if len(ious) else -1
            if max_iou > 0.5 and max_idx not in assigned[img_id]:
                tp[i] = 1
                assigned[img_id].add(max_idx)
            else:
                fp[i] = 1
        # precision recall
        tp_cum = np.cumsum(tp)
        fp_cum = np.cumsum(fp)
        recall = tp_cum / (n_gt + 1e-6)
        precision = tp_cum / (tp_cum + fp_cum + 1e-6)
        # compute AP as area under PR curve
        # add sentinel values at (0,0) and (1,0)
        recall = np.concatenate(([0.0], recall, [1.0]))
        precision = np.concatenate(([1.0], precision, [0.0]))
        for i in range(len(precision) - 1, 0, -1):
            precision[i - 1] = np.maximum(precision[i - 1], precision[i])
        # compute integral
        idx = np.where(recall[1:] != recall[:-1])[0]
        ap = np.sum((recall[idx + 1] - recall[idx]) * precision[idx + 1])
        ap_per_class[cls] = ap
    mAP50 = ap_per_class.mean()
    return {'mAP50': float(mAP50), **{f'AP{cls}': float(ap) for cls, ap in enumerate(ap_per_class)}}