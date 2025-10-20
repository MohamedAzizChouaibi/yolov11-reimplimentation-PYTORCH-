"""Loss functions for YOLOv11.

This module implements target assignment and loss computation for anchor
based object detection.  The loss combines CIoU for boxes, binary
cross‑entropy for objectness and classes, and optionally includes
distribution focal loss (DFL) as a placeholder.
"""

from __future__ import annotations

import math
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .utils import xywh2xyxy, compute_iou


def bbox_ciou(box1: torch.Tensor, box2: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """Calculate the Complete IoU between two sets of boxes.  Boxes are
    [x1, y1, x2, y2].  Returns IoU values per element.
    """
    # overlap area
    area1 = (box1[:, 2] - box1[:, 0]).clamp(min=0) * (box1[:, 3] - box1[:, 1]).clamp(min=0)
    area2 = (box2[:, 2] - box2[:, 0]).clamp(min=0) * (box2[:, 3] - box2[:, 1]).clamp(min=0)
    inter = (torch.min(box1[:, 2:], box2[:, 2:]) - torch.max(box1[:, :2], box2[:, :2])).clamp(min=0)
    inter_area = inter[:, 0] * inter[:, 1]
    union = area1 + area2 - inter_area + eps
    iou = inter_area / union
    # center distance
    center1 = (box1[:, :2] + box1[:, 2:]) / 2
    center2 = (box2[:, :2] + box2[:, 2:]) / 2
    rho2 = ((center1 - center2) ** 2).sum(dim=1)
    # enclosing box diagonal length
    enclose_top_left = torch.min(box1[:, :2], box2[:, :2])
    enclose_bottom_right = torch.max(box1[:, 2:], box2[:, 2:])
    c2 = ((enclose_bottom_right - enclose_top_left) ** 2).sum(dim=1) + eps
    # aspect ratio consistency term
    w1 = box1[:, 2] - box1[:, 0]
    h1 = box1[:, 3] - box1[:, 1]
    w2 = box2[:, 2] - box2[:, 0]
    h2 = box2[:, 3] - box2[:, 1]
    v = (4 / (math.pi ** 2)) * torch.pow(torch.atan(w2 / (h2 + eps)) - torch.atan(w1 / (h1 + eps)), 2)
    with torch.no_grad():
        alpha = v / (1 - iou + v + eps)
    ciou = iou - (rho2 / c2 + v * alpha)
    return ciou


class YoloLoss(nn.Module):
    def __init__(self, anchors: List[List[Tuple[float, float]]], strides: List[int], num_classes: int, hyp: Dict[str, float]):
        super().__init__()
        self.anchors = [torch.tensor(a).float() for a in anchors]
        self.strides = strides
        self.nc = num_classes
        self.hyp = hyp
        self.bce_cls = nn.BCEWithLogitsLoss(reduction='none')
        self.bce_obj = nn.BCEWithLogitsLoss(reduction='none')

    def forward(self, preds: List[torch.Tensor], targets: List[torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute losses given raw predictions and targets.

        Args:
            preds: list of raw predictions per level (bs, anchors, h, w, 5+nc)
            targets: list of tensors per image with shape (n, 5): class, cx, cy, w, h

        Returns:
            total_loss and dictionary of individual loss terms
        """
        device = preds[0].device
        bs = preds[0].shape[0]
        lbox = torch.zeros(1, device=device)
        lobj = torch.zeros(1, device=device)
        lcls = torch.zeros(1, device=device)
        # shape: list of assignments per level
        for i, p in enumerate(preds):
            # p: (bs, anchors, h, w, 5+nc)
            bs, na, h, w, no = p.shape
            anchor = self.anchors[i].to(device)
            # create targets for this level
            obj = torch.zeros(bs, na, h, w, 1, device=device)
            tcls = torch.zeros(bs, na, h, w, self.nc, device=device)
            tbox = torch.zeros(bs, na, h, w, 4, device=device)
            # gain for normalised target -> grid
            gain = torch.tensor([1, w, h, w, h], device=device)
            for b in range(bs):
                t = targets[b]
                if t.numel() == 0:
                    continue
                # repeat targets for each anchor
                t_repeat = t[:, None, :].repeat(1, na, 1)
                anchor_wh = anchor[None, :, :] / torch.tensor([w, h], device=device)
                # compute ratio of target box to anchor
                ratios = t_repeat[:, :, 3:5] / anchor_wh  # (nt, na, 2)
                # anchor selection mask: keep anchors where max(r,1/r) < 4
                mask = torch.max(ratios, 1.0 / ratios).max(dim=2)[0] < 4.0
                for ti in range(t.shape[0]):
                    for ai in range(na):
                        if not mask[ti, ai]:
                            continue
                        # grid cell position
                        gx = t[ti, 1] * w
                        gy = t[ti, 2] * h
                        gi = int(gx)
                        gj = int(gy)
                        if gj >= h or gi >= w:
                            continue
                        obj[b, ai, gj, gi] = 1.0
                        # target box relative to anchor and grid cell
                        tx = gx - gi
                        ty = gy - gj
                        tw = torch.log(t[ti, 3] * w / anchor[ai, 0] + 1e-16)
                        th = torch.log(t[ti, 4] * h / anchor[ai, 1] + 1e-16)
                        tbox[b, ai, gj, gi] = torch.tensor([tx, ty, tw, th], device=device)
                        tcls[b, ai, gj, gi, int(t[ti, 0].item())] = 1.0
            # predicted components
            pxy = p[..., 0:2].sigmoid()
            pwh = p[..., 2:4]
            pobj = p[..., 4:5]
            pcls = p[..., 5:]
            # decode predicted boxes
            # grid
            grid_y, grid_x = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij')
            grid = torch.stack((grid_x, grid_y), dim=-1).view(1, 1, h, w, 2)
            pred_boxes = torch.zeros_like(p[..., :4])
            # xy
            pred_boxes[..., 0:2] = (pxy * 2 - 0.5 + grid) / torch.tensor([w, h], device=device)
            # wh
            pred_boxes[..., 2:4] = (pwh.exp() * anchor.view(1, na, 1, 1, 2)) / torch.tensor([w, h], device=device)
            # compute losses for positive positions
            # objectness loss
            obj_loss = self.bce_obj(pobj, obj)
            lobj += obj_loss.mean()
            # box and cls only when obj ==1
            pos = obj.squeeze(-1) > 0
            if pos.any():
                # CIoU loss between predicted boxes and target boxes (converted)
                p_boxes = pred_boxes[pos].view(-1, 4)
                t_boxes = tbox[pos].view(-1, 4)
                # convert to xyxy for CIoU
                p_xyxy = xywh2xyxy(p_boxes)
                t_xyxy = xywh2xyxy(t_boxes)
                ciou = bbox_ciou(p_xyxy, t_xyxy)
                lbox += (1.0 - ciou).mean()
                # classification loss
                lcls += self.bce_cls(pcls[pos], tcls[pos]).mean()
        # apply weights
        loss = (
            lbox * self.hyp.get('box', 0.05)
            + lobj * self.hyp.get('obj', 1.0)
            + lcls * self.hyp.get('cls', 0.5)
        )
        return loss, {'box': lbox.item(), 'obj': lobj.item(), 'cls': lcls.item()}