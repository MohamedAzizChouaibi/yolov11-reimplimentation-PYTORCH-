"""Detection head for YOLOv11.

The YOLO head predicts bounding box offsets, objectness scores and class
probabilities on the three feature maps from the neck.  Anchors
and strides are provided on construction.  The forward method returns
raw predictions in training mode and decoded bounding boxes in
inference mode.
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..utils import xywh2xyxy


class YOLOHead(nn.Module):
    def __init__(
        self,
        num_classes: int,
        anchors: List[List[Tuple[float, float]]],
        strides: List[int],
    ):
        super().__init__()
        self.nc = num_classes
        self.num_outputs = num_classes + 5  # 5 = [x,y,w,h,obj]
        self.strides = strides
        # anchors per level: list of lists of (w,h) in pixels
        self.num_anchors = len(anchors[0])
        self.register_buffer('anchors', torch.tensor(anchors).float())
        # small conv heads for each level
        self.convs = nn.ModuleList()
        # anchor boxes each produce 5+nc outputs
        for i in range(len(strides)):
            c = int(anchors[i][0][0] * 0 + 0)  # placeholder; conv in channels determined by neck
            self.convs.append(None)  # will be replaced in yolo.py based on input channels

    def init_convs(self, channels: List[int]):
        """Initialize convolutional heads based on input channels from neck."""
        self.convs = nn.ModuleList([
            nn.Conv2d(c, self.num_outputs * self.num_anchors, kernel_size=1)
            for c in channels
        ])

    def forward(self, x: List[torch.Tensor]) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        """Forward pass through the detection head.

        Args:
            x: list of feature maps from the neck (p3, p4, p5).

        Returns:
            Tuple (raw_pred, decoded_pred):
                raw_pred: list of raw predictions per level (B, anchors*(5+nc), H, W)
                decoded_pred: list of decoded predictions per level with shape
                    (B, H*W*num_anchors, 5+nc) ready for loss or inference.
        """
        raw_outputs = []
        decoded = []
        for i, feature in enumerate(x):
            # conv
            pred = self.convs[i](feature)
            bs, _, h, w = pred.shape
            pred = pred.view(bs, self.num_anchors, self.num_outputs, h, w)
            pred = pred.permute(0, 1, 3, 4, 2).contiguous()  # (bs, anchors, h, w, outputs)
            raw_outputs.append(pred)
            # decode
            if self.training:
                decoded.append(pred.view(bs, -1, self.num_outputs))
            else:
                # create grid
                device = pred.device
                grid_y, grid_x = torch.meshgrid(
                    torch.arange(h, device=device), torch.arange(w, device=device), indexing='ij'
                )
                grid = torch.stack((grid_x, grid_y), dim=-1).view(1, 1, h, w, 2)
                anchors = self.anchors[i].view(1, self.num_anchors, 1, 1, 2)
                stride = self.strides[i]
                # sigmoid outputs
                xy = (pred[..., 0:2].sigmoid() * 2 - 0.5 + grid) * stride
                wh = (pred[..., 2:4].sigmoid() * 2) ** 2 * anchors
                obj = pred[..., 4:5].sigmoid()
                cls = pred[..., 5:].sigmoid()
                # convert to xyxy
                box = torch.cat((xy[..., :2], wh), dim=-1)
                box_xyxy = xywh2xyxy(box / stride) * stride
                out = torch.cat((box_xyxy.view(bs, -1, 4), obj.view(bs, -1, 1), cls.view(bs, -1, self.nc)), dim=-1)
                decoded.append(out)
        return raw_outputs, decoded