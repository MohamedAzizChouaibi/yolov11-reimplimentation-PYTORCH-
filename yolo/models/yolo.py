"""Full YOLO model assembly for YOLOv11.

This class glues together the backbone, neck and detection head.  It
exposes a forward method that outputs both raw and decoded predictions.
"""

from __future__ import annotations

import yaml
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..anchors import auto_anchors
from ..utils import xywh2xyxy
from .backbone import Backbone
from .neck import PANNeck
from .head import YOLOHead


class YOLO(nn.Module):
    def __init__(self, nc: int, config: Dict[str, Any]):
        """Construct a YOLO model.

        Args:
            nc: number of classes.
            config: dict with keys depth_multiple, width_multiple,
                strides, anchors (either 'auto' or list).
        """
        super().__init__()
        depth = config.get('depth_multiple', 0.33)
        width = config.get('width_multiple', 0.50)
        strides = config.get('strides', [8, 16, 32])
        anchors_cfg = config.get('anchors', 'auto')
        img_size = config.get('img_size', 640)
        self.nc = nc
        # build backbone
        self.backbone = Backbone(depth, width)
        # channels from backbone: returns c2,c3,c4
        ch = self.backbone.channels[1:]  # [c1,c2,c3,c4], we take c2,c3,c4
        # build neck
        self.neck = PANNeck(ch)
        # anchors
        if anchors_cfg == 'auto':
            # anchors will be computed later in train script
            anchors = [[(10,13),(16,30),(33,23)], [(30,61),(62,45),(59,119)], [(116,90),(156,198),(373,326)]]
            # placeholder; actual anchors computed in trainer
        else:
            anchors = anchors_cfg
        # build head
        self.head = YOLOHead(nc, anchors, strides)
        # we must initialize conv heads later using channels produced by neck
        self.head.init_convs(ch)

    def forward(self, x: torch.Tensor) -> Tuple[List[torch.Tensor], List[torch.Tensor]]:
        p3, p4, p5 = self.backbone(x)
        p3, p4, p5 = self.neck(p3, p4, p5)
        return self.head([p3, p4, p5])

    def load_pretrained(self, path: str):
        """Load model weights from a checkpoint (state dict)."""
        state = torch.load(path, map_location='cpu')
        self.load_state_dict(state['model'] if 'model' in state else state, strict=False)