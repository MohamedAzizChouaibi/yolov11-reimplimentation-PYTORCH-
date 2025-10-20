"""Neck (feature aggregation) for YOLOv11.

This module implements a simple PAN‑FPN neck that fuses feature
pyramids from the backbone.  It outputs three feature maps with
channels equal to the corresponding backbone channels.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .backbone import C3, Conv


class PANNeck(nn.Module):
    def __init__(self, channels: list[int]):
        """
        Args:
            channels: list of channels from the backbone [c2, c3, c4]
                corresponding to strides 8, 16, 32.
        """
        super().__init__()
        c2, c3, c4 = channels  # p3, p4, p5 channels
        # upsample and reduce channels
        self.cv5 = Conv(c4, c3, 1, 1)
        self.cv4 = Conv(c3, c2, 1, 1)
        # lateral convs
        self.up = nn.Upsample(scale_factor=2, mode='nearest')
        # feature fusion C3 modules
        self.c3_1 = C3(c3*2, c3, n=1)
        self.c3_2 = C3(c2*2, c2, n=1)
        # bottom downsample convs
        self.down1 = Conv(c2, c2, 3, 2)
        self.c3_3 = C3(c2*2, c3, n=1)
        self.down2 = Conv(c3, c3, 3, 2)
        self.c3_4 = C3(c3*2, c4, n=1)

    def forward(self, p3: torch.Tensor, p4: torch.Tensor, p5: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # top‑down path
        u5 = self.up(self.cv5(p5))
        p4 = torch.cat([u5, p4], dim=1)
        p4 = self.c3_1(p4)
        u4 = self.up(self.cv4(p4))
        p3 = torch.cat([u4, p3], dim=1)
        p3 = self.c3_2(p3)
        # bottom‑up path
        p4_b = self.c3_3(torch.cat([self.down1(p3), p4], dim=1))
        p5_b = self.c3_4(torch.cat([self.down2(p4_b), p5], dim=1))
        return p3, p4_b, p5_b