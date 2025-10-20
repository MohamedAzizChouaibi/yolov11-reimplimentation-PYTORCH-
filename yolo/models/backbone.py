"""Backbone network for YOLOv11.

This backbone uses CSP/ELAN‑style modules similar to those found in
YOLOv5.  It produces three feature maps with strides 8, 16 and 32
relative to the input resolution.  Depth and width multipliers control
the depth (number of bottleneck repeats) and channel sizes.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import math

import torch
import torch.nn as nn


def make_divisible(x: int, divisor: int) -> int:
    """Ensure that channel numbers are divisible by the divisor."""
    return int(math.ceil(x / divisor) * divisor)


class Conv(nn.Module):
    """Standard convolution + BatchNorm + SiLU."""
    def __init__(self, c1: int, c2: int, k: int = 1, s: int = 1, p: int | None = None, groups: int = 1):
        super().__init__()
        self.conv = nn.Conv2d(c1, c2, k, s, p if p is not None else k // 2, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(c2)
        self.act = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.bn(self.conv(x)))


class Bottleneck(nn.Module):
    """Standard bottleneck with two convs and optional residual."""
    def __init__(self, c1: int, c2: int, shortcut: bool = True):
        super().__init__()
        self.cv1 = Conv(c1, c2, 1, 1)
        self.cv2 = Conv(c2, c2, 3, 1)
        self.add = shortcut and c1 == c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.cv2(self.cv1(x))
        return x + y if self.add else y


class C3(nn.Module):
    """CSP bottleneck with 3 convolutions."""
    def __init__(self, c1: int, c2: int, n: int = 1):
        super().__init__()
        c_ = c2 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c1, c_, 1, 1)
        self.cv3 = Conv(2 * c_, c2, 1, 1)
        self.m = nn.Sequential(*[Bottleneck(c_, c_) for _ in range(n)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), dim=1))


class SPPF(nn.Module):
    """Spatial pyramid pooling fusion layer used in YOLOv5.  Provides a
    larger receptive field via max pooling."""
    def __init__(self, c1: int, c2: int, k: int = 5):
        super().__init__()
        c_ = c1 // 2
        self.cv1 = Conv(c1, c_, 1, 1)
        self.cv2 = Conv(c_ * 4, c2, 1, 1)
        self.maxpool = nn.MaxPool2d(kernel_size=k, stride=1, padding=k//2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.cv1(x)
        y1 = self.maxpool(x)
        y2 = self.maxpool(y1)
        y3 = self.maxpool(y2)
        return self.cv2(torch.cat([x, y1, y2, y3], dim=1))


class Backbone(nn.Module):
    """Backbone network producing features at strides 8, 16 and 32."""
    def __init__(self, depth_multiple: float = 0.33, width_multiple: float = 0.50):
        super().__init__()
        # base channel sizes (c0 -> c4)
        base_channels = [64, 128, 256, 512, 1024]
        self.channels = [make_divisible(c * width_multiple, 8) for c in base_channels]
        # base depth (number of repeats) for each C3 block
        base_depth = [3, 6, 9, 3]
        self.depth = [max(1, round(d * depth_multiple)) for d in base_depth]
        c0, c1, c2, c3, c4 = self.channels
        # stem
        self.stem = Conv(3, c0, 6, 2, 2)  # stride 2
        # stage 1
        self.stage1 = nn.Sequential(
            Conv(c0, c1, 3, 2),  # downsample to 1/4
            C3(c1, c1, n=self.depth[0])
        )
        # stage 2
        self.stage2 = nn.Sequential(
            Conv(c1, c2, 3, 2),  # downsample to 1/8
            C3(c2, c2, n=self.depth[1])
        )
        # stage 3
        self.stage3 = nn.Sequential(
            Conv(c2, c3, 3, 2),  # downsample to 1/16
            C3(c3, c3, n=self.depth[2])
        )
        # stage 4
        self.stage4 = nn.Sequential(
            Conv(c3, c4, 3, 2),  # downsample to 1/32
            C3(c4, c4, n=self.depth[3]),
            SPPF(c4, c4)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        x = self.stem(x)
        x = self.stage1(x)
        p3 = self.stage2(x)  # stride 8
        p4 = self.stage3(p3)  # stride 16
        p5 = self.stage4(p4)  # stride 32
        return p3, p4, p5