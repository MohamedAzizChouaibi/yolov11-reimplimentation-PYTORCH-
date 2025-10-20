"""Export YOLOv11 model to ONNX format.

This script loads a PyTorch checkpoint and exports the model to an ONNX
graph with optional dynamic axes and non‑maximum suppression layers.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from yolo.models.yolo import YOLO
from yolo.utils import non_max_suppression


class WrapperModel(torch.nn.Module):
    """Wrap model and optionally include NMS in export."""
    def __init__(self, model: YOLO, conf: float, iou: float, include_nms: bool):
        super().__init__()
        self.model = model
        self.conf = conf
        self.iou = iou
        self.include_nms = include_nms

    def forward(self, x):
        raw, decoded = self.model(x)
        # decoded: list per level, we stack them
        det = decoded[-1] if decoded else None  # last level
        if self.include_nms and det is not None:
            # det shape: (bs, n, 5+nc)
            out = non_max_suppression(det, self.conf, self.iou)
            # pad variable number of detections to max
            max_det = max(len(d) for d in out)
            bs = det.shape[0]
            nc = det.shape[2] - 5
            out_padded = []
            for d in out:
                if len(d) < max_det:
                    pad = torch.zeros((max_det - len(d), 6 + nc), device=d.device)
                    d = torch.cat([d, pad], dim=0)
                out_padded.append(d)
            return torch.stack(out_padded)
        return det


def parse_opt() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLOv11 to ONNX")
    parser.add_argument('--weights', type=str, required=True, help='path to weights.pt')
    parser.add_argument('--img', type=int, default=640, help='image size')
    parser.add_argument('--dynamic', action='store_true', help='enable dynamic axes')
    parser.add_argument('--include-nms', action='store_true', help='include NMS in the graph')
    parser.add_argument('--output', type=str, default='', help='output ONNX path')
    return parser.parse_args()


def main(opt: argparse.Namespace):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ckpt = torch.load(opt.weights, map_location=device)
    # build model
    nc = ckpt.get('nc', 80)
    config = {
        'depth_multiple': ckpt.get('depth_multiple', 0.33),
        'width_multiple': ckpt.get('width_multiple', 0.50),
        'strides': ckpt.get('strides', [8,16,32]),
        'anchors': ckpt.get('anchors', 'auto'),
        'img_size': opt.img
    }
    model = YOLO(nc, config).to(device)
    state = ckpt['model'] if 'model' in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model.eval()
    wrapper = WrapperModel(model, conf=0.25, iou=0.45, include_nms=opt.include_nms)
    dummy = torch.zeros(1, 3, opt.img, opt.img, device=device)
    # output path
    output = opt.output or (Path(opt.weights).with_suffix('.onnx').name)
    dynamic_axes = {'input': {0: 'batch', 2: 'height', 3: 'width'}, 'output': {0: 'batch'}} if opt.dynamic else None
    torch.onnx.export(
        wrapper,
        dummy,
        output,
        opset_version=12,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=dynamic_axes,
    )
    print(f"Model exported to {output}")


if __name__ == '__main__':
    opt = parse_opt()
    main(opt)