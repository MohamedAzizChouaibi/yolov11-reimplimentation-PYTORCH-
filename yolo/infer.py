"""Inference script for YOLOv11.

Run this module with `python -m yolo.infer` to perform object detection
on images or a directory of images using a trained YOLOv11 model.  It
saves predictions as images and/or text files following the YOLO
format.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import List

import cv2
import numpy as np
import torch
import yaml

from .dataloaders import letterbox
from .models.yolo import YOLO
from .utils import non_max_suppression, colors, xyxy2xywh


def parse_opt() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="YOLOv11 Inference")
    parser.add_argument('--weights', type=str, required=True, help='path to weights.pt')
    parser.add_argument('--source', type=str, required=True, help='file or directory of images')
    parser.add_argument('--img', type=int, default=640, help='inference image size')
    parser.add_argument('--conf', type=float, default=0.25, help='confidence threshold')
    parser.add_argument('--iou', type=float, default=0.45, help='NMS IoU threshold')
    parser.add_argument('--device', type=str, default='cpu', help='device id or cpu')
    parser.add_argument('--save', action='store_true', help='save output images')
    parser.add_argument('--save-txt', action='store_true', help='save detections as TXT')
    parser.add_argument('--save-conf', action='store_true', help='save confidences in TXT')
    parser.add_argument('--project', type=str, default='runs/predict', help='output directory')
    parser.add_argument('--name', type=str, default='exp', help='experiment name')
    return parser.parse_args()


@torch.no_grad()
def run_inference(opt: argparse.Namespace):
    device = torch.device(opt.device if torch.cuda.is_available() and opt.device != 'cpu' else 'cpu')
    # load model and config
    ckpt = torch.load(opt.weights, map_location=device)
    # extract model config if present in checkpoint
    nc = ckpt.get('nc') if 'nc' in ckpt else None
    anchors = ckpt.get('anchors') if 'anchors' in ckpt else None
    strides = ckpt.get('strides') if 'strides' in ckpt else [8,16,32]
    # fallback config
    config = {
        'depth_multiple': 0.33,
        'width_multiple': 0.50,
        'strides': strides,
        'anchors': anchors if anchors else 'auto',
        'img_size': opt.img
    }
    # load dataset yaml to get nc and names if available
    nc = nc or 80
    # build model
    model = YOLO(nc, config).to(device)
    state = ckpt['model'] if 'model' in ckpt else ckpt
    model.load_state_dict(state, strict=False)
    model.eval()
    # collect image paths
    src_path = Path(opt.source)
    if src_path.is_dir():
        img_paths = [p for p in src_path.iterdir() if p.suffix.lower() in ['.jpg', '.jpeg', '.png', '.bmp']]
    else:
        img_paths = [src_path]
    # output directory
    save_dir = Path(opt.project) / opt.name
    if opt.save or opt.save_txt:
        save_dir.mkdir(parents=True, exist_ok=True)
    for img_path in img_paths:
        img0 = cv2.imread(str(img_path))
        if img0 is None:
            continue
        img, ratio, pad = letterbox(img0, (opt.img, opt.img))
        img_tensor = torch.from_numpy(img).permute(2,0,1).float().div(255.0).unsqueeze(0).to(device)
        raw_preds, decoded = model(img_tensor)
        # decode
        preds = decoded[0][0]  # (num, 5+nc)
        # apply NMS
        det = non_max_suppression(preds[None, :, :], conf_thres=opt.conf, iou_thres=opt.iou)[0]
        # scale boxes back to original image
        if det.shape[0]:
            boxes = det[:, :4].cpu().numpy()
            confs = det[:, 4].cpu().numpy()
            clss = det[:, 5].int().cpu().numpy()
            # invert letterbox transform
            # boxes are xyxy on letterbox img
            # Undo padding and scaling
            gain = ratio
            pad_x, pad_y = pad[0], pad[1]
            boxes[:, [0,2]] -= pad_x
            boxes[:, [1,3]] -= pad_y
            boxes[:, :4] /= gain
            boxes[:, 0::2] = boxes[:, 0::2].clip(0, img0.shape[1])
            boxes[:, 1::2] = boxes[:, 1::2].clip(0, img0.shape[0])
            # draw boxes
            for (x1,y1,x2,y2), conf, cls_id in zip(boxes, confs, clss):
                if opt.save:
                    c = colors(cls_id, bgr=True)
                    cv2.rectangle(img0, (int(x1), int(y1)), (int(x2), int(y2)), c, 2)
                    label = f"{cls_id} {conf:.2f}" if opt.save_conf else f"{cls_id}"
                    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
                    cv2.rectangle(img0, (int(x1), int(y1) - th - 4), (int(x1) + tw, int(y1)), c, -1)
                    cv2.putText(img0, label, (int(x1), int(y1) - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)
            # save txt
            if opt.save_txt:
                txt_path = save_dir / (img_path.stem + '.txt')
                with open(txt_path, 'w') as f:
                    for (x1,y1,x2,y2), conf, cls_id in zip(boxes, confs, clss):
                        # convert to normalized xywh
                        xywh = xyxy2xywh(torch.tensor([x1,y1,x2,y2]))
                        x_c, y_c, w, h = xywh.tolist()
                        x_c /= img0.shape[1]
                        y_c /= img0.shape[0]
                        w /= img0.shape[1]
                        h /= img0.shape[0]
                        line = f"{cls_id} {conf if opt.save_conf else ''} {x_c:.6f} {y_c:.6f} {w:.6f} {h:.6f}\n"
                        f.write(line.strip() + '\n')
        # save image
        if opt.save:
            out_path = save_dir / img_path.name
            cv2.imwrite(str(out_path), img0)


def main(opt: argparse.Namespace):
    run_inference(opt)


if __name__ == '__main__':
    opt = parse_opt()
    main(opt)