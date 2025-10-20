"""Training script for YOLOv11.

This module can be executed with `python -m yolo.train` to train a
YOLOv11 model on a dataset described by a YAML file.  It supports
optional auto‑anchor computation, configurable hyperparameters and
simple cosine learning rate scheduling.  Checkpoints and logs are
stored under the `runs/train` directory.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, Tuple

import torch
import yaml
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .anchors import auto_anchors
from .dataloaders import build_dataloaders
from .loss import YoloLoss
from .models.yolo import YOLO


def parse_opt() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train YOLOv11")
    parser.add_argument('--data', type=str, required=True, help='dataset YAML path')
    parser.add_argument('--img', type=int, default=640, help='image size')
    parser.add_argument('--batch', type=int, default=16, help='batch size')
    parser.add_argument('--epochs', type=int, default=300, help='number of epochs')
    parser.add_argument('--device', type=str, default='cpu', help='device id or cpu')
    parser.add_argument('--weights', type=str, default='', help='initial weights path')
    parser.add_argument('--workers', type=int, default=8, help='dataloader workers')
    parser.add_argument('--hyp', type=str, default='configs/default.yaml', help='hyperparameters YAML')
    parser.add_argument('--project', type=str, default='runs/train', help='save directory')
    parser.add_argument('--name', type=str, default='exp', help='experiment name')
    parser.add_argument('--val-only', action='store_true', help='run validation only')
    return parser.parse_args()


def train_one_epoch(model, dataloader, optimizer, loss_fn, device, epoch, epochs, scheduler=None):
    model.train()
    pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{epochs}", unit='batch')
    total_loss = 0.0
    for imgs, labels in pbar:
        imgs = imgs.to(device)
        # move labels to device
        targets = [l.to(device) for l in labels]
        optimizer.zero_grad()
        raw_preds, _ = model(imgs)
        loss, loss_items = loss_fn(raw_preds, targets)
        loss.backward()
        optimizer.step()
        if scheduler:
            scheduler.step()
        total_loss += loss.item()
        pbar.set_postfix({k: f"{v:.3f}" for k, v in loss_items.items(), 'loss': f"{loss.item():.3f}"})
    return total_loss / len(dataloader)


@torch.no_grad()
def validate(model, dataloader, device) -> Dict[str, float]:
    model.eval()
    # simple metric: mean IoU of predictions > conf_thres
    from .metrics import average_precision
    all_dets = []
    all_gts = []
    for imgs, labels in tqdm(dataloader, desc="Validation", unit='batch'):
        imgs = imgs.to(device)
        raw_preds, decoded = model(imgs)
        for i in range(len(imgs)):
            preds = decoded[0][i]  # [num_boxes, 5+nc]
            # convert boxes to xywh normalized
            boxes = preds[:, :4] / model.head.strides[0]
            scores = preds[:, 4]
            classes = preds[:, 5:].argmax(dim=1)
            # filter by conf
            mask = scores > 0.25
            boxes = boxes[mask]
            scores = scores[mask]
            classes = classes[mask]
            all_dets.append({'boxes': boxes.cpu(), 'scores': scores.cpu(), 'labels': classes.cpu()})
            # ground truth boxes
            gt = labels[i]
            gt_boxes = gt[:, 1:5]  # cx,cy,w,h
            # convert to xywh consistent with predicted (0-1)
            all_gts.append({'boxes': gt_boxes.cpu(), 'labels': gt[:, 0].long().cpu()})
    metrics = average_precision(all_dets, all_gts, model.nc)
    return metrics


def main(opt: argparse.Namespace):
    # load data yaml
    with open(opt.data) as f:
        data = yaml.safe_load(f)
    nc = data['nc']
    # load hyperparameters
    with open(opt.hyp) as f:
        hyp = yaml.safe_load(f)
        hyp = hyp.get('hyp', hyp)  # may wrap in 'hyp'
    # model config
    config = {
        'depth_multiple': hyp.get('depth_multiple', 0.33),
        'width_multiple': hyp.get('width_multiple', 0.50),
        'strides': hyp.get('strides', [8,16,32]),
        'anchors': hyp.get('anchors', 'auto'),
        'img_size': opt.img
    }
    device = torch.device(opt.device if torch.cuda.is_available() and opt.device != 'cpu' else 'cpu')
    model = YOLO(nc, config).to(device)
    # build dataloaders
    train_loader = build_dataloaders(opt.data, opt.img, opt.batch, opt.workers, shuffle=True, split='train')
    val_loader = build_dataloaders(opt.data, opt.img, opt.batch, opt.workers, shuffle=False, split='val')
    # auto anchors
    if config['anchors'] == 'auto':
        anchors = auto_anchors(train_loader.dataset, opt.img, n_anchors=9, thresh=0.98, save_dir=Path(opt.project)/'anchors')
        config['anchors'] = anchors
        # reinitialize model head with new anchors
        model.head = YOLOHead(nc, anchors, config['strides'])
        model.head.init_convs(model.backbone.channels[1:])
    # load weights if given
    if opt.weights:
        ckpt = torch.load(opt.weights, map_location=device)
        if 'model' in ckpt:
            model.load_state_dict(ckpt['model'], strict=False)
        else:
            model.load_state_dict(ckpt, strict=False)
    # loss
    loss_fn = YoloLoss(config['anchors'], config['strides'], nc, hyp)
    # optimizer
    lr0 = hyp.get('lr0', 0.01)
    momentum = hyp.get('momentum', 0.937)
    weight_decay = hyp.get('weight_decay', 0.0005)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr0, momentum=momentum, weight_decay=weight_decay)
    # scheduler
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=opt.epochs * len(train_loader), eta_min=lr0 * hyp.get('lrf', 0.2))
    # create dirs
    save_dir = Path(opt.project) / opt.name
    save_dir.mkdir(parents=True, exist_ok=True)
    # tensorboard
    tb_writer = SummaryWriter(str(save_dir))
    # train or val only
    if opt.val_only:
        print("Running validation only")
        metrics = validate(model, val_loader, device)
        print("Validation metrics:", metrics)
        return
    best_mAP = 0.0
    for epoch in range(opt.epochs):
        train_loss = train_one_epoch(model, train_loader, optimizer, loss_fn, device, epoch, opt.epochs, scheduler)
        tb_writer.add_scalar('loss/train', train_loss, epoch)
        # evaluate
        metrics = validate(model, val_loader, device)
        mAP50 = metrics.get('mAP50', 0.0)
        tb_writer.add_scalar('mAP50/val', mAP50, epoch)
        # save checkpoint
        ckpt = {
            'model': model.state_dict(),
            'optimizer': optimizer.state_dict(),
            'epoch': epoch,
            'metrics': metrics
        }
        torch.save(ckpt, save_dir / 'last.pt')
        if mAP50 > best_mAP:
            best_mAP = mAP50
            torch.save(ckpt, save_dir / 'best.pt')
        print(f"Epoch {epoch+1} finished. mAP50: {mAP50:.3f}")


if __name__ == '__main__':
    opt = parse_opt()
    main(opt)