"""Fine-tune torchvision SSDLite320 MobileNetV3-Large on the badminton player COCO dataset.

Dataset layout expected at `data/player` (Roboflow COCO JSON):
    data/player/
        train/_annotations.coco.json + *.jpg
        valid/_annotations.coco.json + *.jpg
        test/_annotations.coco.json  + *.jpg  (optional)

All player categories (e.g. Player, Player1, Player2) are merged into:
    0 = background
    1 = player

The best checkpoint stores only `model.state_dict()` (~9 MB, well under 50 MB) at:
    outputs/player/checkpoints/player_ssdlite_best.pt

Usage:
    python scripts/train_player_ssdlite.py
    python scripts/train_player_ssdlite.py --data-dir data/player --epochs 30 --batch-size 8
    python scripts/train_player_ssdlite.py --batch-size 16 --lr 5e-4 --save-metric map
    python scripts/train_player_ssdlite.py --resume outputs/player/checkpoints/player_ssdlite_best.pt
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from functools import partial
import json
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torchvision.transforms as T
import torchvision.transforms.functional as F
from torchvision.models.detection import (
    _utils as det_utils,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DATA_DIR = PROJECT_ROOT / "data" / "player"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "outputs" / "player" / "checkpoints" / "player_ssdlite_best.pt"
NUM_CLASSES = 2  # 0 = background, 1 = player


def _find_coco_json(split_dir: Path) -> Path:
    preferred = split_dir / "_annotations.coco.json"
    if preferred.is_file():
        return preferred
    candidates = sorted(split_dir.glob("*.json"))
    if not candidates:
        raise FileNotFoundError(f"No COCO JSON annotation file found in: {split_dir}")
    return candidates[0]


class BadmintonPlayerCocoDataset(Dataset):
    """COCO JSON dataset for badminton player detection (merges all player classes -> 1)."""

    def __init__(
        self,
        split_dir: Path,
        is_train: bool = False,
        hflip_prob: float = 0.5,
        color_jitter_prob: float = 0.8,
    ) -> None:
        self.split_dir = Path(split_dir)
        self.is_train = bool(is_train)
        self.hflip_prob = float(hflip_prob)
        self.color_jitter_prob = float(color_jitter_prob)
        self.color_jitter = T.ColorJitter(
            brightness=0.2,
            contrast=0.2,
            saturation=0.15,
            hue=0.02,
        )

        ann_path = _find_coco_json(self.split_dir)
        with ann_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        self.images: List[Dict[str, Any]] = coco.get("images", [])
        self.anns_by_img: Dict[int, List[Dict[str, Any]]] = {}
        for ann in coco.get("annotations", []):
            if ann.get("iscrowd", 0):
                continue
            self.anns_by_img.setdefault(int(ann["image_id"]), []).append(ann)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        img_info = self.images[idx]
        img_path = self.split_dir / img_info["file_name"]
        img = Image.open(img_path).convert("RGB")
        img_w, img_h = img.size

        anns = self.anns_by_img.get(int(img_info["id"]), [])
        boxes: List[List[float]] = []
        labels: List[int] = []

        for ann in anns:
            bbox = ann.get("bbox")
            if not bbox or len(bbox) != 4:
                continue
            x, y, w, h = (float(v) for v in bbox)
            x1 = max(0.0, min(x, float(img_w)))
            y1 = max(0.0, min(y, float(img_h)))
            x2 = max(0.0, min(x + w, float(img_w)))
            y2 = max(0.0, min(y + h, float(img_h)))
            if (x2 - x1) > 1.0 and (y2 - y1) > 1.0:
                boxes.append([x1, y1, x2, y2])
                labels.append(1)  # Class 1 = player (0 = background)

        # Badminton-safe augmentations (no aggressive cropping that drops players)
        if self.is_train:
            if random.random() < self.hflip_prob:
                img = F.hflip(img)
                if boxes:
                    boxes = [[img_w - b[2], b[1], img_w - b[0], b[3]] for b in boxes]
            if random.random() < self.color_jitter_prob:
                img = self.color_jitter(img)

        if boxes:
            boxes_t = torch.as_tensor(boxes, dtype=torch.float32)
            labels_t = torch.as_tensor(labels, dtype=torch.int64)
            area_t = (boxes_t[:, 2] - boxes_t[:, 0]) * (boxes_t[:, 3] - boxes_t[:, 1])
            iscrowd_t = torch.zeros((len(boxes),), dtype=torch.int64)
        else:
            boxes_t = torch.zeros((0, 4), dtype=torch.float32)
            labels_t = torch.zeros((0,), dtype=torch.int64)
            area_t = torch.zeros((0,), dtype=torch.float32)
            iscrowd_t = torch.zeros((0,), dtype=torch.int64)

        target: Dict[str, torch.Tensor] = {
            "boxes": boxes_t,
            "labels": labels_t,
            "image_id": torch.tensor([int(img_info["id"])], dtype=torch.int64),
            "area": area_t,
            "iscrowd": iscrowd_t,
        }
        return F.to_tensor(img), target


def collate_fn(
    batch: Sequence[Tuple[torch.Tensor, Dict[str, torch.Tensor]]],
) -> Tuple[Tuple[torch.Tensor, ...], Tuple[Dict[str, torch.Tensor], ...]]:
    return tuple(zip(*batch))


def build_player_ssdlite_model(
    num_classes: int = NUM_CLASSES,
    pretrained: bool = True,
) -> nn.Module:
    """Build SSDLite320 MobileNetV3-Large and replace classification head for `num_classes`."""
    if pretrained:
        model = ssdlite320_mobilenet_v3_large(weights="DEFAULT")
    else:
        model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)

    in_channels = det_utils.retrieve_out_channels(model.backbone, (320, 320))
    num_anchors = model.anchor_generator.num_anchors_per_location()
    norm_layer = partial(nn.BatchNorm2d, eps=0.001, momentum=0.03)
    model.head.classification_head = SSDLiteClassificationHead(
        in_channels=in_channels,
        num_anchors=num_anchors,
        num_classes=num_classes,
        norm_layer=norm_layer,
    )
    return model


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _resolve_device(device_arg: str) -> torch.device:
    choice = device_arg.strip().lower()
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested via --device cuda, but CUDA is unavailable.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _load_state_dict(checkpoint_path: Path, device: torch.device) -> Dict[str, Any]:
    """Load raw `state_dict` or dict containing `'model_state_dict'`."""
    try:
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(checkpoint_path, map_location=device)
    except Exception:
        state = torch.load(checkpoint_path, map_location=device, weights_only=False)

    if isinstance(state, dict) and "model_state_dict" in state:
        state = state["model_state_dict"]
    return state


def _set_batchnorm_eval(module: nn.Module) -> None:
    """Freeze BatchNorm running stats while keeping detection model in training loss mode."""
    for m in module.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()


def _box_iou_np(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU matrix between (N, 4) and (M, 4) boxes in [x1, y1, x2, y2]."""
    if boxes_a.size == 0 or boxes_b.size == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )

    lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-6)
    return inter / union


def _compute_ap50(
    gt_by_image: Dict[int, np.ndarray],
    preds: List[Tuple[int, float, np.ndarray]],
    iou_thresh: float = 0.50,
) -> float:
    """Compute single-class AP@0.50 across all validation images."""
    total_gt = sum(len(boxes) for boxes in gt_by_image.values())
    if total_gt == 0 or not preds:
        return 0.0

    preds_sorted = sorted(preds, key=lambda x: x[1], reverse=True)
    matched: Dict[int, np.ndarray] = {
        img_id: np.zeros((len(boxes),), dtype=bool)
        for img_id, boxes in gt_by_image.items()
    }

    tp = np.zeros((len(preds_sorted),), dtype=np.float32)
    fp = np.zeros((len(preds_sorted),), dtype=np.float32)

    for idx, (img_id, _score, box) in enumerate(preds_sorted):
        gt_boxes = gt_by_image.get(img_id)
        if gt_boxes is None or len(gt_boxes) == 0:
            fp[idx] = 1.0
            continue

        ious = _box_iou_np(box[None, :], gt_boxes)[0]
        best_gt = int(np.argmax(ious))
        if ious[best_gt] >= iou_thresh and not matched[img_id][best_gt]:
            tp[idx] = 1.0
            matched[img_id][best_gt] = True
        else:
            fp[idx] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / float(total_gt)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-6)

    # All-point interpolated AP (standard PASCAL VOC 2010+ / COCO single-threshold AP)
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])

    idx_change = np.where(mrec[1:] != mrec[:-1])[0]
    ap = float(np.sum((mrec[idx_change + 1] - mrec[idx_change]) * mpre[idx_change + 1]))
    return ap


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scaler: Optional[torch.amp.GradScaler],
    use_amp: bool,
    grad_clip: float,
) -> Tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    total_cls = 0.0
    total_reg = 0.0
    num_batches = 0

    for images, targets in loader:
        images_dev = [img.to(device, non_blocking=(device.type == "cuda")) for img in images]
        targets_dev = [
            {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in t.items()}
            for t in targets
        ]

        optimizer.zero_grad(set_to_none=True)
        amp_ctx = (
            torch.amp.autocast(device_type="cuda", enabled=True)
            if use_amp
            else nullcontext()
        )
        with amp_ctx:
            loss_dict = model(images_dev, targets_dev)
            loss = sum(loss_dict.values())

        if not torch.isfinite(loss):
            continue

        if scaler is not None and use_amp:
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        total_loss += float(loss.item())
        total_cls += float(loss_dict.get("classification", torch.tensor(0.0)).item())
        total_reg += float(loss_dict.get("bbox_regression", torch.tensor(0.0)).item())
        num_batches += 1

    denom = max(1, num_batches)
    return total_loss / denom, total_cls / denom, total_reg / denom


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
    score_thresh: float = 0.05,
) -> Tuple[float, float]:
    """Compute validation loss and player AP@0.50."""
    # 1) Validation loss (train mode with frozen BatchNorm running stats)
    model.train()
    _set_batchnorm_eval(model)
    val_loss = 0.0
    num_batches = 0

    amp_ctx = (
        torch.amp.autocast(device_type="cuda", enabled=True)
        if use_amp
        else nullcontext()
    )

    for images, targets in loader:
        images_dev = [img.to(device, non_blocking=(device.type == "cuda")) for img in images]
        targets_dev = [
            {k: v.to(device, non_blocking=(device.type == "cuda")) for k, v in t.items()}
            for t in targets
        ]
        with amp_ctx:
            loss_dict = model(images_dev, targets_dev)
            loss = sum(loss_dict.values())
        if torch.isfinite(loss):
            val_loss += float(loss.item())
            num_batches += 1

    avg_val_loss = val_loss / max(1, num_batches)

    # 2) Validation AP@0.50 in eval mode
    model.eval()
    gt_by_image: Dict[int, np.ndarray] = {}
    preds: List[Tuple[int, float, np.ndarray]] = []
    sample_idx = 0

    for images, targets in loader:
        images_dev = [img.to(device, non_blocking=(device.type == "cuda")) for img in images]
        with amp_ctx:
            outputs = model(images_dev)

        for out, tgt in zip(outputs, targets):
            img_key = sample_idx
            sample_idx += 1
            gt_by_image[img_key] = tgt["boxes"].cpu().numpy().astype(np.float32)

            boxes = out["boxes"].detach().float().cpu().numpy()
            scores = out["scores"].detach().float().cpu().numpy()
            labels = out["labels"].detach().cpu().numpy()

            for box, score, label in zip(boxes, scores, labels):
                if int(label) == 1 and float(score) >= score_thresh:
                    preds.append((img_key, float(score), box.astype(np.float32)))

    ap50 = _compute_ap50(gt_by_image, preds, iou_thresh=0.50)
    return avg_val_loss, ap50


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Fine-tune SSDLite320 MobileNetV3-Large on badminton player COCO dataset."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DEFAULT_DATA_DIR,
        help=f"Root directory containing train/ and valid/ COCO splits (default: {DEFAULT_DATA_DIR}).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help=f"Path to save best model state_dict (.pt) (default: {DEFAULT_OUTPUT_PATH}).",
    )
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Optional checkpoint path (.pt) to resume fine-tuning from (e.g. outputs/player/checkpoints/player_ssdlite_best.pt).",
    )
    parser.add_argument(
        "--start-epoch",
        type=int,
        default=None,
        help="Starting epoch number for logging (default: 1 fresh, 31 when --resume is set).",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Number of epochs to train (default: 30 fresh, 40 when --resume is set).",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size (default: 8).")
    parser.add_argument(
        "--lr",
        type=float,
        default=None,
        help="Initial learning rate (default: 5e-4 fresh, 1e-4 when --resume is set).",
    )
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="Weight decay (default: 1e-4).")
    parser.add_argument(
        "--patience",
        type=int,
        default=10,
        help="Early-stopping patience in epochs without improvement (0 to disable, default: 10).",
    )
    parser.add_argument(
        "--optimizer",
        type=str,
        choices=("adamw", "sgd"),
        default="adamw",
        help="Optimizer choice: adamw or sgd (default: adamw).",
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        choices=("cosine", "step"),
        default="cosine",
        help="LR scheduler: cosine (CosineAnnealingLR) or step (StepLR) (default: cosine).",
    )
    parser.add_argument(
        "--save-metric",
        type=str,
        choices=("val_loss", "map"),
        default="val_loss",
        help="Metric used to select best checkpoint: val_loss (lowest) or map (highest AP@0.50).",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cuda", "cpu"),
        default="auto",
        help="Device to train on: auto, cuda, or cpu (default: auto).",
    )
    parser.add_argument("--num-workers", type=int, default=2, help="DataLoader workers (default: 2).")
    parser.add_argument("--grad-clip", type=float, default=10.0, help="Gradient norm clip (default: 10.0).")
    parser.add_argument("--no-amp", action="store_true", default=False, help="Disable CUDA AMP.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = _build_arg_parser().parse_args(argv)
    _set_seed(args.seed)

    device = _resolve_device(args.device)
    use_amp = bool((not args.no_amp) and device.type == "cuda")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_dir = args.data_dir / "train"
    val_dir = args.data_dir / "valid"
    if not train_dir.is_dir() or not val_dir.is_dir():
        raise FileNotFoundError(
            f"Expected 'train/' and 'valid/' subdirectories inside {args.data_dir}"
        )

    train_dataset = BadmintonPlayerCocoDataset(train_dir, is_train=True)
    val_dataset = BadmintonPlayerCocoDataset(val_dir, is_train=False)

    drop_last_train = len(train_dataset) > args.batch_size
    pin_memory = device.type == "cuda"
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
        drop_last=drop_last_train,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn,
    )

    is_resume = args.resume is not None
    epochs = int(args.epochs) if args.epochs is not None else (40 if is_resume else 30)
    lr = float(args.lr) if args.lr is not None else (1e-4 if is_resume else 5e-4)
    start_epoch = int(args.start_epoch) if args.start_epoch is not None else (31 if is_resume else 1)
    end_epoch = start_epoch + epochs - 1
    patience = max(0, int(args.patience))

    print(
        f"[train] Device: {device} | AMP: {'ON' if use_amp else 'OFF'} | "
        f"Train: {len(train_dataset)} imgs | Valid: {len(val_dataset)} imgs"
    )
    print(
        f"[train] Mode: {'RESUME' if is_resume else 'TRAIN'} | "
        f"Epochs: {start_epoch}..{end_epoch} ({epochs} epochs) | Batch: {args.batch_size} | "
        f"Opt: {args.optimizer} (lr={lr:.2e}) | Sched: {args.scheduler} | "
        f"Best by: {args.save_metric} | Patience: {patience if patience > 0 else 'OFF'}"
    )

    model = build_player_ssdlite_model(num_classes=NUM_CLASSES, pretrained=(not is_resume))
    if is_resume:
        resume_path = Path(args.resume)
        if not resume_path.is_file():
            raise FileNotFoundError(f"Resume checkpoint not found: {resume_path}")
        state = _load_state_dict(resume_path, device)
        model.load_state_dict(state)
        size_mb = resume_path.stat().st_size / (1024.0 * 1024.0)
        print(f"[train] Loaded resume weights from: {resume_path} ({size_mb:.2f} MB)")
    model.to(device)

    if args.optimizer == "adamw":
        optimizer: torch.optim.Optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=args.weight_decay,
        )
    else:
        optimizer = torch.optim.SGD(
            model.parameters(),
            lr=lr,
            momentum=0.9,
            weight_decay=args.weight_decay,
        )

    if args.scheduler == "cosine":
        scheduler: torch.optim.lr_scheduler.LRScheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, epochs),
            eta_min=1e-6,
        )
    else:
        step_size = max(1, epochs // 3)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.2)

    scaler = torch.amp.GradScaler("cuda") if use_amp else None

    output_path: Path = args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)

    best_val_loss = float("inf")
    best_ap50 = -1.0
    if is_resume:
        init_val_loss, init_ap50 = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            use_amp=use_amp,
        )
        best_val_loss = init_val_loss
        best_ap50 = init_ap50
        print(
            f"[train] Resume baseline | val_loss: {init_val_loss:.4f} | val_AP50: {init_ap50:.4f}"
        )

    no_improve_epochs = 0
    train_start = time.perf_counter()

    for epoch in range(start_epoch, end_epoch + 1):
        epoch_t0 = time.perf_counter()
        lr_now = optimizer.param_groups[0]["lr"]

        train_loss, train_cls, train_reg = train_one_epoch(
            model=model,
            loader=train_loader,
            optimizer=optimizer,
            device=device,
            scaler=scaler,
            use_amp=use_amp,
            grad_clip=args.grad_clip,
        )
        val_loss, val_ap50 = evaluate(
            model=model,
            loader=val_loader,
            device=device,
            use_amp=use_amp,
        )
        scheduler.step()
        epoch_sec = time.perf_counter() - epoch_t0

        is_best = (
            (val_loss < best_val_loss)
            if args.save_metric == "val_loss"
            else (val_ap50 > best_ap50)
        )
        if is_best:
            no_improve_epochs = 0
            best_val_loss = min(best_val_loss, val_loss)
            best_ap50 = max(best_ap50, val_ap50)
            torch.save(model.state_dict(), output_path)
            size_mb = output_path.stat().st_size / (1024.0 * 1024.0)
            status_tag = f"  * saved best ({size_mb:.2f} MB)"
        else:
            no_improve_epochs += 1
            status_tag = (
                f"  (no improve {no_improve_epochs}/{patience})"
                if patience > 0
                else f"  (no improve {no_improve_epochs})"
            )

        print(
            f"Epoch [{epoch:02d}/{end_epoch:02d}] | "
            f"train_loss: {train_loss:.4f} (cls={train_cls:.3f}, reg={train_reg:.3f}) | "
            f"val_loss: {val_loss:.4f} | val_AP50: {val_ap50:.4f} | "
            f"lr: {lr_now:.2e} | time: {epoch_sec:.1f}s{status_tag}"
        )

        if patience > 0 and no_improve_epochs >= patience:
            print(
                f"[train] Early stopping triggered at epoch {epoch} "
                f"(no improvement for {patience} consecutive epochs)."
            )
            break

    total_sec = time.perf_counter() - train_start
    if output_path.is_file():
        size_mb = output_path.stat().st_size / (1024.0 * 1024.0)
        print(
            f"[train] Done in {total_sec:.1f}s. Best checkpoint: {output_path} "
            f"({size_mb:.2f} MB) | best_val_loss={best_val_loss:.4f} | best_AP50={best_ap50:.4f}"
        )
    else:
        print(f"[train] Done in {total_sec:.1f}s. Warning: no checkpoint was saved.")


if __name__ == "__main__":
    main()
