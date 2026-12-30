"""Training pipeline for Phase 1: ResNet34-UNet 30-Keypoint Court Detection.

Follows `PipelineScriptsSpec` and `CheckpointPayload` defined in `configs/court_config.py`.
Usage:
    python -m src.court.train [--epochs 60] [--batch-size 8] [--lr 3e-4] [--no-amp]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR

from configs.court_config import CheckpointPayload, CourtConfig, get_default_config
from src.court.dataset import build_dataloader
from src.court.homography import decode_heatmaps, estimate_homography
from src.court.model import build_court_model


def set_seed(seed: int) -> None:
    """Set random seeds for reproducible training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class WeightedHeatmapBCELoss(nn.Module):
    """AMP-safe weighted BCE-with-logits loss for continuous 2D Gaussian heatmaps.

    Computed in float32 to avoid fp16 underflow. Applies higher weight near Gaussian
    peaks so sparse foreground keypoints are not overwhelmed by background pixels.
    """

    def __init__(self, pos_weight: float = 20.0) -> None:
        super().__init__()
        self.pos_weight = float(pos_weight)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        logits_f32 = logits.float()
        targets_f32 = targets.float()
        bce = F.binary_cross_entropy_with_logits(
            logits_f32, targets_f32, reduction="none"
        )
        weight = 1.0 + (self.pos_weight - 1.0) * targets_f32
        return (bce * weight).mean()


def _threshold_metric_name(thresh_px: float) -> str:
    """Format PCK metric key matching `PipelineScriptsSpec` (e.g. `pck@5px`)."""
    val = int(thresh_px) if float(thresh_px).is_integer() else thresh_px
    return f"pck@{val}px"


def train_one_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    use_amp: bool,
    grad_clip_norm: float,
) -> float:
    """Run one training epoch and return mean loss."""
    model.train()
    total_loss = 0.0
    num_samples = 0

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        heatmaps = batch["heatmaps"].to(device, non_blocking=True)
        batch_size = images.size(0)

        optimizer.zero_grad(set_to_none=True)

        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, heatmaps)

        if use_amp:
            scaler.scale(loss).backward()
            if grad_clip_norm > 0.0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        total_loss += float(loss.item()) * batch_size
        num_samples += batch_size

    return total_loss / max(1, num_samples)


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    loader: Any,
    criterion: nn.Module,
    config: CourtConfig,
    device: torch.device,
    use_amp: bool,
) -> Dict[str, float]:
    """Evaluate model on the validation split and compute keypoint & Homography metrics."""
    model.eval()
    total_loss = 0.0
    num_samples = 0

    all_errors_px: List[float] = []
    valid_homographies = 0
    reproj_errors: List[float] = []

    h_in, w_in = config.input_size

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        heatmaps_gt = batch["heatmaps"].to(device, non_blocking=True)
        keypoints_gt = batch["keypoints"].cpu().numpy()   # (B, 30, 2) in model-input coords
        visibility_gt = batch["visibility"].cpu().numpy() # (B, 30)
        orig_sizes = batch["orig_size"].cpu().numpy()     # (B, 2) -> (orig_h, orig_w)

        batch_size = images.size(0)
        with torch.amp.autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, heatmaps_gt)

        total_loss += float(loss.item()) * batch_size
        num_samples += batch_size

        probs = torch.sigmoid(logits.float()).cpu().numpy()

        for i in range(batch_size):
            orig_h = int(orig_sizes[i, 0])
            orig_w = int(orig_sizes[i, 1])

            pred = decode_heatmaps(
                probs[i],
                orig_size=(orig_h, orig_w),
                conf_threshold=config.conf_threshold,
                subpixel=True,
            )

            # Rescale GT keypoints from model input space back to original image pixels.
            vis_mask = visibility_gt[i] > 0.0
            if np.any(vis_mask):
                gt_xy = keypoints_gt[i, vis_mask].copy()
                gt_xy[:, 0] *= float(orig_w) / float(w_in)
                gt_xy[:, 1] *= float(orig_h) / float(h_in)
                pred_xy = pred.keypoints_xy[vis_mask]
                dists = np.linalg.norm(pred_xy - gt_xy, axis=1)
                all_errors_px.extend(dists.tolist())

            homog = estimate_homography(pred, config)
            if homog.is_valid:
                valid_homographies += 1
                if math.isfinite(homog.reproj_error_px):
                    reproj_errors.append(float(homog.reproj_error_px))

    val_loss = total_loss / max(1, num_samples)

    if all_errors_px:
        err_arr = np.asarray(all_errors_px, dtype=np.float32)
        mean_px_error = float(np.mean(err_arr))
        median_px_error = float(np.median(err_arr))
        pck_metrics = {
            _threshold_metric_name(th): float(np.mean(err_arr <= float(th)))
            for th in config.pck_thresholds_px
        }
    else:
        mean_px_error = float("inf")
        median_px_error = float("inf")
        pck_metrics = {
            _threshold_metric_name(th): 0.0 for th in config.pck_thresholds_px
        }

    homog_valid_rate = float(valid_homographies) / float(max(1, num_samples))
    mean_reproj_error_px = (
        float(np.mean(reproj_errors)) if reproj_errors else float("inf")
    )

    metrics: Dict[str, float] = {
        "val_loss": val_loss,
        "mean_px_error": mean_px_error,
        "median_px_error": median_px_error,
        **pck_metrics,
        "homography_valid_rate": homog_valid_rate,
        "mean_reproj_error_px": mean_reproj_error_px,
    }
    return metrics


def _save_checkpoint(
    path: Path,
    epoch: int,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    best_val_metric: float,
    metrics: Dict[str, float],
    config: CourtConfig,
) -> None:
    """Save checkpoint strictly following `CheckpointPayload` schema."""
    payload: CheckpointPayload = {
        "epoch": int(epoch),
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "best_val_metric": float(best_val_metric),
        "metrics": {k: float(v) for k, v in metrics.items()},
        "config": config.to_serializable_dict(),
    }
    torch.save(payload, str(path))


def _sanitize_for_json(obj: Any) -> Any:
    """Replace non-finite floats (inf/nan) with None for valid JSON output."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    return obj


def train_court_model(config: CourtConfig) -> Path:
    """Train the ResNet34-UNet court keypoint detector and return `best_checkpoint_path`."""
    set_seed(config.seed)
    config.ensure_output_dirs()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = bool(config.use_amp and device.type == "cuda")

    print(
        f"[CourtTrain] device={device} | amp={use_amp} | epochs={config.epochs} "
        f"| batch_size={config.batch_size} | lr={config.lr}"
    )

    train_loader = build_dataloader("train", config, augment=True, shuffle=True)
    val_loader = build_dataloader("valid", config, augment=False, shuffle=False)
    print(
        f"[CourtTrain] train_samples={len(train_loader.dataset)} "
        f"| val_samples={len(val_loader.dataset)}"
    )

    model = build_court_model(config).to(device)
    criterion = WeightedHeatmapBCELoss(pos_weight=config.pos_weight)
    optimizer = AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    scheduler = CosineAnnealingLR(
        optimizer,
        T_max=max(1, config.epochs),
        eta_min=config.min_lr,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_metric = -1.0
    best_mean_err = float("inf")
    history: List[Dict[str, Any]] = []
    history_path = config.output_dir / "train_history.json"

    for epoch in range(1, config.epochs + 1):
        t0 = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])

        train_loss = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            use_amp=use_amp,
            grad_clip_norm=config.grad_clip_norm,
        )

        val_metrics = validate_one_epoch(
            model=model,
            loader=val_loader,
            criterion=criterion,
            config=config,
            device=device,
            use_amp=use_amp,
        )

        scheduler.step()
        elapsed = time.perf_counter() - t0

        score_metric = float(val_metrics.get("pck@10px", 0.0))
        val_mean_err = float(val_metrics.get("mean_px_error", float("inf")))
        is_best = (score_metric > best_val_metric) or (
            math.isclose(score_metric, best_val_metric, abs_tol=1e-6)
            and val_mean_err < best_mean_err
        )
        if is_best:
            best_val_metric = score_metric
            best_mean_err = val_mean_err

        row_metrics = {
            "train_loss": float(train_loss),
            "lr": current_lr,
            "epoch_time_s": float(elapsed),
            **val_metrics,
        }
        history.append({"epoch": epoch, **row_metrics})

        _save_checkpoint(
            path=config.last_checkpoint_path,
            epoch=epoch,
            model=model,
            optimizer=optimizer,
            best_val_metric=best_val_metric,
            metrics=val_metrics,
            config=config,
        )
        if is_best:
            _save_checkpoint(
                path=config.best_checkpoint_path,
                epoch=epoch,
                model=model,
                optimizer=optimizer,
                best_val_metric=best_val_metric,
                metrics=val_metrics,
                config=config,
            )

        with history_path.open("w", encoding="utf-8") as f:
            json.dump(_sanitize_for_json(history), f, indent=2)

        best_tag = " *BEST*" if is_best else ""
        reproj_str = (
            f"{val_metrics['mean_reproj_error_px']:.2f}px"
            if math.isfinite(val_metrics["mean_reproj_error_px"])
            else "inf"
        )
        print(
            f"[Epoch {epoch:03d}/{config.epochs:03d}] "
            f"lr={current_lr:.2e} | tr_loss={train_loss:.4f} | val_loss={val_metrics['val_loss']:.4f} | "
            f"px_err={val_metrics['mean_px_error']:.2f}px (med {val_metrics['median_px_error']:.2f}) | "
            f"PCK@5/10/15={val_metrics.get('pck@5px', 0.0)*100:.1f}%/"
            f"{val_metrics.get('pck@10px', 0.0)*100:.1f}%/"
            f"{val_metrics.get('pck@15px', 0.0)*100:.1f}% | "
            f"H_ok={val_metrics['homography_valid_rate']*100:.1f}% (reproj {reproj_str}) | "
            f"{elapsed:.1f}s{best_tag}"
        )

    print(
        f"[CourtTrain] Done. Best PCK@10px={best_val_metric*100:.2f}% | "
        f"saved -> {config.best_checkpoint_path}"
    )
    return config.best_checkpoint_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train ResNet34-UNet for 30-keypoint badminton court detection."
    )
    parser.add_argument("--epochs", type=int, default=None, help="Number of training epochs.")
    parser.add_argument("--batch-size", type=int, default=None, help="Mini-batch size.")
    parser.add_argument("--lr", type=float, default=None, help="Initial learning rate.")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision (AMP).")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = get_default_config()
    if args.epochs is not None:
        config.epochs = args.epochs
    if args.batch_size is not None:
        config.batch_size = args.batch_size
    if args.lr is not None:
        config.lr = args.lr
    if args.no_amp:
        config.use_amp = False
    train_court_model(config)


if __name__ == "__main__":
    main()
