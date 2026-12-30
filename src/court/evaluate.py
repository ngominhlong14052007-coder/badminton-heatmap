"""Evaluation pipeline for Phase 1 court keypoint detection & Homography.

Runs inference on a split (default: `test`, 75 images), logs PCK / pixel error /
Homography validity & reprojection error, and saves Pred-vs-GT visual comparisons.

CLI:
    python -m src.court.evaluate \
        --checkpoint outputs/court/checkpoints/court_resnet34_unet_best.pt \
        --split test
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import torch

from configs.court_config import (
    CourtConfig,
    KeypointPrediction,
    get_default_config,
)
from src.court.dataset import build_dataloader
from src.court.homography import decode_heatmaps, draw_court_overlay, estimate_homography
from src.court.model import load_court_model


def _draw_pred_vs_gt_panel(
    image_bgr: np.ndarray,
    gt_xy: np.ndarray,
    gt_vis: np.ndarray,
    pred: KeypointPrediction,
    homography_valid: bool,
    reproj_err: float,
    title: str,
) -> np.ndarray:
    """Create a single side-by-side comparison panel: GT (green) vs Pred (red/cyan)."""
    canvas = image_bgr.copy()

    # Draw GT keypoints (green circles)
    for k in range(gt_xy.shape[0]):
        if gt_vis[k] <= 0.5:
            continue
        gx, gy = int(round(gt_xy[k, 0])), int(round(gt_xy[k, 1]))
        cv2.circle(canvas, (gx, gy), 5, (0, 255, 0), 2)

    # Draw predicted keypoints (red if valid, orange if low-confidence) and error lines
    for k in range(pred.keypoints_xy.shape[0]):
        px, py = int(round(pred.keypoints_xy[k, 0])), int(round(pred.keypoints_xy[k, 1]))
        color = (0, 0, 255) if pred.valid_mask[k] else (0, 165, 255)
        cv2.circle(canvas, (px, py), 3, color, -1)

        if gt_vis[k] > 0.5:
            gx, gy = int(round(gt_xy[k, 0])), int(round(gt_xy[k, 1]))
            cv2.line(canvas, (gx, gy), (px, py), (255, 255, 0), 1)

    status = f"H={'OK' if homography_valid else 'FAIL'} reproj={reproj_err:.2f}px"
    cv2.putText(canvas, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    cv2.putText(canvas, status, (8, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.putText(
        canvas,
        "Green=GT | Red=Pred(valid) | Orange=Pred(low conf)",
        (8, canvas.shape[0] - 12),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 255),
        1,
    )
    return canvas


def _save_comparison_grid(panels: List[np.ndarray], out_path: Path, cols: int = 4) -> None:
    """Arrange visual comparison panels into a grid image and save to disk."""
    if not panels:
        return

    h, w = panels[0].shape[:2]
    rows = math.ceil(len(panels) / cols)
    grid = np.zeros((rows * h, cols * w, 3), dtype=np.uint8)

    for idx, panel in enumerate(panels):
        r, c = divmod(idx, cols)
        resized = panel if panel.shape[:2] == (h, w) else cv2.resize(panel, (w, h))
        grid[r * h : (r + 1) * h, c * w : (c + 1) * w] = resized

    cv2.imwrite(str(out_path), grid)


@torch.no_grad()
def evaluate_court_model(
    checkpoint_path: Path | str,
    config: CourtConfig,
    split: str = "test",
) -> Dict[str, float]:
    """Evaluate a trained court keypoint model on the specified dataset split."""
    config.ensure_output_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model, _ = load_court_model(checkpoint_path, config=config, device=device)
    model.eval()

    loader = build_dataloader(split, config, augment=False, shuffle=False)
    split_dir = config.split_dir(split)
    h_in, w_in = config.input_size

    all_errors: List[float] = []
    valid_homographies = 0
    reproj_errors: List[float] = []
    num_images = 0

    vis_dir = config.eval_dir / f"{split}_comparisons"
    vis_dir.mkdir(parents=True, exist_ok=True)
    comparison_panels: List[np.ndarray] = []

    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        probs = model.predict_heatmaps(images).cpu().numpy()

        gt_kps_in = batch["keypoints"].numpy()
        gt_vis_batch = batch["visibility"].numpy()
        orig_sizes = batch["orig_size"].numpy()
        file_names = batch["file_name"]

        for i in range(probs.shape[0]):
            num_images += 1
            orig_h, orig_w = int(orig_sizes[i, 0]), int(orig_sizes[i, 1])
            file_name = str(file_names[i])

            pred = decode_heatmaps(
                probs[i],
                orig_size=(orig_h, orig_w),
                conf_threshold=config.conf_threshold,
                subpixel=True,
            )
            homography = estimate_homography(pred, config)
            if homography.is_valid:
                valid_homographies += 1
                reproj_errors.append(float(homography.reproj_error_px))

            # Rescale GT keypoints from model input coords -> original image pixels
            gt_orig = gt_kps_in[i].copy()
            gt_orig[:, 0] *= float(orig_w) / float(w_in)
            gt_orig[:, 1] *= float(orig_h) / float(h_in)
            gt_vis = gt_vis_batch[i]

            vis_mask = gt_vis > 0.5
            if np.any(vis_mask):
                dists = np.linalg.norm(pred.keypoints_xy[vis_mask] - gt_orig[vis_mask], axis=-1)
                all_errors.extend(dists.tolist())

            # Save individual Pred vs GT visualization samples
            if len(comparison_panels) < config.eval_vis_samples:
                img_path = split_dir / file_name
                img_bgr = cv2.imread(str(img_path))
                if img_bgr is not None:
                    panel_kp = _draw_pred_vs_gt_panel(
                        img_bgr,
                        gt_orig,
                        gt_vis,
                        pred,
                        homography.is_valid,
                        homography.reproj_error_px,
                        title=file_name[:28],
                    )
                    panel_overlay = draw_court_overlay(img_bgr, homography, pred=pred, config=config)
                    side_by_side = np.hstack([panel_kp, panel_overlay])

                    cv2.imwrite(str(vis_dir / f"{Path(file_name).stem}_compare.jpg"), side_by_side)
                    comparison_panels.append(cv2.resize(panel_kp, (320, 320)))

    # Compute summary metrics
    metrics: Dict[str, float] = {}
    if all_errors:
        err_arr = np.asarray(all_errors, dtype=np.float32)
        metrics["mean_px_error"] = float(np.mean(err_arr))
        metrics["median_px_error"] = float(np.median(err_arr))
        for thresh in config.pck_thresholds_px:
            key = f"pck@{int(thresh)}px" if float(thresh).is_integer() else f"pck@{thresh}px"
            metrics[key] = float(np.mean(err_arr <= thresh))
    else:
        metrics["mean_px_error"] = float("inf")
        metrics["median_px_error"] = float("inf")
        for thresh in config.pck_thresholds_px:
            key = f"pck@{int(thresh)}px" if float(thresh).is_integer() else f"pck@{thresh}px"
            metrics[key] = 0.0

    metrics["homography_valid_rate"] = float(valid_homographies) / float(max(num_images, 1))
    metrics["mean_reproj_error_px"] = (
        float(np.mean(reproj_errors)) if reproj_errors else float("inf")
    )

    # Save metrics JSON & comparison grid
    metrics_path = config.eval_dir / f"metrics_{split}.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    grid_path = config.eval_dir / f"grid_{split}_pred_vs_gt.jpg"
    _save_comparison_grid(comparison_panels, grid_path, cols=4)

    print(f"Evaluated split='{split}' ({num_images} images) -> {metrics_path}")
    for k, v in metrics.items():
        if k.startswith("pck@") or k == "homography_valid_rate":
            print(f"  {k}: {v * 100.0:.2f}%")
        else:
            print(f"  {k}: {v:.4f}")
    print(f"Saved visual comparison grid: {grid_path}")

    return metrics


def parse_args() -> argparse.Namespace:
    default_config = get_default_config()
    parser = argparse.ArgumentParser(description="Evaluate Phase 1 badminton court keypoint detector.")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(default_config.best_checkpoint_path),
        help="Path to trained `.pt` checkpoint.",
    )
    parser.add_argument(
        "--split",
        type=str,
        default="test",
        choices=("train", "valid", "test"),
        help="Dataset split to evaluate.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = get_default_config()
    evaluate_court_model(args.checkpoint, config, split=args.split)


if __name__ == "__main__":
    main()
