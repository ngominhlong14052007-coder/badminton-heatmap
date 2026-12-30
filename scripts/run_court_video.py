"""Run Phase 1 court detection and fixed-camera Homography calibration on a video.

Implements the `PipelineScriptsSpec` contract for `scripts/run_court_video.py` defined in
`configs/court_config.py`:
- Public function:
    `process_court_video(video_path, checkpoint_path, config, output_video_path=None) -> HomographyResult`
- CLI:
    `python -m scripts.run_court_video --video data/videos/demo1.mp4 --checkpoint outputs/court/checkpoints/court_resnet34_unet_best.pt`
- Artifacts written under `outputs/court/videos/` (or parent of `output_video_path`):
    1) `<stem>_court_overlay.mp4`  — full video with static consensus court wireframe
    2) `<stem>_topdown.jpg`        — metric top-down warped snapshot of the court
    3) `<stem>_homography.npz`     — calibrated matrices for Phase 2 & 3 reuse
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np
import torch

from configs.court_config import CourtConfig, HomographyResult, KeypointPrediction, get_default_config
from src.court.dataset import preprocess_frame
from src.court.homography import (
    aggregate_video_homography,
    decode_heatmaps,
    draw_court_overlay,
    warp_court_topdown,
)
from src.court.model import load_court_model


def _select_calibration_indices(total_frames: int, num_samples: int) -> List[int]:
    """Return sorted unique frame indices evenly spaced across the video."""
    if num_samples <= 0:
        raise ValueError(f"num_samples must be positive, got {num_samples}.")
    if total_frames <= 0:
        return []
    count = min(total_frames, num_samples)
    raw = np.linspace(0, total_frames - 1, num=count, dtype=int)
    return sorted({int(i) for i in raw})


def _collect_calibration_predictions(
    cap: cv2.VideoCapture,
    model: torch.nn.Module,
    config: CourtConfig,
    device: torch.device,
) -> Tuple[List[KeypointPrediction], Optional[np.ndarray]]:
    """Sample frames from `cap`, run model inference, and return predictions + snapshot frame."""
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    target_indices = _select_calibration_indices(
        total_frames=total_frames,
        num_samples=int(config.video_calibration_frames),
    )

    predictions: List[KeypointPrediction] = []
    snapshot_frames: List[np.ndarray] = []

    def _infer_frame(frame_bgr: np.ndarray) -> KeypointPrediction:
        tensor, orig_size = preprocess_frame(frame_bgr, config)
        tensor = tensor.to(device, non_blocking=True)
        with torch.no_grad():
            heatmaps = model.predict_heatmaps(tensor)[0]
        return decode_heatmaps(
            heatmaps=heatmaps,
            orig_size=orig_size,
            conf_threshold=float(config.conf_threshold),
            subpixel=True,
        )

    if target_indices:
        for idx in target_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                continue
            predictions.append(_infer_frame(frame_bgr))
            snapshot_frames.append(frame_bgr)
    else:
        # Fallback when container metadata does not report total frame count.
        max_samples = int(config.video_calibration_frames)
        while len(predictions) < max_samples:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            predictions.append(_infer_frame(frame_bgr))
            snapshot_frames.append(frame_bgr)

    snapshot_frame: Optional[np.ndarray] = None
    if snapshot_frames:
        # Use middle sampled frame to avoid potential fade-in on frame 0.
        snapshot_frame = snapshot_frames[len(snapshot_frames) // 2]

    return predictions, snapshot_frame


def _save_homography_npz(npz_path: Path, homography: HomographyResult) -> None:
    """Save calibrated HomographyResult to `.npz` using the exact Phase 1 contract keys."""
    H_img_to_court = (
        np.asarray(homography.H_img_to_court, dtype=np.float64)
        if homography.H_img_to_court is not None
        else np.full((3, 3), np.nan, dtype=np.float64)
    )
    H_court_to_img = (
        np.asarray(homography.H_court_to_img, dtype=np.float64)
        if homography.H_court_to_img is not None
        else np.full((3, 3), np.nan, dtype=np.float64)
    )
    corners_img = (
        np.asarray(homography.corners_img, dtype=np.float32)
        if homography.corners_img is not None
        else np.full((4, 2), np.nan, dtype=np.float32)
    )

    np.savez(
        str(npz_path),
        H_img_to_court=H_img_to_court,
        H_court_to_img=H_court_to_img,
        corners_img=corners_img,
        reproj_error_px=np.float64(homography.reproj_error_px),
        num_inliers=np.int64(homography.num_inliers),
    )


def _render_overlay_video(
    video_path: Path,
    overlay_path: Path,
    homography: HomographyResult,
    config: CourtConfig,
) -> int:
    """Write the full video with the static consensus court wireframe overlaid."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to reopen video for rendering: {video_path}")

    writer: Optional[cv2.VideoWriter] = None
    written_frames = 0
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0.0:
            fps = 30.0
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            raise RuntimeError(f"Invalid video dimensions ({width}x{height}) for {video_path}")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(overlay_path), fourcc, fps, (width, height))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open VideoWriter for: {overlay_path}")

        while True:
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                break
            overlay = draw_court_overlay(frame_bgr, homography, pred=None, config=config)
            writer.write(overlay)
            written_frames += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    return written_frames


def process_court_video(
    video_path: Union[Path, str],
    checkpoint_path: Union[Path, str],
    config: CourtConfig,
    output_video_path: Optional[Union[Path, str]] = None,
) -> HomographyResult:
    """Calibrate a fixed-camera badminton video and export overlay, top-down warp, and `.npz`.

    Args:
        video_path: Path to input video (e.g. `data/videos/demo1.mp4`).
        checkpoint_path: Path to trained `.pt` checkpoint following `CheckpointPayload`.
        config: `CourtConfig` instance controlling paths, thresholds, and canvas size.
        output_video_path: Optional override path for the overlay `.mp4` video.

    Returns:
        Consensus `HomographyResult` estimated via `aggregate_video_homography`.
    """
    src_video = Path(video_path)
    ckpt_path = Path(checkpoint_path)
    if not src_video.is_file():
        raise FileNotFoundError(f"Input video not found: {src_video}")
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Model checkpoint not found: {ckpt_path}")

    config.ensure_output_dirs()
    stem = src_video.stem
    overlay_path = (
        Path(output_video_path)
        if output_video_path is not None
        else config.video_out_dir / f"{stem}_court_overlay.mp4"
    )
    out_dir = overlay_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    topdown_path = out_dir / f"{stem}_topdown.jpg"
    npz_path = out_dir / f"{stem}_homography.npz"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[CourtVideo] Loading model from {ckpt_path} on device={device}")
    model, _ = load_court_model(ckpt_path, config=config, device=device)

    cap = cv2.VideoCapture(str(src_video))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open input video: {src_video}")

    try:
        print(
            f"[CourtVideo] Sampling up to {config.video_calibration_frames} frames "
            f"from {src_video}..."
        )
        predictions, snapshot_frame = _collect_calibration_predictions(
            cap=cap,
            model=model,
            config=config,
            device=device,
        )
    finally:
        cap.release()

    if not predictions or snapshot_frame is None:
        raise RuntimeError(f"No readable frames found in video: {src_video}")

    homography = aggregate_video_homography(predictions, config=config)
    print(
        f"[CourtVideo] Consensus Homography | valid={homography.is_valid} "
        f"| inliers={homography.num_inliers}/{config.num_keypoints} "
        f"| reproj_error={homography.reproj_error_px:.2f}px "
        f"| sampled_frames={len(predictions)}"
    )

    _save_homography_npz(npz_path, homography)
    print(f"[CourtVideo] Saved homography matrices: {npz_path}")

    topdown_img = warp_court_topdown(
        snapshot_frame,
        homography,
        config=config,
        draw_lines=True,
    )
    if not cv2.imwrite(str(topdown_path), topdown_img):
        raise RuntimeError(f"Failed to save top-down snapshot: {topdown_path}")
    print(f"[CourtVideo] Saved top-down snapshot: {topdown_path}")

    written = _render_overlay_video(
        video_path=src_video,
        overlay_path=overlay_path,
        homography=homography,
        config=config,
    )
    print(f"[CourtVideo] Saved overlay video ({written} frames): {overlay_path}")

    return homography


def _parse_args() -> argparse.Namespace:
    default_cfg = get_default_config()
    parser = argparse.ArgumentParser(
        description="Detect badminton court keypoints and estimate stable Homography on a video."
    )
    parser.add_argument(
        "--video",
        type=str,
        default=str(default_cfg.default_video_path),
        help="Path to input video file (default: data/videos/demo1.mp4).",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(default_cfg.best_checkpoint_path),
        help="Path to trained court model checkpoint (.pt).",
    )
    parser.add_argument(
        "--output-video",
        type=str,
        default=None,
        help="Optional output path for the overlay video (.mp4).",
    )
    parser.add_argument(
        "--calibration-frames",
        type=int,
        default=None,
        help="Override number of frames sampled for consensus Homography.",
    )
    parser.add_argument(
        "--conf-threshold",
        type=float,
        default=None,
        help="Override keypoint confidence threshold in [0, 1].",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    config = get_default_config()
    if args.calibration_frames is not None:
        config.video_calibration_frames = int(args.calibration_frames)
    if args.conf_threshold is not None:
        config.conf_threshold = float(args.conf_threshold)

    process_court_video(
        video_path=args.video,
        checkpoint_path=args.checkpoint,
        config=config,
        output_video_path=args.output_video,
    )


if __name__ == "__main__":
    main()
