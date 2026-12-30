"""Player foot-point projection to BWF court coordinates, ROI filtering, CSV I/O, and overlays.

Implements the `CourtProjectionModuleSpec` contract defined in `configs/pipeline_config.py`:
- `load_homography_npz`: Load calibrated Homography matrices from `*_homography.npz`.
- `compute_bbox_foot_point`: Compute bottom-center foot point `((x1 + x2) / 2, y2)` from bbox.
- `project_and_filter_players`: Project player feet to metric BWF court coords (m), filter
  outside the extended court ROI, assign `"far"` / `"near"` half-court, and keep top-K per half.
- `write_tracks_csv` / `read_tracks_csv`: Standardized CSV I/O matching `PlayerTrackRow`.
- `draw_player_overlay`: Render court wireframe, player bboxes, foot markers, and metric labels.
- `draw_minicourt_players`: Render 2D top-down BWF court canvas with players and optional trails.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import cv2
import numpy as np

from configs.court_config import (
    CourtConfig,
    HomographyResult,
    NUM_KEYPOINTS,
    OUTER_CORNERS_METERS,
    get_default_config,
    meters_to_topdown_px,
)
from configs.pipeline_config import (
    PLAYER_TRACKS_CSV_COLUMNS,
    PlayerConfig,
    PlayerTrackRow,
    RawPlayerDetection,
    VALID_PLAYER_SIDES,
    get_default_player_config,
)
from src.court.homography import (
    court_points_to_image,
    draw_court_overlay,
    draw_topdown_court_lines,
    image_points_to_court,
)

# High-contrast BGR colors per court half
_SIDE_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "far": (255, 190, 0),    # Bright cyan-blue
    "near": (0, 140, 255),   # Bright orange
}
_DEFAULT_SIDE_COLOR_BGR: Tuple[int, int, int] = (200, 200, 200)
_COURT_MAT_BG_BGR: Tuple[int, int, int] = (82, 128, 58)


def _extract_valid_matrix(
    arr: Optional[np.ndarray],
    expected_shape: Tuple[int, ...],
    dtype: np.dtype,
) -> Optional[np.ndarray]:
    """Return a finite array of `expected_shape` cast to `dtype`, or None if invalid."""
    if arr is None:
        return None
    out = np.asarray(arr, dtype=dtype)
    if out.shape != expected_shape or not np.all(np.isfinite(out)):
        return None
    return out


def load_homography_npz(npz_path: Union[Path, str]) -> HomographyResult:
    """Load calibrated Homography matrices from a `*_homography.npz` archive.

    Expects the Phase 1 contract keys saved by `scripts/run_court_video.py`:
    `H_img_to_court`, `H_court_to_img`, `corners_img`, `reproj_error_px`, `num_inliers`.

    Args:
        npz_path: Path to the `.npz` file.

    Returns:
        Reconstructed `HomographyResult`.
    """
    path = Path(npz_path)
    if not path.is_file():
        raise FileNotFoundError(f"Homography archive not found: {path}")

    with np.load(str(path), allow_pickle=False) as data:
        keys = set(data.files)
        if "H_img_to_court" not in keys and "H_court_to_img" not in keys:
            raise KeyError(
                f"Homography archive {path} is missing 'H_img_to_court' and 'H_court_to_img'. "
                f"Found keys: {sorted(keys)}"
            )

        H_img_to_court = _extract_valid_matrix(
            data["H_img_to_court"] if "H_img_to_court" in keys else None,
            (3, 3),
            np.float64,
        )
        H_court_to_img = _extract_valid_matrix(
            data["H_court_to_img"] if "H_court_to_img" in keys else None,
            (3, 3),
            np.float64,
        )

        # Recover inverse matrix if only one direction is valid
        if H_img_to_court is not None and H_court_to_img is None:
            try:
                inv = np.linalg.inv(H_img_to_court)
                if np.all(np.isfinite(inv)):
                    if abs(inv[2, 2]) > 1e-12:
                        inv = inv / inv[2, 2]
                    H_court_to_img = inv
            except np.linalg.LinAlgError:
                H_court_to_img = None
        elif H_court_to_img is not None and H_img_to_court is None:
            try:
                inv = np.linalg.inv(H_court_to_img)
                if np.all(np.isfinite(inv)):
                    if abs(inv[2, 2]) > 1e-12:
                        inv = inv / inv[2, 2]
                    H_img_to_court = inv
            except np.linalg.LinAlgError:
                H_img_to_court = None

        corners_img = _extract_valid_matrix(
            data["corners_img"] if "corners_img" in keys else None,
            (4, 2),
            np.float32,
        )
        if corners_img is None and H_court_to_img is not None:
            projected = court_points_to_image(OUTER_CORNERS_METERS, H_court_to_img)
            corners_img = _extract_valid_matrix(projected, (4, 2), np.float32)

        num_inliers = int(data["num_inliers"].item()) if "num_inliers" in keys else 0
        reproj_error_px = (
            float(data["reproj_error_px"].item())
            if "reproj_error_px" in keys
            else float("inf")
        )

        if "inlier_mask" in keys:
            raw_mask = np.asarray(data["inlier_mask"], dtype=bool)
            inlier_mask = (
                raw_mask
                if raw_mask.shape == (NUM_KEYPOINTS,)
                else np.zeros((NUM_KEYPOINTS,), dtype=bool)
            )
        else:
            inlier_mask = np.zeros((NUM_KEYPOINTS,), dtype=bool)

        is_valid = (
            H_img_to_court is not None
            and H_court_to_img is not None
            and corners_img is not None
            and np.isfinite(reproj_error_px)
            and num_inliers >= 4
        )
        if "is_valid" in keys:
            is_valid = bool(data["is_valid"].item()) and is_valid

    return HomographyResult(
        H_img_to_court=H_img_to_court,
        H_court_to_img=H_court_to_img,
        inlier_mask=inlier_mask,
        num_inliers=num_inliers,
        reproj_error_px=reproj_error_px,
        corners_img=corners_img,
        is_valid=is_valid,
    )


def compute_bbox_foot_point(
    box: Tuple[float, float, float, float],
) -> Tuple[float, float]:
    """Compute bottom-center foot coordinates `((x1 + x2) / 2, y2)` from a bounding box."""
    x1, _, x2, y2 = box
    return ((float(x1) + float(x2)) * 0.5, float(y2))


def project_and_filter_players(
    detections: List[RawPlayerDetection],
    H_img_to_court: np.ndarray,
    frame_idx: int,
    time_sec: float,
    config: Optional[PlayerConfig] = None,
) -> List[PlayerTrackRow]:
    """Project player foot points to BWF court meters, filter by ROI, and keep top-K per half.

    Args:
        detections: Raw player detections in original frame pixel coordinates.
        H_img_to_court: `(3, 3)` Homography mapping image pixels -> court meters `(x_m, y_m)`.
        frame_idx: Zero-based video frame index.
        time_sec: Frame timestamp in seconds.
        config: Optional `PlayerConfig` (defaults to `get_default_player_config()`).

    Returns:
        List of `PlayerTrackRow` ordered by `["far", "near"]`, each side sorted by
        descending detection confidence and capped at `config.max_players_per_half`.
    """
    cfg = config if config is not None else get_default_player_config()
    if not detections or H_img_to_court is None:
        return []

    H_arr = np.asarray(H_img_to_court, dtype=np.float64)
    if H_arr.shape != (3, 3) or not np.all(np.isfinite(H_arr)):
        return []

    foot_points: List[Tuple[float, float]] = []
    for det in detections:
        if det.foot_xy is not None and len(det.foot_xy) == 2:
            fx, fy = float(det.foot_xy[0]), float(det.foot_xy[1])
            if np.isfinite(fx) and np.isfinite(fy):
                foot_points.append((fx, fy))
                continue
        foot_points.append(compute_bbox_foot_point(det.box))

    points_xy = np.asarray(foot_points, dtype=np.float64)
    court_pts = image_points_to_court(points_xy, H_arr)

    x_min, x_max = cfg.valid_x_range_m
    y_min, y_max = cfg.valid_y_range_m
    net_y = float(cfg.net_y_m)
    max_per_half = max(0, int(cfg.max_players_per_half))

    buckets: Dict[str, List[PlayerTrackRow]] = {side: [] for side in VALID_PLAYER_SIDES}

    for det, (foot_x, foot_y), (court_x, court_y) in zip(detections, foot_points, court_pts):
        cx = float(court_x)
        cy = float(court_y)
        if not (np.isfinite(cx) and np.isfinite(cy)):
            continue
        if not (x_min <= cx <= x_max and y_min <= cy <= y_max):
            continue

        side = "far" if cy < net_y else "near"
        x1, y1, x2, y2 = det.box
        buckets[side].append(
            PlayerTrackRow(
                frame_idx=int(frame_idx),
                time_sec=float(time_sec),
                player_side=side,
                score=float(det.score),
                x1=float(x1),
                y1=float(y1),
                x2=float(x2),
                y2=float(y2),
                foot_x_px=float(foot_x),
                foot_y_px=float(foot_y),
                court_x_m=cx,
                court_y_m=cy,
            )
        )

    selected: List[PlayerTrackRow] = []
    for side in VALID_PLAYER_SIDES:
        side_rows = sorted(buckets[side], key=lambda r: r.score, reverse=True)
        selected.extend(side_rows[:max_per_half])

    return selected


def write_tracks_csv(
    rows: List[PlayerTrackRow],
    csv_path: Union[Path, str],
) -> Path:
    """Write projected player track rows to CSV using `PLAYER_TRACKS_CSV_COLUMNS`."""
    out_path = Path(csv_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(PLAYER_TRACKS_CSV_COLUMNS)
        for row in rows:
            writer.writerow(row.to_csv_row())

    return out_path


def read_tracks_csv(csv_path: Union[Path, str]) -> List[PlayerTrackRow]:
    """Read player track rows from a CSV file into a list of `PlayerTrackRow`."""
    in_path = Path(csv_path)
    if not in_path.is_file():
        raise FileNotFoundError(f"Player tracks CSV not found: {in_path}")

    with in_path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return []
        missing = [col for col in PLAYER_TRACKS_CSV_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"CSV {in_path} is missing required PlayerTrackRow columns: {missing}"
            )
        return [PlayerTrackRow.from_csv_row(row) for row in reader]


def _safe_int_pt(x: float, y: float, limit: int = 100000) -> Optional[Tuple[int, int]]:
    """Safely convert float `(x, y)` to an integer tuple for OpenCV drawing."""
    if not (np.isfinite(x) and np.isfinite(y)):
        return None
    if abs(x) > limit or abs(y) > limit:
        return None
    return (int(round(x)), int(round(y)))


def draw_player_overlay(
    frame_bgr: np.ndarray,
    rows: List[PlayerTrackRow],
    homography: Optional[HomographyResult] = None,
    config: Optional[PlayerConfig] = None,
) -> np.ndarray:
    """Draw optional court wireframe, player bboxes, foot markers, and metric coordinates.

    Args:
        frame_bgr: Input OpenCV BGR uint8 image `(H, W, 3)`.
        rows: Tracked player observations for the current frame.
        homography: Optional `HomographyResult` to overlay the BWF court wireframe first.
        config: Optional `PlayerConfig` (kept for contract parity).

    Returns:
        Annotated copy of `frame_bgr`.
    """
    _ = config
    if homography is not None:
        vis = draw_court_overlay(frame_bgr, homography, pred=None)
    else:
        vis = frame_bgr.copy()

    img_h, img_w = vis.shape[:2]

    for row in rows:
        color = _SIDE_COLORS_BGR.get(row.player_side, _DEFAULT_SIDE_COLOR_BGR)
        p1 = _safe_int_pt(row.x1, row.y1)
        p2 = _safe_int_pt(row.x2, row.y2)
        if p1 is not None and p2 is not None:
            cv2.rectangle(vis, p1, p2, color, 2, lineType=cv2.LINE_AA)

            label = (
                f"{row.player_side.upper()} {row.score:.2f} "
                f"({row.court_x_m:.2f}, {row.court_y_m:.2f})m"
            )
            font = cv2.FONT_HERSHEY_SIMPLEX
            font_scale = 0.5
            thickness = 1
            (text_w, text_h), baseline = cv2.getTextSize(label, font, font_scale, thickness)

            lx = max(0, min(p1[0], img_w - text_w - 6))
            ly = p1[1] - 6
            if ly - text_h - 4 < 0:
                ly = min(img_h - baseline - 2, p2[1] + text_h + 6)

            bg_tl = (lx, max(0, ly - text_h - 4))
            bg_br = (min(img_w - 1, lx + text_w + 6), min(img_h - 1, ly + baseline + 2))
            cv2.rectangle(vis, bg_tl, bg_br, (20, 20, 20), -1)
            cv2.putText(
                vis,
                label,
                (lx + 3, ly),
                font,
                font_scale,
                color,
                thickness,
                lineType=cv2.LINE_AA,
            )

        foot_pt = _safe_int_pt(row.foot_x_px, row.foot_y_px)
        if foot_pt is not None:
            cv2.circle(vis, foot_pt, 6, (255, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(vis, foot_pt, 4, color, -1, lineType=cv2.LINE_AA)

    return vis


def draw_minicourt_players(
    rows: List[PlayerTrackRow],
    court_config: Optional[CourtConfig] = None,
    trail_rows: Optional[List[PlayerTrackRow]] = None,
) -> np.ndarray:
    """Render a 2D top-down BWF court canvas showing current players and optional trails.

    Args:
        rows: Current-frame player observations in court meters.
        court_config: Optional `CourtConfig` controlling canvas scale and padding.
        trail_rows: Optional recent historical `PlayerTrackRow` observations to draw as trails.

    Returns:
        Top-down BGR uint8 image of shape `(canvas_h, canvas_w, 3)`.
    """
    cfg = court_config if court_config is not None else get_default_config()
    canvas_w, canvas_h = cfg.topdown_canvas_size

    canvas = np.full((canvas_h, canvas_w, 3), _COURT_MAT_BG_BGR, dtype=np.uint8)
    canvas = draw_topdown_court_lines(
        canvas,
        config=cfg,
        line_color=(255, 255, 255),
        net_color=(0, 235, 255),
    )

    # Draw recent movement trails grouped by side
    if trail_rows:
        for side in VALID_PLAYER_SIDES:
            side_trail = [r for r in trail_rows if r.player_side == side]
            if not side_trail:
                continue
            side_trail.sort(key=lambda r: (r.frame_idx, r.time_sec))
            pts_m = np.array(
                [[r.court_x_m, r.court_y_m] for r in side_trail],
                dtype=np.float32,
            )
            pts_px = meters_to_topdown_px(pts_m, cfg)
            base_color = _SIDE_COLORS_BGR.get(side, _DEFAULT_SIDE_COLOR_BGR)

            valid_pts: List[Tuple[int, int]] = []
            for pt in pts_px:
                ipt = _safe_int_pt(float(pt[0]), float(pt[1]))
                if ipt is not None:
                    valid_pts.append(ipt)

            n_pts = len(valid_pts)
            for idx in range(1, n_pts):
                alpha = 0.25 + 0.75 * (idx / max(1, n_pts - 1))
                seg_color = tuple(
                    int(round(_COURT_MAT_BG_BGR[c] * (1.0 - alpha) + base_color[c] * alpha))
                    for c in range(3)
                )
                cv2.line(
                    canvas,
                    valid_pts[idx - 1],
                    valid_pts[idx],
                    seg_color,
                    2,
                    lineType=cv2.LINE_AA,
                )

    # Draw current player positions
    for row in rows:
        color = _SIDE_COLORS_BGR.get(row.player_side, _DEFAULT_SIDE_COLOR_BGR)
        pt_px = meters_to_topdown_px(
            np.array([[row.court_x_m, row.court_y_m]], dtype=np.float32),
            cfg,
        )[0]
        ipt = _safe_int_pt(float(pt_px[0]), float(pt_px[1]))
        if ipt is None:
            continue

        cv2.circle(canvas, ipt, 9, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, ipt, 7, color, -1, lineType=cv2.LINE_AA)

        tag = f"{row.player_side.upper()} ({row.court_x_m:.1f},{row.court_y_m:.1f})"
        tx = max(4, min(ipt[0] + 10, canvas_w - 135))
        ty = max(16, min(ipt[1] + 4, canvas_h - 6))
        cv2.putText(
            canvas,
            tag,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (0, 0, 0),
            2,
            lineType=cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            tag,
            (tx, ty),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (255, 255, 255),
            1,
            lineType=cv2.LINE_AA,
        )

    # Subtle header
    cv2.putText(
        canvas,
        "Top-Down Court (m)",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (0, 0, 0),
        2,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        canvas,
        "Top-Down Court (m)",
        (10, 20),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (255, 255, 255),
        1,
        lineType=cv2.LINE_AA,
    )

    return canvas
