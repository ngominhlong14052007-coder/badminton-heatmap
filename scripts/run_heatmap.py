"""CLI runner for Phase 3: 10-minute activity heatmap, statistics, and optional realtime demo video.

Reads projected player tracks CSV produced by Phase 2, filters jump outliers and smooths
trajectories within the requested window (default: 10 minutes / 600s), exports:
    - heatmap_combined.png
    - heatmap_near.png
    - heatmap_far.png
    - heatmap_report_panel.png
    - stats_summary.json
and optionally composes a 1280x720 split-screen realtime dashboard demo video (< 2 min)
when `--export-realtime-video` (with `--overlay-video`) is provided:
    - Left pane:  Input/overlay video with court-view status badge (and bbox/foot markers
                  when input is a raw video).
    - Right pane: Dark GUI dashboard with BWF 2D cumulative heatmap, live FAR/NEAR
                  player positions, timeline bar (MM:SS / MM:SS), and realtime metrics
                  (Distance, Avg Speed, Samples).

Usage:
    python -m scripts.run_heatmap --tracks-csv outputs/player/tracks/demo1_player_tracks.csv \
        --start-sec 0 --duration-sec 600 --out-dir outputs/heatmap \
        --overlay-video outputs/player/videos/demo1_player_overlay.mp4 \
        --export-realtime-video
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

# Ensure project root is importable when invoked as `python scripts/run_heatmap.py`.
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from configs.pipeline_config import (
    FilteredTracks,
    HeatmapConfig,
    PlayerTrackRow,
    VALID_PLAYER_SIDES,
    get_default_heatmap_config,
)
from src.heatmap.filter import (
    compute_activity_stats,
    filter_and_smooth_tracks,
    save_stats_json,
)
from src.heatmap.generator import (
    _draw_court_base,
    _overlay_density,
    save_heatmap_outputs,
)
from src.player.court_projection import read_tracks_csv

# Dashboard palette (BGR)
_BG_DARK = (26, 22, 18)
_CARD_BG = (38, 33, 28)
_CARD_BORDER = (66, 58, 50)
_TEXT_PRIMARY = (242, 244, 246)
_TEXT_MUTED = (165, 172, 180)
_ACCENT_FAR = (255, 195, 40)      # Bright cyan-blue
_ACCENT_NEAR = (40, 145, 255)     # Bright orange
_BADGE_VALID_BG = (52, 145, 62)   # Green
_BADGE_PAUSED_BG = (52, 56, 200)  # Red
_BAR_TRACK = (58, 52, 46)
_BAR_FILL = (240, 180, 50)

_DASH_W = 1280
_DASH_H = 720
_LEFT_W = 780
_DIVIDER_W = 2
_RIGHT_W = _DASH_W - _LEFT_W - _DIVIDER_W  # 498 px


def _format_mmss(seconds: float) -> str:
    """Format non-negative seconds as `MM:SS`."""
    total = max(0, int(round(seconds)))
    mins, secs = divmod(total, 60)
    return f"{mins:02d}:{secs:02d}"


def _normalize_hist_to_density(hist: np.ndarray, config: HeatmapConfig) -> np.ndarray:
    """Apply Gaussian smoothing and robust percentile normalization to a raw 2D histogram."""
    if hist.size == 0 or float(hist.max()) <= 0.0:
        return np.zeros_like(hist, dtype=np.float32)

    sigma_cells = float(config.gaussian_sigma_cells)
    if sigma_cells > 0.0:
        density = gaussian_filter(hist, sigma=sigma_cells, mode="constant", cval=0.0).astype(
            np.float32
        )
    else:
        density = hist.astype(np.float32, copy=False)

    positive = density[density > 0.0]
    if positive.size == 0:
        return np.zeros_like(hist, dtype=np.float32)

    pct = float(np.clip(config.density_clip_percentile, 0.0, 100.0))
    scale = float(np.percentile(positive, pct))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = float(positive.max())
    if scale <= 0.0:
        return np.zeros_like(hist, dtype=np.float32)

    return np.clip(density / scale, 0.0, 1.0).astype(np.float32)


def _resize_to_height(image: np.ndarray, target_h: int) -> np.ndarray:
    """Resize BGR image to `target_h` preserving aspect ratio."""
    h, w = image.shape[:2]
    if h == target_h:
        return image
    scale = float(target_h) / float(max(h, 1))
    new_w = max(2, int(round(w * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    return cv2.resize(image, (new_w, target_h), interpolation=interp)


def _ensure_even_size(frame: np.ndarray) -> np.ndarray:
    """Pad right/bottom by 1 px if odd so H.264/MP4 encoders always accept the frame."""
    h, w = frame.shape[:2]
    pad_b = h % 2
    pad_r = w % 2
    if pad_b == 0 and pad_r == 0:
        return frame
    return cv2.copyMakeBorder(frame, 0, pad_b, 0, pad_r, cv2.BORDER_REPLICATE)


def _fit_frame_letterbox(
    frame_bgr: np.ndarray,
    box_w: int,
    box_h: int,
    bg_color: Tuple[int, int, int] = _BG_DARK,
) -> Tuple[np.ndarray, float, int, int]:
    """Fit `frame_bgr` inside `(box_w, box_h)` preserving aspect ratio.

    Returns `(canvas, scale, offset_x, offset_y)` so overlays can map original pixels.
    """
    h, w = frame_bgr.shape[:2]
    scale = min(float(box_w) / float(max(w, 1)), float(box_h) / float(max(h, 1)))
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame_bgr, (new_w, new_h), interpolation=interp)

    canvas = np.full((box_h, box_w, 3), bg_color, dtype=np.uint8)
    ox = (box_w - new_w) // 2
    oy = (box_h - new_h) // 2
    canvas[oy : oy + new_h, ox : ox + new_w] = resized
    return canvas, scale, ox, oy


def _draw_rounded_rect(
    img: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    color: Tuple[int, int, int],
    thickness: int = -1,
    radius: int = 8,
) -> None:
    """Draw a filled or outlined rounded rectangle in pure OpenCV."""
    r = max(0, min(radius, (x1 - x0) // 2, (y1 - y0) // 2))
    if r == 0:
        cv2.rectangle(img, (x0, y0), (x1, y1), color, thickness, lineType=cv2.LINE_AA)
        return
    if thickness < 0:
        cv2.rectangle(img, (x0 + r, y0), (x1 - r, y1), color, -1)
        cv2.rectangle(img, (x0, y0 + r), (x1, y1 - r), color, -1)
        for cx, cy in ((x0 + r, y0 + r), (x1 - r, y0 + r), (x0 + r, y1 - r), (x1 - r, y1 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, lineType=cv2.LINE_AA)
    else:
        cv2.line(img, (x0 + r, y0), (x1 - r, y0), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x0 + r, y1), (x1 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x0, y0 + r), (x0, y1 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y0 + r), (x1, y1 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x0 + r, y0 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 - r, y0 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x0 + r, y1 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 - r, y1 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


def _draw_status_badge(canvas: np.ndarray, is_valid_view: bool, elapsed_sec: float) -> None:
    """Draw a top-left court-view status pill on the video pane."""
    label = "VALID COURT VIEW" if is_valid_view else "CUT / PAUSED"
    bg_color = _BADGE_VALID_BG if is_valid_view else _BADGE_PAUSED_BG
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.56
    thickness = 2
    (tw, th), _ = cv2.getTextSize(label, font, font_scale, thickness)

    x0, y0 = 16, 16
    x1 = x0 + tw + 36
    y1 = y0 + th + 16
    _draw_rounded_rect(canvas, x0, y0, x1, y1, bg_color, thickness=-1, radius=8)
    cv2.circle(canvas, (x0 + 14, (y0 + y1) // 2), 5, (255, 255, 255), -1, lineType=cv2.LINE_AA)
    cv2.putText(
        canvas, label, (x0 + 26, y1 - 8), font, font_scale, (255, 255, 255), thickness, cv2.LINE_AA
    )

    # Small timestamp pill at top-right of left pane
    ts_label = f"t = {_format_mmss(elapsed_sec)}"
    (stw, sth), _ = cv2.getTextSize(ts_label, font, 0.5, 1)
    tx1 = canvas.shape[1] - 16
    tx0 = tx1 - stw - 20
    _draw_rounded_rect(canvas, tx0, y0, tx1, y0 + sth + 16, (20, 20, 20), thickness=-1, radius=6)
    cv2.putText(
        canvas, ts_label, (tx0 + 10, y0 + sth + 8), font, 0.5, _TEXT_PRIMARY, 1, cv2.LINE_AA
    )


def _draw_track_boxes_on_left(
    canvas: np.ndarray,
    active_rows: List[PlayerTrackRow],
    scale: float,
    ox: int,
    oy: int,
) -> None:
    """Draw bbox and foot markers on raw input videos when not already overlaid."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    for row in active_rows:
        color = _ACCENT_FAR if row.player_side == "far" else _ACCENT_NEAR
        x1 = int(round(row.x1 * scale)) + ox
        y1 = int(round(row.y1 * scale)) + oy
        x2 = int(round(row.x2 * scale)) + ox
        y2 = int(round(row.y2 * scale)) + oy
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

        fx = int(round(row.foot_x_px * scale)) + ox
        fy = int(round(row.foot_y_px * scale)) + oy
        cv2.circle(canvas, (fx, fy), 6, (255, 255, 255), -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, (fx, fy), 4, color, -1, lineType=cv2.LINE_AA)

        tag = f"{row.player_side.upper()} ({row.court_x_m:.1f},{row.court_y_m:.1f}m)"
        cv2.putText(canvas, tag, (x1, max(18, y1 - 6)), font, 0.45, color, 1, cv2.LINE_AA)


def _meters_to_rect_px(
    x_m: float, y_m: float, rect_w: int, rect_h: int, config: HeatmapConfig
) -> Tuple[int, int]:
    """Map court coordinates `(x_m, y_m)` into a resized court heatmap rectangle."""
    x_min, x_max = config.x_bounds_m
    y_min, y_max = config.y_bounds_m
    px = int(round((x_m - x_min) / max(x_max - x_min, 1e-6) * (rect_w - 1)))
    py = int(round((y_m - y_min) / max(y_max - y_min, 1e-6) * (rect_h - 1)))
    return (max(0, min(rect_w - 1, px)), max(0, min(rect_h - 1, py)))


def _draw_metric_card(
    panel: np.ndarray,
    x0: int,
    y0: int,
    x1: int,
    y1: int,
    title: str,
    accent: Tuple[int, int, int],
    distance_m: float,
    avg_speed_mps: float,
    samples: int,
) -> None:
    """Draw a compact dark KPI card for a single player side."""
    _draw_rounded_rect(panel, x0, y0, x1, y1, _CARD_BG, thickness=-1, radius=8)
    _draw_rounded_rect(panel, x0, y0, x1, y1, _CARD_BORDER, thickness=1, radius=8)
    # Left accent bar
    cv2.rectangle(panel, (x0 + 2, y0 + 10), (x0 + 6, y1 - 10), accent, -1)

    font = cv2.FONT_HERSHEY_SIMPLEX
    lx = x0 + 14
    cv2.putText(panel, title, (lx, y0 + 24), font, 0.50, accent, 1, cv2.LINE_AA)
    cv2.putText(panel, "Distance", (lx, y0 + 49), font, 0.38, _TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(
        panel, f"{distance_m:6.1f} m", (lx, y0 + 69), font, 0.56, _TEXT_PRIMARY, 1, cv2.LINE_AA
    )
    cv2.putText(panel, "Avg Speed", (lx, y0 + 93), font, 0.38, _TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(
        panel, f"{avg_speed_mps:5.2f} m/s", (lx, y0 + 113), font, 0.54, _TEXT_PRIMARY, 1, cv2.LINE_AA
    )
    cv2.putText(panel, "Samples", (lx, y0 + 137), font, 0.38, _TEXT_MUTED, 1, cv2.LINE_AA)
    cv2.putText(
        panel, f"{samples:,}", (lx, y0 + 157), font, 0.54, _TEXT_PRIMARY, 1, cv2.LINE_AA
    )


def render_realtime_dashboard_video(
    overlay_video_path: Path,
    filtered: FilteredTracks,
    out_video_path: Path,
    config: HeatmapConfig,
    max_clip_sec: Optional[float] = None,
) -> Path:
    """Compose a 1280x720 split-screen realtime heatmap dashboard demo video (< 2 min).

    Left pane (780x720):  Input/overlay video with court-view status badge (and bbox/foot
                          markers drawn automatically if the input filename is not `*_overlay`).
    Right pane (498x720): Dark GUI dashboard reusing BWF court drawing from `generator.py`
                          with incremental `gaussian_filter` density updates on the small
                          grid, live FAR/NEAR markers, KPI cards, and timeline bar.
    """
    if not overlay_video_path.is_file():
        raise FileNotFoundError(f"Overlay/input video not found: {overlay_video_path}")

    cap = cv2.VideoCapture(str(overlay_video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video: {overlay_video_path}")

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    if not np.isfinite(src_fps) or src_fps <= 0.0:
        src_fps = 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

    if src_w <= 0 or src_h <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video dimensions ({src_w}x{src_h}) for {overlay_video_path}")

    # Strictly < 2 minutes (120s) for demo submission.
    requested_cap = float(config.demo_clip_max_sec if max_clip_sec is None else max_clip_sec)
    clip_max_sec = min(requested_cap, float(config.duration_sec), 119.0)
    start_sec = max(0.0, float(config.start_sec))
    out_fps = max(1.0, min(float(config.demo_clip_fps), src_fps))

    if total_frames > 0:
        video_duration_sec = total_frames / src_fps
        if start_sec >= video_duration_sec:
            print(
                f"[WARNING] Video ({video_duration_sec:.1f}s) is shorter than "
                f"--start-sec ({start_sec:.1f}s); starting demo clip from 0.0s."
            )
            start_sec = 0.0
        clip_duration_sec = min(clip_max_sec, max(0.0, video_duration_sec - start_sec))
    else:
        clip_duration_sec = clip_max_sec

    start_frame = int(round(start_sec * src_fps))
    end_frame = int(round((start_sec + clip_duration_sec) * src_fps))
    if total_frames > 0:
        end_frame = min(end_frame, total_frames)

    is_already_overlaid = overlay_video_path.stem.lower().endswith("_overlay")

    # Sort filtered tracks chronologically for O(1) incremental accumulation.
    tracks: List[PlayerTrackRow] = sorted(
        filtered.rows, key=lambda r: (r.time_sec, r.frame_idx, r.player_side)
    )
    track_idx = 0
    num_tracks = len(tracks)

    grid_h, grid_w = config.grid_shape
    x_min, x_max = config.x_bounds_m
    y_min, y_max = config.y_bounds_m
    x_span = max(x_max - x_min, 1e-6)
    y_span = max(y_max - y_min, 1e-6)
    hist = np.zeros((grid_h, grid_w), dtype=np.float32)

    # Pre-render the regulation BWF court canvas ONCE and resize to dashboard slot.
    court_slot_h = 520
    full_court_base = _draw_court_base(config)
    aspect = float(full_court_base.shape[1]) / float(max(full_court_base.shape[0], 1))
    court_slot_w = int(round(court_slot_h * aspect))
    court_base_small = cv2.resize(
        full_court_base, (court_slot_w, court_slot_h), interpolation=cv2.INTER_AREA
    )
    court_x0 = 18
    court_y0 = 76
    card_x0 = court_x0 + court_slot_w + 14
    card_x1 = _RIGHT_W - 18

    # Pre-build static background header for the right panel.
    static_right = np.full((_DASH_H, _RIGHT_W, 3), _BG_DARK, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(
        static_right, "REALTIME HEATMAP DASHBOARD", (18, 34), font, 0.66, _TEXT_PRIMARY, 2, cv2.LINE_AA
    )
    cv2.putText(
        static_right,
        "BWF Court 6.10m x 13.40m  |  Cumulative Density",
        (18, 56),
        font,
        0.42,
        _TEXT_MUTED,
        1,
        cv2.LINE_AA,
    )
    cv2.line(static_right, (18, 66), (_RIGHT_W - 18, 66), _CARD_BORDER, 1)

    # Timeline footer box outline
    bar_x0, bar_x1 = 18, _RIGHT_W - 18
    bar_y0, bar_y1 = _DASH_H - 54, _DASH_H - 38
    cv2.line(static_right, (18, _DASH_H - 96), (_RIGHT_W - 18, _DASH_H - 96), _CARD_BORDER, 1)

    divider = np.full((_DASH_H, _DIVIDER_W, 3), _CARD_BORDER, dtype=np.uint8)

    # Incremental per-side running stats
    side_last: Dict[str, Optional[PlayerTrackRow]] = {"far": None, "near": None}
    side_dist: Dict[str, float] = {"far": 0.0, "near": 0.0}
    side_dt: Dict[str, float] = {"far": 0.0, "near": 0.0}
    side_samples: Dict[str, int] = {"far": 0, "near": 0}
    max_dt_check = float(config.max_dt_for_speed_check_sec)
    last_any_time: Optional[float] = None

    cached_court_hm: Optional[np.ndarray] = None
    dirty_hist = True
    written_frames = 0
    next_emit_time = start_sec
    emit_dt = 1.0 / out_fps

    out_video_path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_video_path), fourcc, out_fps, (_DASH_W, _DASH_H))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to initialize VideoWriter for {out_video_path}")

    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    frame_idx = start_frame
    target_timeline_sec = max(float(config.duration_sec), 1.0)
    try:
        while frame_idx < end_frame:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            cur_time = frame_idx / src_fps
            frame_idx += 1

            # Accumulate new observations up to cur_time
            while track_idx < num_tracks and tracks[track_idx].time_sec <= cur_time:
                row = tracks[track_idx]
                track_idx += 1
                if not (math.isfinite(row.court_x_m) and math.isfinite(row.court_y_m)):
                    continue

                gx = int((row.court_x_m - x_min) / x_span * grid_w)
                gy = int((row.court_y_m - y_min) / y_span * grid_h)
                if 0 <= gx < grid_w and 0 <= gy < grid_h:
                    hist[gy, gx] += 1.0
                    dirty_hist = True

                side = row.player_side
                if side in side_last:
                    prev = side_last[side]
                    if prev is not None:
                        dt = row.time_sec - prev.time_sec
                        if 0.0 < dt <= max_dt_check:
                            side_dist[side] += math.hypot(
                                row.court_x_m - prev.court_x_m,
                                row.court_y_m - prev.court_y_m,
                            )
                            side_dt[side] += dt
                    side_last[side] = row
                    side_samples[side] += 1
                last_any_time = row.time_sec

            if cur_time + 1e-6 < next_emit_time:
                continue
            next_emit_time += emit_dt

            elapsed_sec = max(0.0, cur_time - start_sec)
            is_valid_view = (
                last_any_time is not None and (cur_time - last_any_time) <= max_dt_check
            )

            # ---- LEFT PANE ----
            left_pane, scale, ox, oy = _fit_frame_letterbox(frame_bgr, _LEFT_W, _DASH_H)
            if not is_already_overlaid and is_valid_view:
                active = [
                    r
                    for r in (side_last["far"], side_last["near"])
                    if r is not None and (cur_time - r.time_sec) <= 0.35
                ]
                _draw_track_boxes_on_left(left_pane, active, scale, ox, oy)
            _draw_status_badge(left_pane, is_valid_view, elapsed_sec)

            # ---- RIGHT PANE ----
            if dirty_hist or cached_court_hm is None:
                density = _normalize_hist_to_density(hist, config)
                cached_court_hm = _overlay_density(court_base_small, density, config)
                dirty_hist = False

            right_pane = static_right.copy()
            court_view = cached_court_hm.copy()

            # Draw live current positions for FAR & NEAR players on the court
            for side, color in (("far", _ACCENT_FAR), ("near", _ACCENT_NEAR)):
                r = side_last[side]
                if r is None:
                    continue
                px, py = _meters_to_rect_px(
                    r.court_x_m, r.court_y_m, court_slot_w, court_slot_h, config
                )
                cv2.circle(court_view, (px, py), 9, (255, 255, 255), -1, lineType=cv2.LINE_AA)
                cv2.circle(court_view, (px, py), 7, color, -1, lineType=cv2.LINE_AA)
                tag_x = min(max(4, px + 10), court_slot_w - 42)
                tag_y = max(14, min(court_slot_h - 6, py + 4))
                cv2.putText(
                    court_view, side.upper(), (tag_x, tag_y), font, 0.38, (0, 0, 0), 2, cv2.LINE_AA
                )
                cv2.putText(
                    court_view, side.upper(), (tag_x, tag_y), font, 0.38, (255, 255, 255), 1, cv2.LINE_AA
                )

            right_pane[court_y0 : court_y0 + court_slot_h, court_x0 : court_x0 + court_slot_w] = court_view
            cv2.rectangle(
                right_pane,
                (court_x0, court_y0),
                (court_x0 + court_slot_w, court_y0 + court_slot_h),
                _CARD_BORDER,
                1,
            )

            # KPI Cards
            far_spd = (side_dist["far"] / side_dt["far"]) if side_dt["far"] > 0 else 0.0
            near_spd = (side_dist["near"] / side_dt["near"]) if side_dt["near"] > 0 else 0.0
            _draw_metric_card(
                right_pane, card_x0, 76, card_x1, 248,
                "FAR PLAYER", _ACCENT_FAR, side_dist["far"], far_spd, side_samples["far"],
            )
            _draw_metric_card(
                right_pane, card_x0, 264, card_x1, 436,
                "NEAR PLAYER", _ACCENT_NEAR, side_dist["near"], near_spd, side_samples["near"],
            )

            # Compact Summary Card
            _draw_rounded_rect(right_pane, card_x0, 452, card_x1, 596, _CARD_BG, -1, 8)
            _draw_rounded_rect(right_pane, card_x0, 452, card_x1, 596, _CARD_BORDER, 1, 8)
            lx = card_x0 + 14
            cv2.putText(right_pane, "WINDOW SUMMARY", (lx, 476), font, 0.46, _TEXT_PRIMARY, 1, cv2.LINE_AA)
            cv2.putText(right_pane, "Total Samples", (lx, 502), font, 0.38, _TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.putText(
                right_pane, f"{track_idx:,}", (lx, 522), font, 0.54, _TEXT_PRIMARY, 1, cv2.LINE_AA
            )
            cv2.putText(right_pane, "Filtered Outliers", (lx, 548), font, 0.38, _TEXT_MUTED, 1, cv2.LINE_AA)
            cv2.putText(
                right_pane,
                f"{filtered.num_removed_outliers:,}",
                (lx, 568),
                font,
                0.52,
                _ACCENT_NEAR if filtered.num_removed_outliers > 0 else _TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )

            # Timeline progress bar (00:00 / 10:00)
            progress = max(0.0, min(1.0, elapsed_sec / target_timeline_sec))
            time_text = f"{_format_mmss(elapsed_sec)} / {_format_mmss(target_timeline_sec)}"
            pct_text = f"{progress * 100.0:4.1f}%"
            cv2.putText(
                right_pane, "TIMELINE PROGRESS", (bar_x0, _DASH_H - 72), font, 0.42, _TEXT_MUTED, 1, cv2.LINE_AA
            )
            (ttw, _), _ = cv2.getTextSize(time_text, font, 0.50, 1)
            cv2.putText(
                right_pane,
                time_text,
                (bar_x1 - ttw, _DASH_H - 70),
                font,
                0.50,
                _TEXT_PRIMARY,
                1,
                cv2.LINE_AA,
            )
            _draw_rounded_rect(right_pane, bar_x0, bar_y0, bar_x1, bar_y1, _BAR_TRACK, -1, 7)
            fill_x1 = bar_x0 + int(round((bar_x1 - bar_x0) * progress))
            if fill_x1 > bar_x0 + 4:
                _draw_rounded_rect(right_pane, bar_x0, bar_y0, fill_x1, bar_y1, _BAR_FILL, -1, 7)
            cv2.putText(
                right_pane, pct_text, (bar_x0, _DASH_H - 16), font, 0.40, _TEXT_MUTED, 1, cv2.LINE_AA
            )

            combined = np.hstack([left_pane, divider, right_pane])
            writer.write(combined)
            written_frames += 1
    finally:
        cap.release()
        writer.release()

    if written_frames == 0:
        raise RuntimeError(
            f"No frames were written to realtime dashboard video {out_video_path} "
            f"(checked frames {start_frame}..{end_frame})."
        )

    print(
        f"[heatmap] Saved realtime dashboard video: {out_video_path} "
        f"({_DASH_W}x{_DASH_H}, {written_frames} frames @ {out_fps:.1f} fps, "
        f"~{written_frames / out_fps:.1f}s)"
    )
    return out_video_path


def run_heatmap_pipeline(
    tracks_csv: Path,
    config: Optional[HeatmapConfig] = None,
    overlay_video: Optional[Path] = None,
    export_realtime_video: bool = False,
) -> Dict[str, Path]:
    """Run the full Phase 3 heatmap pipeline from a projected player tracks CSV.

    Returns:
        Dictionary mapping output artifact names (`combined`, `near`, `far`, `panel`,
        `stats_json`, and optionally `demo_clip`) to saved `Path`s.
    """
    cfg = config if config is not None else get_default_heatmap_config()
    cfg.ensure_output_dirs()

    raw_rows = read_tracks_csv(tracks_csv)
    filtered = filter_and_smooth_tracks(raw_rows, config=cfg)

    print(
        f"[heatmap] Loaded {filtered.num_raw_rows:,} rows from {tracks_csv}\n"
        f"          Window: {filtered.window_start_sec:.1f}s - {filtered.window_end_sec:.1f}s "
        f"(target: {cfg.duration_sec:.1f}s / {cfg.duration_sec / 60.0:.1f} min)\n"
        f"          Kept: {len(filtered.rows):,} rows "
        f"(far={len(filtered.far_rows):,}, near={len(filtered.near_rows):,}), "
        f"removed speed outliers: {filtered.num_removed_outliers:,}"
    )

    if filtered.is_shorter_than_target:
        print(
            "[WARNING] ================================================================\n"
            f"[WARNING] Video/tracks duration ({filtered.actual_duration_sec:.1f}s = "
            f"{filtered.actual_duration_sec / 60.0:.2f} min) is shorter than the target "
            f"window ({cfg.duration_sec:.1f}s = {cfg.duration_sec / 60.0:.1f} min)!\n"
            "[WARNING] Heatmaps and statistics are computed on available data only.\n"
            "[WARNING] ================================================================"
        )

    stats = compute_activity_stats(filtered, config=cfg)
    stats_path = save_stats_json(stats, cfg.output_dir / "stats_summary.json")

    for side in VALID_PLAYER_SIDES:
        s = stats[side]
        print(
            f"  [{side.upper()}] samples={s['num_samples']:,}, "
            f"dist={s['total_distance_m']:.2f}m, avg_speed={s['avg_speed_mps']:.2f}m/s | "
            f"front={s['front_court_pct']:.1f}%, mid={s['mid_court_pct']:.1f}%, "
            f"back={s['back_court_pct']:.1f}% | "
            f"left={s['left_half_pct']:.1f}%, right={s['right_half_pct']:.1f}%"
        )

    outputs = save_heatmap_outputs(filtered, config=cfg, output_prefix="")
    outputs["stats_json"] = stats_path

    if export_realtime_video or overlay_video is not None:
        if overlay_video is None:
            raise ValueError(
                "--export-realtime-video requires --overlay-video <path_to_video.mp4>."
            )
        demo_path = cfg.output_dir / "demo_realtime_dashboard.mp4"
        outputs["demo_clip"] = render_realtime_dashboard_video(
            overlay_video_path=overlay_video,
            filtered=filtered,
            out_video_path=demo_path,
            config=cfg,
        )

    print("[heatmap] Saved outputs:")
    for key, path in outputs.items():
        print(f"  - {key}: {path}")

    return outputs


def _build_arg_parser() -> argparse.ArgumentParser:
    defaults = get_default_heatmap_config()
    parser = argparse.ArgumentParser(
        description=(
            "Filter & smooth badminton player trajectories in a 10-minute window, "
            "export heatmap PNGs + stats_summary.json, and optionally render a "
            "1280x720 split-screen realtime heatmap dashboard demo video."
        )
    )
    parser.add_argument(
        "--tracks-csv",
        type=Path,
        required=True,
        help="Path to input player tracks CSV (*_player_tracks.csv).",
    )
    parser.add_argument(
        "--start-sec",
        type=float,
        default=0.0,
        help="Start time of the analysis window in seconds (default: 0).",
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=600.0,
        help="Duration of the analysis window in seconds (default: 600 / 10 minutes).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=defaults.output_dir,
        help=f"Directory to save heatmaps, stats JSON, and optional demo video (default: {defaults.output_dir}).",
    )
    parser.add_argument(
        "--overlay-video",
        type=Path,
        default=None,
        help=(
            "Path to input or *_player_overlay.mp4 video for the left pane of the "
            "split-screen realtime dashboard video."
        ),
    )
    parser.add_argument(
        "--export-realtime-video",
        action="store_true",
        help=(
            "Export 1280x720 split-screen realtime heatmap dashboard video to "
            "<out-dir>/demo_realtime_dashboard.mp4 (< 2 min, requires --overlay-video)."
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.export_realtime_video and args.overlay_video is None:
        parser.error("--export-realtime-video requires --overlay-video <path>.")

    config = HeatmapConfig(
        output_dir=args.out_dir,
        start_sec=args.start_sec,
        duration_sec=args.duration_sec,
    )
    run_heatmap_pipeline(
        tracks_csv=args.tracks_csv,
        config=config,
        overlay_video=args.overlay_video,
        export_realtime_video=args.export_realtime_video,
    )


if __name__ == "__main__":
    main()
