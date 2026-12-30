"""Realtime badminton player detection & BWF court heatmap app.

Usage:
    python main.py <video's path>
    python main.py --video <video's path>

Controls: Space (pause/resume), r (reset heatmap), q/ESC (quit & save).
"""

from __future__ import annotations

import argparse
from collections import deque
import math
import os
import queue
import sys
import threading
import time
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
from scipy.ndimage import gaussian_filter
from torchvision.models.detection import (
    _utils as det_utils,
    ssdlite320_mobilenet_v3_large,
)
from torchvision.models.detection.ssdlite import SSDLiteClassificationHead

# Ensure workspace root is importable when invoked as a standalone script
PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from configs.court_config import (
    COURT_KEYPOINTS_METERS,
    COURT_LENGTH_M,
    COURT_LINE_KEYPOINT_PAIRS,
    COURT_WIDTH_M,
    CourtConfig,
    HomographyResult,
    KeypointPrediction,
    NET_LINE_METERS,
    OUTER_CORNERS_METERS,
    get_default_config,
)
from configs.pipeline_config import (
    HeatmapConfig,
    PlayerConfig,
    PlayerTrackRow,
    RawPlayerDetection,
    get_default_heatmap_config,
    get_default_player_config,
)
from src.court.dataset import preprocess_frame
from src.court.homography import (
    aggregate_video_homography,
    court_points_to_image,
    decode_heatmaps,
    draw_court_overlay,  # noqa: F401 - kept available for debug overlay reuse
    estimate_homography,
    image_points_to_court,
)
from src.court.model import load_court_model
from src.heatmap.filter import (
    compute_activity_stats,
    filter_and_smooth_tracks,
    save_stats_json,
)
from src.heatmap.generator import (
    _draw_court_base,
    _get_colormap_bgr_lut,
    save_heatmap_outputs,
)
from src.player.court_projection import (
    load_homography_npz,
    project_and_filter_players,
    write_tracks_csv,
)

# Display & heatmap constants
WINDOW_NAME = "Badminton Realtime Heatmap"
CANVAS_W = 960
CANVAS_H = 540
LEFT_W = 640
RIGHT_W = CANVAS_W - LEFT_W  # 320 px -> compact aspect ratio for 6.10m x 13.40m court

# BWF 6.10m x 13.40m grid at 5cm/cell -> (H=268, W=122)
FAST_GRID_W = 122
FAST_GRID_H = 268
FAST_SIGMA_CELLS = 6.5

# Extended court ROI in meters for cropping frames before PlayerDetector
ROI_COURT_CORNERS_M = np.array(
    [
        [-1.2, -1.5],
        [7.3, -1.5],
        [7.3, 14.9],
        [-1.2, 14.9],
    ],
    dtype=np.float32,
)
ROI_TOP_HEADROOM_RATIO = 0.12

# Realtime optimization defaults
DEFAULT_DETECT_EVERY = 6
DEFAULT_RENDER_EVERY = 15
DEFAULT_SSDLITE_WEIGHTS_PATH = (
    PROJECT_ROOT / "outputs" / "player" / "checkpoints" / "player_ssdlite_best.pt"
)
SSDLITE_CUSTOM_NUM_CLASSES = 2
DEFAULT_SSDLITE_SCORE_THRESH = 0.35
COCO_PERSON_CLASS_ID = 1
INTERP_VELOCITY_DAMPING = 0.60
INTERP_MAX_DT_SEC = 0.50
INTERP_MAX_SPEED_PX_PER_SEC = 1800.0
MAX_MISSING_DETECT_HOLD = 4

# Auto-calibration defaults (used when --homography is omitted and cache .npz is missing)
AUTO_CALIB_TARGET_VALID_FRAMES = 30
AUTO_CALIB_FRAME_STRIDE = 10
AUTO_CALIB_MAX_CHECKS = 180

# Court initialization thresholds (used once to lock reference homography H)
CUT_MIN_INLIERS = 12
CUT_MAX_REPROJ_ERR_PX = 5.0

# Patch HSV cut-scene filter thresholds
HSV_PATCH_SIZE = 16
HSV_PATCH_COURT_POINTS_M = np.array(
    [
        [0.35, 0.35],    # Far-left corner
        [5.75, 0.35],    # Far-right corner
        [0.35, 13.05],   # Near-left corner
        [5.75, 13.05],   # Near-right corner
        [0.15, 6.70],    # Left side of net
        [5.95, 6.70],    # Right side of net
    ],
    dtype=np.float32,
)
HSV_DELTA_H_THRESH = 15.0
HSV_DELTA_S_THRESH = 45.0
HSV_DELTA_V_THRESH = 60.0
HSV_MIN_DEVIATED_PATCHES = 4

# Dead-ball filter thresholds (court meters)
ACTIVE_X_MIN_M = -0.7
ACTIVE_X_MAX_M = 6.8
ACTIVE_Y_MIN_M = -0.8
ACTIVE_Y_MAX_M = 14.2
OUT_OF_BOUNDS_MAX_SEC = 1.5
MISSING_PLAYER_MAX_SEC = 1.2
SPEED_WINDOW_SEC = 2.0
MIN_COMBINED_SPEED_MPS = 1.30
MIN_PEAK_SPEED_MPS = 1.20
DEAD_BALL_COOLDOWN_SEC = 0.5
SPEED_EMA_ALPHA = 0.35
MAX_VALID_STEP_SPEED_MPS = 12.0

# Retroactive rollback buffer (seconds)
DELAY_BUFFER_SEC = 2.5
DIAG_LOG_INTERVAL_SEC = 2.0

# High-contrast BGR colors matching existing modules
SIDE_COLORS_BGR: Dict[str, Tuple[int, int, int]] = {
    "far": (255, 190, 0),    # Bright cyan-blue
    "near": (0, 140, 255),   # Bright orange
}


class FastHeatmapPanel:
    """Renders the right-side minimalist dashboard using a pre-rendered BWF court
    and fast Gaussian smoothing on a compact 122x268 (W x H) accumulation grid.
    """

    def __init__(
        self,
        panel_w: int,
        panel_h: int,
        hm_config: HeatmapConfig,
        render_every: int = DEFAULT_RENDER_EVERY,
    ) -> None:
        self.panel_w = panel_w
        self.panel_h = panel_h
        self.hm_config = hm_config
        self.render_every = max(1, int(render_every))
        self.bg_bgr = (22, 24, 28)

        # Build the high-res court base once via src/heatmap/generator.py
        base_court_full = _draw_court_base(hm_config)
        src_h, src_w = base_court_full.shape[:2]

        # Fit enlarged court cleanly into panel below the minimal FPS corner
        top_margin = 44
        bottom_margin = 16
        side_margin = 18
        avail_w = max(64, panel_w - 2 * side_margin)
        avail_h = max(64, panel_h - top_margin - bottom_margin)

        scale = min(avail_w / float(src_w), avail_h / float(src_h))
        self.court_w = max(1, int(round(src_w * scale)))
        self.court_h = max(1, int(round(src_h * scale)))
        self.court_x0 = (panel_w - self.court_w) // 2
        self.court_y0 = top_margin + (avail_h - self.court_h) // 2

        resized_court = cv2.resize(
            base_court_full, (self.court_w, self.court_h), interpolation=cv2.INTER_AREA
        )

        # Pre-rendered full panel background
        self.panel_base = np.full((panel_h, panel_w, 3), self.bg_bgr, dtype=np.uint8)
        self.panel_base[
            self.court_y0 : self.court_y0 + self.court_h,
            self.court_x0 : self.court_x0 + self.court_w,
        ] = resized_court

        # Exact pixel bounds of the inner BWF playing rectangle [0..6.10] x [0..13.40]
        x_min, x_max = hm_config.x_bounds_m
        y_min, y_max = hm_config.y_bounds_m
        span_x = max(x_max - x_min, 1e-6)
        span_y = max(y_max - y_min, 1e-6)

        self.inner_x0 = int(round((0.0 - x_min) / span_x * self.court_w))
        self.inner_x1 = int(round((COURT_WIDTH_M - x_min) / span_x * self.court_w))
        self.inner_y0 = int(round((0.0 - y_min) / span_y * self.court_h))
        self.inner_y1 = int(round((COURT_LENGTH_M - y_min) / span_y * self.court_h))

        self.inner_x0 = max(0, min(self.inner_x0, self.court_w - 1))
        self.inner_y0 = max(0, min(self.inner_y0, self.court_h - 1))
        self.inner_x1 = max(self.inner_x0 + 1, min(self.inner_x1, self.court_w))
        self.inner_y1 = max(self.inner_y0 + 1, min(self.inner_y1, self.court_h))
        self.inner_w = self.inner_x1 - self.inner_x0
        self.inner_h = self.inner_y1 - self.inner_y0

        # Precompute ROI slice on the panel where the 122x268 heatmap is blended
        self.roi_x0 = self.court_x0 + self.inner_x0
        self.roi_y0 = self.court_y0 + self.inner_y0
        self.roi_x1 = self.court_x0 + self.inner_x1
        self.roi_y1 = self.court_y0 + self.inner_y1
        self.inner_base_f32 = self.panel_base[
            self.roi_y0 : self.roi_y1, self.roi_x0 : self.roi_x1
        ].astype(np.float32)

        # Precompute colormap LUT (turbo by default)
        self.lut_bgr = _get_colormap_bgr_lut(hm_config.colormap)

        # Separate FAR / NEAR accumulation histograms on (268, 122) = (H, W)
        self.grid_far = np.zeros((FAST_GRID_H, FAST_GRID_W), dtype=np.float32)
        self.grid_near = np.zeros((FAST_GRID_H, FAST_GRID_W), dtype=np.float32)
        self._cached_overlay: Optional[np.ndarray] = None
        self._cached_panel: np.ndarray = self.panel_base.copy()
        self._dirty = False
        self._force_render = False
        self._frames_since_render = 0
        self._has_rendered_once = False

        self._court_scale_x = float(self.inner_w) / COURT_WIDTH_M
        self._court_scale_y = float(self.inner_h) / COURT_LENGTH_M

    def reset(self) -> None:
        self.grid_far.fill(0.0)
        self.grid_near.fill(0.0)
        self._cached_overlay = None
        self._cached_panel = self.panel_base.copy()
        self._dirty = False
        self._force_render = False
        self._frames_since_render = 0
        self._has_rendered_once = False

    def add_point(
        self,
        court_x_m: float,
        court_y_m: float,
        player_side: str = "near",
        is_play: bool = True,
        edge_margin_m: float = 0.05,
    ) -> Optional[Tuple[int, int]]:
        """Increment grid_far / grid_near immediately (0s latency) only during PLAY and inside valid BWF bounds."""
        if not is_play:
            return None
        if not (np.isfinite(court_x_m) and np.isfinite(court_y_m)):
            return None
        # Reject points clamped abnormally onto the exact court border edge
        if not (
            edge_margin_m < court_x_m < (COURT_WIDTH_M - edge_margin_m)
            and edge_margin_m < court_y_m < (COURT_LENGTH_M - edge_margin_m)
        ):
            return None
        gx = int(court_x_m / COURT_WIDTH_M * (FAST_GRID_W - 1))
        gy = int(court_y_m / COURT_LENGTH_M * (FAST_GRID_H - 1))
        gx = max(0, min(gx, FAST_GRID_W - 1))
        gy = max(0, min(gy, FAST_GRID_H - 1))
        if player_side == "far":
            self.grid_far[gy, gx] += 1.0
        else:
            self.grid_near[gy, gx] += 1.0
        self._dirty = True
        return (gx, gy)

    def rollback_points(
        self,
        points: Sequence[Tuple[float, str, int, int]],
    ) -> None:
        """Subtract -1 at each (side, gx, gy) in `points` and force immediate overlay refresh."""
        if not points:
            return
        for _, side, gx, gy in points:
            if 0 <= gx < FAST_GRID_W and 0 <= gy < FAST_GRID_H:
                if side == "far":
                    self.grid_far[gy, gx] -= 1.0
                else:
                    self.grid_near[gy, gx] -= 1.0
        np.maximum(self.grid_far, 0.0, out=self.grid_far)
        np.maximum(self.grid_near, 0.0, out=self.grid_near)
        self._dirty = True
        self._force_render = True

    def _compute_overlay(self) -> Optional[np.ndarray]:
        """Run gaussian_filter on the combined 122x268 grid and blend onto pre-rendered court."""
        combined_grid = self.grid_far + self.grid_near
        if float(combined_grid.max()) <= 0.0:
            return None

        smooth = gaussian_filter(
            combined_grid,
            sigma=FAST_SIGMA_CELLS,
            mode="constant",
            cval=0.0,
        ).astype(np.float32)

        pos = smooth[smooth > 0.0]
        if pos.size == 0:
            return None

        pct = float(np.clip(self.hm_config.density_clip_percentile, 0.0, 100.0))
        scale = float(np.percentile(pos, pct))
        if not np.isfinite(scale) or scale <= 0.0:
            scale = float(pos.max())
        if scale <= 0.0:
            return None

        norm = np.clip(smooth / scale, 0.0, 1.0)
        density_resized = cv2.resize(
            norm, (self.inner_w, self.inner_h), interpolation=cv2.INTER_LINEAR
        )

        color_idx = np.clip(np.round(density_resized * 255.0), 0, 255).astype(np.uint8)
        heat_bgr = self.lut_bgr[color_idx].astype(np.float32)

        min_d = float(np.clip(self.hm_config.min_display_density, 0.0, 1.0))
        overlay_alpha = float(np.clip(self.hm_config.overlay_alpha, 0.0, 1.0))

        alpha = np.zeros_like(density_resized, dtype=np.float32)
        mask = density_resized >= min_d
        if np.any(mask):
            ramp_w = max(0.12, min_d)
            ramp = np.clip((density_resized[mask] - min_d) / ramp_w, 0.0, 1.0)
            alpha[mask] = overlay_alpha * (0.25 + 0.75 * ramp)

        alpha_3 = alpha[..., None]
        blended = self.inner_base_f32 * (1.0 - alpha_3) + heat_bgr * alpha_3
        return np.clip(np.round(blended), 0, 255).astype(np.uint8)

    def render(
        self,
        current_rows: Sequence[PlayerTrackRow],
        fps: float,
        force_render: bool = False,
    ) -> np.ndarray:
        """Return the minimalist right-side dashboard panel (panel_h x panel_w BGR)."""
        if self._dirty:
            self._frames_since_render += 1
            should_recompute = (
                force_render
                or self._force_render
                or not self._has_rendered_once
                or self._frames_since_render >= self.render_every
            )
            if should_recompute:
                self._cached_overlay = self._compute_overlay()
                self._cached_panel = self.panel_base.copy()
                if self._cached_overlay is not None:
                    self._cached_panel[
                        self.roi_y0 : self.roi_y1, self.roi_x0 : self.roi_x1
                    ] = self._cached_overlay
                self._dirty = False
                self._force_render = False
                self._frames_since_render = 0
                self._has_rendered_once = True

        panel = self._cached_panel.copy()

        # Draw current FAR / NEAR player dots
        for row in current_rows:
            if not (np.isfinite(row.court_x_m) and np.isfinite(row.court_y_m)):
                continue
            px = int(round(self.roi_x0 + row.court_x_m * self._court_scale_x))
            py = int(round(self.roi_y0 + row.court_y_m * self._court_scale_y))
            px = max(self.court_x0, min(px, self.court_x0 + self.court_w - 1))
            py = max(self.court_y0, min(py, self.court_y0 + self.court_h - 1))

            color = SIDE_COLORS_BGR.get(row.player_side, (220, 220, 220))
            cv2.circle(panel, (px, py), 8, (255, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(panel, (px, py), 6, color, -1, lineType=cv2.LINE_AA)

            tag = row.player_side.upper()
            tx = max(self.court_x0 + 2, min(px + 9, self.panel_w - 50))
            ty = max(self.court_y0 + 14, min(py + 4, self.panel_h - 6))
            cv2.putText(
                panel, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, cv2.LINE_AA
            )
            cv2.putText(
                panel, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA
            )

        # Single clean FPS readout at the top corner
        fps_text = f"FPS: {fps:.1f}"
        cv2.putText(
            panel,
            fps_text,
            (self.panel_w - 118, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.62,
            (225, 232, 240),
            2,
            lineType=cv2.LINE_AA,
        )

        return panel


def _safe_int_pt(pt: np.ndarray, limit: int = 100000) -> Optional[Tuple[int, int]]:
    if not np.all(np.isfinite(pt)):
        return None
    x, y = float(pt[0]), float(pt[1])
    if abs(x) > limit or abs(y) > limit:
        return None
    return (int(round(x)), int(round(y)))


def _draw_clean_court_wireframe(
    frame_bgr: np.ndarray,
    homography: HomographyResult,
) -> np.ndarray:
    """Draw BWF court lines & net without verbose HUD text banners."""
    vis = frame_bgr.copy()
    if not homography.is_valid or homography.H_court_to_img is None:
        return vis

    proj_kps = court_points_to_image(COURT_KEYPOINTS_METERS, homography.H_court_to_img)
    for seg_idx, (i, j) in enumerate(COURT_LINE_KEYPOINT_PAIRS):
        p1 = _safe_int_pt(proj_kps[i])
        p2 = _safe_int_pt(proj_kps[j])
        if p1 is not None and p2 is not None:
            is_outer = seg_idx < 4
            color = (0, 255, 0) if is_outer else (0, 215, 110)
            thickness = 2 if is_outer else 1
            cv2.line(vis, p1, p2, color, thickness, lineType=cv2.LINE_AA)

    net_pts = court_points_to_image(NET_LINE_METERS, homography.H_court_to_img)
    n1 = _safe_int_pt(net_pts[0])
    n2 = _safe_int_pt(net_pts[1])
    if n1 is not None and n2 is not None:
        cv2.line(vis, n1, n2, (0, 255, 255), 2, lineType=cv2.LINE_AA)

    corners = (
        homography.corners_img
        if homography.corners_img is not None
        else court_points_to_image(OUTER_CORNERS_METERS, homography.H_court_to_img)
    )
    for idx in range(4):
        cpt = _safe_int_pt(corners[idx])
        if cpt is not None:
            cv2.circle(vis, cpt, 4, (255, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(vis, cpt, 2, (0, 0, 255), -1, lineType=cv2.LINE_AA)

    return vis


class _CourtWireframeCache:
    """Caches scaled BWF court wireframe segments for fast drawing on the resized left panel."""

    def __init__(self) -> None:
        self._key: Optional[Tuple[int, int, int, int, int]] = None
        self.lines: List[Tuple[Tuple[int, int], Tuple[int, int], Tuple[int, int, int], int]] = []
        self.net_line: Optional[Tuple[Tuple[int, int], Tuple[int, int]]] = None
        self.corners: List[Tuple[int, int]] = []

    def get(
        self,
        homography: HomographyResult,
        frame_w: int,
        frame_h: int,
        panel_w: int,
        panel_h: int,
        scale: float,
        ox: int,
        oy: int,
    ) -> None:
        key = (id(homography), frame_w, frame_h, panel_w, panel_h)
        if self._key == key:
            return
        self._key = key
        self.lines = []
        self.net_line = None
        self.corners = []

        if not homography.is_valid or homography.H_court_to_img is None:
            return

        def _map_pt(pt: np.ndarray) -> Optional[Tuple[int, int]]:
            if not np.all(np.isfinite(pt)):
                return None
            x, y = float(pt[0]) * scale + ox, float(pt[1]) * scale + oy
            if abs(x) > 100000 or abs(y) > 100000:
                return None
            return (int(round(x)), int(round(y)))

        proj_kps = court_points_to_image(COURT_KEYPOINTS_METERS, homography.H_court_to_img)
        for seg_idx, (i, j) in enumerate(COURT_LINE_KEYPOINT_PAIRS):
            p1 = _map_pt(proj_kps[i])
            p2 = _map_pt(proj_kps[j])
            if p1 is not None and p2 is not None:
                is_outer = seg_idx < 4
                color = (0, 255, 0) if is_outer else (0, 215, 110)
                thickness = 2 if is_outer else 1
                self.lines.append((p1, p2, color, thickness))

        net_pts = court_points_to_image(NET_LINE_METERS, homography.H_court_to_img)
        n1 = _map_pt(net_pts[0])
        n2 = _map_pt(net_pts[1])
        if n1 is not None and n2 is not None:
            self.net_line = (n1, n2)

        corners_raw = (
            homography.corners_img
            if homography.corners_img is not None
            else court_points_to_image(OUTER_CORNERS_METERS, homography.H_court_to_img)
        )
        for idx in range(4):
            cpt = _map_pt(corners_raw[idx])
            if cpt is not None:
                self.corners.append(cpt)


def _draw_left_panel(
    frame_bgr: np.ndarray,
    homography: Optional[HomographyResult],
    rows: Sequence[PlayerTrackRow],
    is_cut_scene: bool,
    is_dead_ball: bool,
    paused: bool,
    panel_w: int,
    panel_h: int,
    wireframe_cache: Optional[_CourtWireframeCache] = None,
    out_panel: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Render video with court overlay, player bboxes, foot markers, and minimal status indicator."""
    fh, fw = frame_bgr.shape[:2]
    scale = min(panel_w / float(fw), panel_h / float(fh))
    nw = max(1, int(round(fw * scale)))
    nh = max(1, int(round(fh * scale)))
    ox = (panel_w - nw) // 2
    oy = (panel_h - nh) // 2

    resized = cv2.resize(frame_bgr, (nw, nh), interpolation=cv2.INTER_LINEAR)

    if out_panel is not None and out_panel.shape == (panel_h, panel_w, 3):
        panel = out_panel
        if ox > 0 or oy > 0:
            panel[:] = (12, 13, 16)
    else:
        panel = np.full((panel_h, panel_w, 3), (12, 13, 16), dtype=np.uint8)
    panel[oy : oy + nh, ox : ox + nw] = resized

    # Draw cached scaled court wireframe directly on the smaller panel (no full-res copy)
    if not is_cut_scene and homography is not None and homography.is_valid:
        cache = wireframe_cache if wireframe_cache is not None else _CourtWireframeCache()
        cache.get(homography, fw, fh, panel_w, panel_h, scale, ox, oy)
        for p1, p2, color, thickness in cache.lines:
            cv2.line(panel, p1, p2, color, thickness, lineType=cv2.LINE_AA)
        if cache.net_line is not None:
            cv2.line(panel, cache.net_line[0], cache.net_line[1], (0, 255, 255), 2, lineType=cv2.LINE_AA)
        for cpt in cache.corners:
            cv2.circle(panel, cpt, 4, (255, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(panel, cpt, 2, (0, 0, 255), -1, lineType=cv2.LINE_AA)

    # Draw scaled player bounding boxes (if present) and foot markers only during PLAY
    if not is_cut_scene and not is_dead_ball:
        for row in rows:
            color = SIDE_COLORS_BGR.get(row.player_side, (220, 220, 220))
            has_box = (row.x2 - row.x1) > 2.0 and (row.y2 - row.y1) > 2.0
            if has_box:
                x1 = int(round(row.x1 * scale + ox))
                y1 = int(round(row.y1 * scale + oy))
                x2 = int(round(row.x2 * scale + ox))
                y2 = int(round(row.y2 * scale + oy))
                cv2.rectangle(panel, (x1, y1), (x2, y2), color, 2, lineType=cv2.LINE_AA)

            fx = int(round(row.foot_x_px * scale + ox))
            fy = int(round(row.foot_y_px * scale + oy))
            cv2.circle(panel, (fx, fy), 6 if not has_box else 5, (255, 255, 255), -1, lineType=cv2.LINE_AA)
            cv2.circle(panel, (fx, fy), 4 if not has_box else 3, color, -1, lineType=cv2.LINE_AA)
            if not has_box:
                tag = row.player_side.upper()
                tx = max(4, min(fx + 8, panel_w - 44))
                ty = max(14, min(fy + 4, panel_h - 6))
                cv2.putText(panel, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 2, lineType=cv2.LINE_AA)
                cv2.putText(panel, tag, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, color, 1, lineType=cv2.LINE_AA)

    # Minimal corner indicator: red dot + "CUT" on cut scene, amber dot on dead-ball, green when live
    if is_cut_scene:
        cv2.circle(panel, (18, 18), 6, (50, 60, 235), -1, lineType=cv2.LINE_AA)
        cv2.putText(
            panel,
            "CUT",
            (30, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (80, 90, 255),
            2,
            lineType=cv2.LINE_AA,
        )
    elif is_dead_ball:
        cv2.circle(panel, (18, 18), 6, (0, 190, 255), -1, lineType=cv2.LINE_AA)
        cv2.putText(
            panel,
            "DEAD",
            (30, 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            (0, 200, 255),
            2,
            lineType=cv2.LINE_AA,
        )
    else:
        cv2.circle(panel, (18, 18), 6, (60, 220, 90), -1, lineType=cv2.LINE_AA)

    if paused:
        cv2.putText(
            panel,
            "PAUSED",
            (panel_w - 92, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 235, 235),
            2,
            lineType=cv2.LINE_AA,
        )

    return panel


def _make_loading_canvas(message: str) -> np.ndarray:
    canvas = np.full((CANVAS_H, CANVAS_W, 3), (18, 20, 24), dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.72
    (tw, th), _ = cv2.getTextSize(message, font, scale, 2)
    tx = (CANVAS_W - tw) // 2
    ty = (CANVAS_H + th) // 2
    cv2.putText(canvas, message, (tx, ty), font, scale, (220, 226, 234), 2, cv2.LINE_AA)
    return canvas


class PatchHSVCutDetector:
    """Fast (< 0.2 ms) camera-cut / replay / close-up detector using 6 court HSV patches."""

    def __init__(
        self,
        patch_size: int = HSV_PATCH_SIZE,
        dh_thresh: float = HSV_DELTA_H_THRESH,
        ds_thresh: float = HSV_DELTA_S_THRESH,
        dv_thresh: float = HSV_DELTA_V_THRESH,
        min_deviated: int = HSV_MIN_DEVIATED_PATCHES,
    ) -> None:
        self.patch_size = int(patch_size)
        self.dh_thresh = float(dh_thresh)
        self.ds_thresh = float(ds_thresh)
        self.dv_thresh = float(dv_thresh)
        self.min_deviated = int(min_deviated)

        self.patch_boxes: List[Tuple[int, int, int, int]] = []
        self.ref_patches: Optional[np.ndarray] = None  # Shape: (6, 3) mean (H, S, V)

    @property
    def is_initialized(self) -> bool:
        return self.ref_patches is not None and len(self.patch_boxes) == len(HSV_PATCH_COURT_POINTS_M)

    def _extract_patch_hsv_means(
        self,
        frame_bgr: np.ndarray,
        boxes: Sequence[Tuple[int, int, int, int]],
    ) -> np.ndarray:
        means = np.empty((len(boxes), 3), dtype=np.float32)
        for idx, (x0, y0, x1, y1) in enumerate(boxes):
            patch_bgr = frame_bgr[y0:y1, x0:x1]
            patch_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
            means[idx] = patch_hsv.mean(axis=(0, 1), dtype=np.float32)
        return means

    def initialize(self, frame_bgr: np.ndarray, H_court_to_img: np.ndarray) -> bool:
        """Project 6 court reference points to image space and record reference HSV means."""
        fh, fw = frame_bgr.shape[:2]
        if fh < self.patch_size or fw < self.patch_size:
            return False

        proj_pts = court_points_to_image(HSV_PATCH_COURT_POINTS_M, H_court_to_img)
        if proj_pts is None or not np.all(np.isfinite(proj_pts)):
            return False

        half = self.patch_size // 2
        boxes: List[Tuple[int, int, int, int]] = []
        for pt in proj_pts:
            cx = int(round(float(pt[0])))
            cy = int(round(float(pt[1])))
            x0 = max(0, min(cx - half, fw - self.patch_size))
            y0 = max(0, min(cy - half, fh - self.patch_size))
            boxes.append((x0, y0, x0 + self.patch_size, y0 + self.patch_size))

        self.patch_boxes = boxes
        self.ref_patches = self._extract_patch_hsv_means(frame_bgr, boxes)
        return True

    def is_cut_scene(self, frame_bgr: np.ndarray) -> bool:
        """Return True if >= 4/6 patches deviate beyond HSV thresholds from reference."""
        if not self.is_initialized or self.ref_patches is None:
            return False

        curr_means = self._extract_patch_hsv_means(frame_bgr, self.patch_boxes)
        deviated = 0
        for idx in range(len(self.patch_boxes)):
            raw_dh = abs(float(curr_means[idx, 0]) - float(self.ref_patches[idx, 0]))
            dh = min(raw_dh, 180.0 - raw_dh)  # OpenCV Hue wraps around 180
            ds = abs(float(curr_means[idx, 1]) - float(self.ref_patches[idx, 1]))
            dv = abs(float(curr_means[idx, 2]) - float(self.ref_patches[idx, 2]))
            if dh > self.dh_thresh or ds > self.ds_thresh or dv > self.dv_thresh:
                deviated += 1

        return deviated >= self.min_deviated


class DeadBallDetector:
    """Detects dead-ball / shuttle-pickup / between-point pauses on metric court coords.

    Condition A: Any detected player clearly outside the outer boundary
        (`x_m < -0.7`, `x_m > 6.8`, `y_m < -0.8`, `y_m > 14.2`) continuously for > 1.5 s,
        OR missing either/both players (`far == 0` or `near == 0`) continuously for >= 1.2 s.
    Condition B: Over the full sliding 2.0 s window, combined average speed of both players
        is < `min_combined_speed_mps` (default 1.30 m/s via `--dead-speed`) OR peak speed
        is < `min_peak_speed_mps` (default 1.20 m/s).
    Cooldown: After dead-ball triggers, requires normal play inside the active zone
        continuously for at least 0.5 s before resuming.
    """

    def __init__(
        self,
        out_of_bounds_max_sec: float = OUT_OF_BOUNDS_MAX_SEC,
        missing_player_max_sec: float = MISSING_PLAYER_MAX_SEC,
        speed_window_sec: float = SPEED_WINDOW_SEC,
        min_combined_speed_mps: float = MIN_COMBINED_SPEED_MPS,
        min_peak_speed_mps: float = MIN_PEAK_SPEED_MPS,
        cooldown_sec: float = DEAD_BALL_COOLDOWN_SEC,
    ) -> None:
        self.out_of_bounds_max_sec = float(out_of_bounds_max_sec)
        self.missing_player_max_sec = float(missing_player_max_sec)
        self.speed_window_sec = float(speed_window_sec)
        self.min_combined_speed_mps = float(min_combined_speed_mps)
        self.min_peak_speed_mps = float(min_peak_speed_mps)
        self.cooldown_sec = float(cooldown_sec)

        self._out_of_bounds_since: Optional[float] = None
        self._missing_since: Optional[float] = None
        self._in_cooldown: bool = False
        self._stable_since: Optional[float] = None
        self._ema_pos: Dict[str, Tuple[float, float]] = {}
        self._motion_history: Deque[Tuple[float, Dict[str, Tuple[float, float]]]] = deque()

        # Diagnostic telemetry for terminal tuning logs
        self.last_far_count: int = 0
        self.last_near_count: int = 0
        self.last_avg_speed: float = 0.0
        self.last_max_speed: float = 0.0

    def reset(self) -> None:
        self._out_of_bounds_since = None
        self._missing_since = None
        self._in_cooldown = False
        self._stable_since = None
        self._ema_pos.clear()
        self._motion_history.clear()
        self.last_far_count = 0
        self.last_near_count = 0
        self.last_avg_speed = 0.0
        self.last_max_speed = 0.0

    @staticmethod
    def _in_active_zone(x_m: float, y_m: float) -> bool:
        return (
            np.isfinite(x_m)
            and np.isfinite(y_m)
            and ACTIVE_X_MIN_M <= x_m <= ACTIVE_X_MAX_M
            and ACTIVE_Y_MIN_M <= y_m <= ACTIVE_Y_MAX_M
        )

    def update(self, time_sec: float, rows: Sequence[PlayerTrackRow]) -> bool:
        """Update state with current frame detections and return is_dead_ball."""
        far_rows = [r for r in rows if r.player_side == "far"]
        near_rows = [r for r in rows if r.player_side == "near"]
        self.last_far_count = len(far_rows)
        self.last_near_count = len(near_rows)

        detected_by_side: Dict[str, PlayerTrackRow] = {}
        if far_rows:
            detected_by_side["far"] = far_rows[0]
        if near_rows:
            detected_by_side["near"] = near_rows[0]

        # --- Condition A: Sustained out-of-bounds (>1.5s) OR prolonged missing player (>=1.2s) ---
        missing_player = (len(far_rows) == 0) or (len(near_rows) == 0)
        any_out_of_bounds = any(
            not self._in_active_zone(r.court_x_m, r.court_y_m)
            for r in detected_by_side.values()
        )
        cond_a_violation = missing_player or any_out_of_bounds

        if any_out_of_bounds:
            if self._out_of_bounds_since is None:
                self._out_of_bounds_since = time_sec
            cond_oob = (time_sec - self._out_of_bounds_since) > self.out_of_bounds_max_sec
        else:
            self._out_of_bounds_since = None
            cond_oob = False

        if missing_player:
            if self._missing_since is None:
                self._missing_since = time_sec
            cond_missing = (time_sec - self._missing_since) >= (self.missing_player_max_sec - 1e-6)
        else:
            self._missing_since = None
            cond_missing = False

        cond_a = cond_oob or cond_missing

        # --- Condition B: Combined avg speed < dead_speed OR peak speed < 2.2 m/s (2.5 s window) ---
        smoothed_positions: Dict[str, Tuple[float, float]] = {}
        for side, row in detected_by_side.items():
            rx, ry = float(row.court_x_m), float(row.court_y_m)
            if not (np.isfinite(rx) and np.isfinite(ry)):
                continue
            if side in self._ema_pos:
                px, py = self._ema_pos[side]
                sx = SPEED_EMA_ALPHA * rx + (1.0 - SPEED_EMA_ALPHA) * px
                sy = SPEED_EMA_ALPHA * ry + (1.0 - SPEED_EMA_ALPHA) * py
            else:
                sx, sy = rx, ry
            self._ema_pos[side] = (sx, sy)
            smoothed_positions[side] = (sx, sy)

        self._motion_history.append((time_sec, smoothed_positions))
        while (
            len(self._motion_history) > 1
            and (time_sec - self._motion_history[1][0]) >= self.speed_window_sec
        ):
            self._motion_history.popleft()

        cond_b = False
        avg_speed_mps = 0.0
        max_speed_mps = 0.0
        if len(self._motion_history) >= 2:
            window_dt = self._motion_history[-1][0] - self._motion_history[0][0]
            if window_dt > 1e-6:
                total_dist_m = 0.0
                last_seen: Dict[str, Tuple[float, float, float]] = {}
                for t_sample, pos_map in self._motion_history:
                    for side, (sx, sy) in pos_map.items():
                        if side in last_seen:
                            prev_t, prev_x, prev_y = last_seen[side]
                            dt = t_sample - prev_t
                            if dt > 1e-6:
                                step = math.hypot(sx - prev_x, sy - prev_y)
                                inst_speed = step / dt
                                if inst_speed <= MAX_VALID_STEP_SPEED_MPS:
                                    total_dist_m += step
                                    if inst_speed > max_speed_mps:
                                        max_speed_mps = inst_speed
                        last_seen[side] = (t_sample, sx, sy)

                avg_speed_mps = total_dist_m / window_dt
                if window_dt >= (self.speed_window_sec - 1e-6):
                    if (
                        avg_speed_mps < self.min_combined_speed_mps
                        or max_speed_mps < self.min_peak_speed_mps
                    ):
                        cond_b = True

        self.last_avg_speed = avg_speed_mps
        self.last_max_speed = max_speed_mps

        # --- Cooldown (0.8 s) after dead-ball before re-entering active play ---
        raw_dead_ball = cond_a or cond_b
        if raw_dead_ball:
            self._in_cooldown = True
            self._stable_since = None
            return True

        if self._in_cooldown:
            if not cond_a_violation:
                if self._stable_since is None:
                    self._stable_since = time_sec
                if (time_sec - self._stable_since) >= (self.cooldown_sec - 1e-6):
                    self._in_cooldown = False
                    self._stable_since = None
                    return False
            else:
                self._stable_since = None
            return True

        return False


class ThreadedVideoReader:
    """Background thread for non-blocking MP4 video decoding with a small bounded queue."""

    def __init__(
        self,
        video_path: Path,
        frame_skip: int = 1,
        queue_size: int = 8,
    ) -> None:
        self.cap = cv2.VideoCapture(str(video_path))
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")

        video_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 30.0)
        self.fps = video_fps if (np.isfinite(video_fps) and video_fps > 1.0) else 30.0
        self.frame_skip = max(1, int(frame_skip))

        self._queue: queue.Queue[Optional[Tuple[int, np.ndarray]]] = queue.Queue(
            maxsize=max(1, int(queue_size))
        )
        self._stop_event = threading.Event()
        self._eof = False
        self._thread = threading.Thread(
            target=self._reader_loop,
            name="VideoReaderThread",
            daemon=True,
        )
        self._thread.start()

    def _enqueue(self, item: Optional[Tuple[int, np.ndarray]]) -> bool:
        while not self._stop_event.is_set():
            try:
                self._queue.put(item, timeout=0.2)
                return True
            except queue.Full:
                continue
        return False

    def _reader_loop(self) -> None:
        raw_idx = -1
        try:
            while not self._stop_event.is_set():
                if not self.cap.grab():
                    self._enqueue(None)
                    return
                raw_idx += 1
                if raw_idx % self.frame_skip != 0:
                    continue
                ret, frame_bgr = self.cap.retrieve()
                if not ret or frame_bgr is None:
                    self._enqueue(None)
                    return
                # Copy decoded buffer so subsequent grab() calls never mutate a queued frame
                if not self._enqueue((raw_idx, frame_bgr.copy())):
                    return
        finally:
            self.cap.release()

    def read(self) -> Tuple[bool, int, Optional[np.ndarray]]:
        if self._eof:
            return (False, -1, None)
        while not self._stop_event.is_set():
            try:
                item = self._queue.get(timeout=0.2)
            except queue.Empty:
                if not self._thread.is_alive():
                    self._eof = True
                    return (False, -1, None)
                continue
            if item is None:
                self._eof = True
                return (False, -1, None)
            return (True, item[0], item[1])
        return (False, -1, None)

    def stop(self) -> None:
        self._stop_event.set()
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        if self._thread.is_alive():
            self._thread.join(timeout=2.0)


def _compute_court_roi_box(
    H_court_to_img: np.ndarray,
    frame_w: int,
    frame_h: int,
) -> Tuple[int, int, int, int]:
    """Project extended court corners to image space to get a fixed (rx1, ry1, rx2, ry2) crop."""
    proj = court_points_to_image(ROI_COURT_CORNERS_M, H_court_to_img)
    if proj is None or not np.all(np.isfinite(proj)):
        return (0, 0, frame_w, frame_h)

    min_x = float(np.min(proj[:, 0]))
    max_x = float(np.max(proj[:, 0]))
    min_y = float(np.min(proj[:, 1]))
    max_y = float(np.max(proj[:, 1]))

    # Add upward headroom so far-side players' heads/rackets are never clipped
    roi_h_est = max(0.0, max_y - min_y)
    min_y -= ROI_TOP_HEADROOM_RATIO * roi_h_est

    rx1 = max(0, min(int(math.floor(min_x)), frame_w - 2))
    ry1 = max(0, min(int(math.floor(min_y)), frame_h - 2))
    rx2 = max(rx1 + 2, min(int(math.ceil(max_x)), frame_w))
    ry2 = max(ry1 + 2, min(int(math.ceil(max_y)), frame_h))

    if (rx2 - rx1) < 64 or (ry2 - ry1) < 64:
        return (0, 0, frame_w, frame_h)
    return (rx1, ry1, rx2, ry2)


class SSDLitePlayerDetector:
    """Lightweight CPU/GPU player detector using torchvision SSDLite320 MobileNetV3-Large."""

    INPUT_SIZE = 320

    def __init__(
        self,
        device: torch.device,
        score_thresh: float = DEFAULT_SSDLITE_SCORE_THRESH,
        min_box_area_ratio: float = 0.0005,
        use_amp: bool = False,
        weights_path: Optional[Path] = None,
    ) -> None:
        self.device = torch.device(device)
        self.score_thresh = float(score_thresh)
        self.min_box_area_ratio = float(min_box_area_ratio)
        self.use_amp = bool(use_amp and self.device.type == "cuda")

        resolved_weights: Optional[Path] = None
        if weights_path is not None:
            resolved_weights = Path(weights_path)
            if not resolved_weights.is_file():
                raise FileNotFoundError(
                    f"SSDLite player weights not found: {resolved_weights}"
                )
        elif DEFAULT_SSDLITE_WEIGHTS_PATH.is_file():
            resolved_weights = DEFAULT_SSDLITE_WEIGHTS_PATH

        if resolved_weights is not None:
            model = ssdlite320_mobilenet_v3_large(weights=None, weights_backbone=None)
            in_channels = det_utils.retrieve_out_channels(
                model.backbone, (self.INPUT_SIZE, self.INPUT_SIZE)
            )
            num_anchors = model.anchor_generator.num_anchors_per_location()
            norm_layer = partial(torch.nn.BatchNorm2d, eps=0.001, momentum=0.03)
            model.head.classification_head = SSDLiteClassificationHead(
                in_channels=in_channels,
                num_anchors=num_anchors,
                num_classes=SSDLITE_CUSTOM_NUM_CLASSES,
                norm_layer=norm_layer,
            )
            try:
                state = torch.load(
                    resolved_weights, map_location=self.device, weights_only=True
                )
            except TypeError:
                state = torch.load(resolved_weights, map_location=self.device)
            except Exception:
                state = torch.load(
                    resolved_weights, map_location=self.device, weights_only=False
                )
            if isinstance(state, dict) and "model_state_dict" in state:
                state = state["model_state_dict"]
            model.load_state_dict(state)
            self.model = model.to(self.device).eval()
            print(f"[live] Loaded fine-tuned SSDLite weights from {resolved_weights}")
        else:
            self.model = ssdlite320_mobilenet_v3_large(weights="DEFAULT")
            self.model.to(self.device).eval()
            print("[live] Loaded pretrained SSDLite weights (torchvision DEFAULT)")

    def detect_frame(self, frame_bgr: np.ndarray) -> List[RawPlayerDetection]:
        if frame_bgr is None or frame_bgr.ndim != 3 or frame_bgr.size == 0:
            return []

        orig_h, orig_w = frame_bgr.shape[:2]
        frame_area = float(orig_w * orig_h)
        if frame_area <= 0.0:
            return []

        # Resize in uint8 via OpenCV to 320x320 (matches SSDLite320 fixed input size)
        if orig_w != self.INPUT_SIZE or orig_h != self.INPUT_SIZE:
            resized_bgr = cv2.resize(
                frame_bgr,
                (self.INPUT_SIZE, self.INPUT_SIZE),
                interpolation=cv2.INTER_LINEAR,
            )
        else:
            resized_bgr = frame_bgr

        rgb = cv2.cvtColor(resized_bgr, cv2.COLOR_BGR2RGB)
        tensor = (
            torch.from_numpy(rgb)
            .permute(2, 0, 1)
            .contiguous()
            .to(device=self.device, dtype=torch.float32, non_blocking=(self.device.type == "cuda"))
            .div_(255.0)
        )

        amp_ctx = (
            torch.amp.autocast(device_type="cuda", enabled=True)
            if self.use_amp
            else nullcontext()
        )
        with torch.inference_mode(), amp_ctx:
            pred = self.model([tensor])[0]

        boxes = pred["boxes"].detach().float().cpu().numpy()
        scores = pred["scores"].detach().float().cpu().numpy()
        labels = pred["labels"].detach().cpu().numpy()

        sx = float(orig_w) / float(self.INPUT_SIZE)
        sy = float(orig_h) / float(self.INPUT_SIZE)

        detections: List[RawPlayerDetection] = []
        for box, score, label in zip(boxes, scores, labels):
            if int(label) != COCO_PERSON_CLASS_ID:
                continue
            score_f = float(score)
            if score_f < self.score_thresh:
                continue

            x1 = float(box[0]) * sx
            y1 = float(box[1]) * sy
            x2 = float(box[2]) * sx
            y2 = float(box[3]) * sy
            bw, bh = x2 - x1, y2 - y1
            area_ratio = (bw * bh) / frame_area
            if bw <= 1.0 or bh <= 1.0 or area_ratio < self.min_box_area_ratio:
                continue

            detections.append(
                RawPlayerDetection(
                    box=(x1, y1, x2, y2),
                    score=score_f,
                    foot_xy=((x1 + x2) * 0.5, y2),
                )
            )

        detections.sort(key=lambda det: det.score, reverse=True)
        return detections


def _detect_players_in_roi(
    player_detector: object,
    frame_bgr: np.ndarray,
    roi_box: Optional[Tuple[int, int, int, int]],
) -> List[RawPlayerDetection]:
    """Run PlayerDetector on the cropped court ROI and shift detections back to full-frame coords."""
    if roi_box is None:
        return player_detector.detect_frame(frame_bgr)

    rx1, ry1, rx2, ry2 = roi_box
    fh, fw = frame_bgr.shape[:2]
    if rx1 <= 0 and ry1 <= 0 and rx2 >= fw and ry2 >= fh:
        return player_detector.detect_frame(frame_bgr)

    crop_bgr = frame_bgr[ry1:ry2, rx1:rx2]
    crop_dets = player_detector.detect_frame(crop_bgr)
    if not crop_dets:
        return []

    ox, oy = float(rx1), float(ry1)
    return [
        RawPlayerDetection(
            box=(d.box[0] + ox, d.box[1] + oy, d.box[2] + ox, d.box[3] + oy),
            score=d.score,
            foot_xy=(d.foot_xy[0] + ox, d.foot_xy[1] + oy),
        )
        for d in crop_dets
    ]


class PlayerMotionInterpolator:
    """Smoothly shifts player bboxes & court foot positions on skipped-detector frames."""

    def __init__(
        self,
        velocity_damping: float = INTERP_VELOCITY_DAMPING,
        max_dt_sec: float = INTERP_MAX_DT_SEC,
        max_speed_px_per_sec: float = INTERP_MAX_SPEED_PX_PER_SEC,
        max_missing_detects: int = MAX_MISSING_DETECT_HOLD,
    ) -> None:
        self.velocity_damping = float(velocity_damping)
        self.max_dt_sec = float(max_dt_sec)
        self.max_speed_px_per_sec = float(max_speed_px_per_sec)
        self.max_missing_detects = max(0, int(max_missing_detects))
        self._last_time_sec: Optional[float] = None
        self._curr_rows: Dict[str, PlayerTrackRow] = {}
        self._vel_box: Dict[str, Tuple[float, float, float, float]] = {}
        self._missing_detect_count: Dict[str, int] = {}

    @property
    def has_state(self) -> bool:
        return self._last_time_sec is not None

    def reset(self) -> None:
        self._last_time_sec = None
        self._curr_rows.clear()
        self._vel_box.clear()
        self._missing_detect_count.clear()

    def update(
        self,
        frame_idx: int,
        time_sec: float,
        rows: Sequence[PlayerTrackRow],
    ) -> List[PlayerTrackRow]:
        """Record a fresh detector frame, estimate damped velocities, and hold
        temporarily missing players (e.g. brief FAR drops) for up to `max_missing_detects`
        consecutive detections without marking dead-ball or rolling back the heatmap.
        """
        prev_time = self._last_time_sec
        prev_rows = self._curr_rows

        # Preserve strict y-based side assignment (smaller court_y_m = far, larger = near)
        detected_by_side: Dict[str, PlayerTrackRow] = {}
        for row in rows:
            if row.player_side not in detected_by_side:
                detected_by_side[row.player_side] = row

        if (
            "far" in detected_by_side
            and "near" in detected_by_side
            and detected_by_side["far"].court_y_m > detected_by_side["near"].court_y_m
        ):
            far_r, near_r = detected_by_side["near"], detected_by_side["far"]
            detected_by_side["far"] = PlayerTrackRow(
                frame_idx=far_r.frame_idx,
                time_sec=far_r.time_sec,
                player_side="far",
                score=far_r.score,
                x1=far_r.x1,
                y1=far_r.y1,
                x2=far_r.x2,
                y2=far_r.y2,
                foot_x_px=far_r.foot_x_px,
                foot_y_px=far_r.foot_y_px,
                court_x_m=far_r.court_x_m,
                court_y_m=far_r.court_y_m,
            )
            detected_by_side["near"] = PlayerTrackRow(
                frame_idx=near_r.frame_idx,
                time_sec=near_r.time_sec,
                player_side="near",
                score=near_r.score,
                x1=near_r.x1,
                y1=near_r.y1,
                x2=near_r.x2,
                y2=near_r.y2,
                foot_x_px=near_r.foot_x_px,
                foot_y_px=near_r.foot_y_px,
                court_x_m=near_r.court_x_m,
                court_y_m=near_r.court_y_m,
            )

        new_rows: Dict[str, PlayerTrackRow] = {}
        new_vel: Dict[str, Tuple[float, float, float, float]] = {}
        dt = (time_sec - prev_time) if prev_time is not None else 0.0
        can_est_vel = 1e-6 < dt <= self.max_dt_sec
        inv_dt = (self.velocity_damping / dt) if can_est_vel else 0.0
        max_v = self.max_speed_px_per_sec

        for side in ("far", "near"):
            curr = detected_by_side.get(side)
            if curr is not None:
                self._missing_detect_count[side] = 0
                new_rows[side] = curr
                prev = prev_rows.get(side)
                if can_est_vel and prev is not None:
                    vx1 = max(-max_v, min((curr.x1 - prev.x1) * inv_dt, max_v))
                    vy1 = max(-max_v, min((curr.y1 - prev.y1) * inv_dt, max_v))
                    vx2 = max(-max_v, min((curr.x2 - prev.x2) * inv_dt, max_v))
                    vy2 = max(-max_v, min((curr.y2 - prev.y2) * inv_dt, max_v))
                    new_vel[side] = (vx1, vy1, vx2, vy2)
            elif (
                side in prev_rows
                and self._missing_detect_count.get(side, 0) < self.max_missing_detects
            ):
                # Hold last known position with zero velocity to avoid drift/dead-ball rollback
                self._missing_detect_count[side] = self._missing_detect_count.get(side, 0) + 1
                held = prev_rows[side]
                new_rows[side] = PlayerTrackRow(
                    frame_idx=frame_idx,
                    time_sec=time_sec,
                    player_side=side,
                    score=held.score,
                    x1=held.x1,
                    y1=held.y1,
                    x2=held.x2,
                    y2=held.y2,
                    foot_x_px=held.foot_x_px,
                    foot_y_px=held.foot_y_px,
                    court_x_m=held.court_x_m,
                    court_y_m=held.court_y_m,
                )
                new_vel[side] = (0.0, 0.0, 0.0, 0.0)
            else:
                self._missing_detect_count[side] = 0

        self._last_time_sec = time_sec
        self._curr_rows = new_rows
        self._vel_box = new_vel
        return [new_rows[s] for s in ("far", "near") if s in new_rows]

    def predict(
        self,
        frame_idx: int,
        time_sec: float,
        H_img_to_court: np.ndarray,
        frame_w: int,
        frame_h: int,
    ) -> List[PlayerTrackRow]:
        """Predict smooth bbox & projected court coordinates for an in-between frame."""
        if self._last_time_sec is None or not self._curr_rows:
            return []

        dt = max(0.0, min(time_sec - self._last_time_sec, self.max_dt_sec))
        ordered_sides = [s for s in ("far", "near") if s in self._curr_rows]
        if not ordered_sides:
            return []

        shifted_boxes: List[Tuple[str, PlayerTrackRow, float, float, float, float, float, float]] = []
        foot_pts: List[Tuple[float, float]] = []
        max_x = float(max(1, frame_w - 1))
        max_y = float(max(1, frame_h - 1))

        for side in ordered_sides:
            base = self._curr_rows[side]
            vx1, vy1, vx2, vy2 = self._vel_box.get(side, (0.0, 0.0, 0.0, 0.0))
            x1 = max(0.0, min(base.x1 + vx1 * dt, max_x - 1.0))
            y1 = max(0.0, min(base.y1 + vy1 * dt, max_y - 1.0))
            x2 = max(x1 + 1.0, min(base.x2 + vx2 * dt, max_x))
            y2 = max(y1 + 1.0, min(base.y2 + vy2 * dt, max_y))
            fx = 0.5 * (x1 + x2)
            fy = y2
            shifted_boxes.append((side, base, x1, y1, x2, y2, fx, fy))
            foot_pts.append((fx, fy))

        court_pts = image_points_to_court(
            np.asarray(foot_pts, dtype=np.float32),
            H_img_to_court,
        )

        predicted: List[PlayerTrackRow] = []
        for idx, (side, base, x1, y1, x2, y2, fx, fy) in enumerate(shifted_boxes):
            cx = float(court_pts[idx, 0])
            cy = float(court_pts[idx, 1])
            if not (np.isfinite(cx) and np.isfinite(cy)):
                cx, cy = base.court_x_m, base.court_y_m
            predicted.append(
                PlayerTrackRow(
                    frame_idx=frame_idx,
                    time_sec=time_sec,
                    player_side=side,
                    score=base.score,
                    x1=x1,
                    y1=y1,
                    x2=x2,
                    y2=y2,
                    foot_x_px=fx,
                    foot_y_px=fy,
                    court_x_m=cx,
                    court_y_m=cy,
                )
            )
        return predicted


def _check_court_homography(
    frame_bgr: np.ndarray,
    court_model: torch.nn.Module,
    court_cfg: CourtConfig,
    device: torch.device,
) -> HomographyResult:
    """Run Phase 1 court keypoint model + RANSAC homography check on one frame."""
    tensor, orig_size = preprocess_frame(frame_bgr, court_cfg)
    tensor = tensor.to(device, non_blocking=(device.type == "cuda"))
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", enabled=True)
        if device.type == "cuda"
        else nullcontext()
    )
    with torch.inference_mode(), amp_ctx:
        heatmaps = court_model.predict_heatmaps(tensor)
    pred = decode_heatmaps(heatmaps, orig_size, conf_threshold=court_cfg.conf_threshold)
    return estimate_homography(pred, court_cfg)


def _is_strictly_valid_court(h: HomographyResult) -> bool:
    return bool(
        h.is_valid
        and h.H_img_to_court is not None
        and h.H_court_to_img is not None
        and h.num_inliers >= CUT_MIN_INLIERS
        and h.reproj_error_px <= CUT_MAX_REPROJ_ERR_PX
    )


def _resolve_device(device_arg: str) -> torch.device:
    """Resolve CLI --device ('auto', 'cpu', 'cuda') into a torch.device."""
    choice = str(device_arg).strip().lower()
    if choice == "cpu":
        return torch.device("cpu")
    if choice == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested via --device cuda, but CUDA is not available.")
        return torch.device("cuda")
    if choice == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    raise ValueError(f"Unsupported --device value: {device_arg!r}. Expected auto, cpu, or cuda.")


def _save_homography_npz(npz_path: Path, homography: HomographyResult) -> None:
    """Save consensus HomographyResult to `.npz` matching the Phase 1 cache contract."""
    npz_path.parent.mkdir(parents=True, exist_ok=True)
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


def _auto_calibrate_homography(
    video_path: Path,
    court_model: torch.nn.Module,
    court_cfg: CourtConfig,
    device: torch.device,
    cache_npz_path: Path,
    target_valid: int = AUTO_CALIB_TARGET_VALID_FRAMES,
    stride: int = AUTO_CALIB_FRAME_STRIDE,
    max_checks: int = AUTO_CALIB_MAX_CHECKS,
) -> HomographyResult:
    """Sample ~30 valid frames near the start of the video, estimate consensus Homography,
    and cache the result to `outputs/court/videos/{video_stem}_homography.npz`.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open video for court calibration: {video_path}")

    valid_preds: List[KeypointPrediction] = []
    fallback_preds: List[KeypointPrediction] = []
    amp_ctx = (
        torch.amp.autocast(device_type="cuda", enabled=True)
        if device.type == "cuda"
        else nullcontext()
    )

    try:
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames > 0 and total_frames < target_valid:
            step = 1
        elif total_frames > 0 and total_frames < target_valid * stride:
            step = max(1, total_frames // max(1, target_valid))
        else:
            step = max(1, int(stride))

        checked = 0
        raw_idx = -1
        while checked < max_checks and len(valid_preds) < target_valid:
            if not cap.grab():
                break
            raw_idx += 1
            if raw_idx % step != 0:
                continue
            ok, frame_bgr = cap.retrieve()
            if not ok or frame_bgr is None:
                break

            checked += 1
            tensor, orig_size = preprocess_frame(frame_bgr, court_cfg)
            tensor = tensor.to(device, non_blocking=(device.type == "cuda"))
            with torch.inference_mode(), amp_ctx:
                heatmaps = court_model.predict_heatmaps(tensor)[0]
            pred = decode_heatmaps(
                heatmaps=heatmaps,
                orig_size=orig_size,
                conf_threshold=float(court_cfg.conf_threshold),
                subpixel=True,
            )
            fallback_preds.append(pred)
            h_res = estimate_homography(pred, court_cfg)
            if _is_strictly_valid_court(h_res):
                valid_preds.append(pred)
    finally:
        cap.release()

    selected_preds = valid_preds if len(valid_preds) >= 4 else fallback_preds
    print(
        f"[live] Auto-calibration sampled {checked} frames "
        f"(valid={len(valid_preds)}, used={len(selected_preds)})"
    )
    consensus = aggregate_video_homography(selected_preds, config=court_cfg)
    if consensus.is_valid:
        _save_homography_npz(cache_npz_path, consensus)
        print(
            f"[live] Saved consensus homography cache: {cache_npz_path} "
            f"(inliers={consensus.num_inliers}/{court_cfg.num_keypoints}, "
            f"err={consensus.reproj_error_px:.2f}px)"
        )
    else:
        print(
            f"[live] Auto-calibration did not reach a valid consensus "
            f"(inliers={consensus.num_inliers}/{court_cfg.num_keypoints}, "
            f"err={consensus.reproj_error_px:.2f}px); will continue trying during playback."
        )
    return consensus


def _save_live_outputs(
    track_rows: List[PlayerTrackRow],
    output_dir: Path,
    hm_config: HeatmapConfig,
) -> None:
    """Save report-ready heatmaps, stats_summary.json, and CSV into outputs/live/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    save_hm_cfg = HeatmapConfig(
        output_dir=output_dir,
        duration_sec=hm_config.duration_sec,
        colormap=hm_config.colormap,
        overlay_alpha=hm_config.overlay_alpha,
        min_display_density=hm_config.min_display_density,
        gaussian_sigma_m=hm_config.gaussian_sigma_m,
    )

    if track_rows:
        csv_path = output_dir / "live_player_tracks.csv"
        write_tracks_csv(track_rows, csv_path)
        print(f"[live] Saved CSV: {csv_path} ({len(track_rows)} rows)")

        filtered = filter_and_smooth_tracks(track_rows, config=save_hm_cfg)
        stats = compute_activity_stats(filtered, config=save_hm_cfg)
        stats_path = save_stats_json(stats, output_dir / "stats_summary.json")
        print(f"[live] Saved stats: {stats_path}")

        hm_paths = save_heatmap_outputs(filtered, config=save_hm_cfg)
        for key, path in hm_paths.items():
            print(f"[live] Saved heatmap ({key}): {path}")
    else:
        print("[live] No player track observations collected; skipping report export.")


def _build_arg_parser() -> argparse.ArgumentParser:
    court_defaults = get_default_config()

    parser = argparse.ArgumentParser(
        description="Realtime badminton court + SSDLite320 player detection + BWF heatmap."
    )
    parser.add_argument(
        "video_pos",
        nargs="?",
        type=Path,
        default=None,
        metavar="VIDEO",
        help="Path to input video file.",
    )
    parser.add_argument(
        "--video",
        type=Path,
        default=None,
        help="Path to input video file (legacy flag, overrides positional VIDEO).",
    )
    parser.add_argument(
        "--homography",
        type=Path,
        default=None,
        help="Optional *_homography.npz path (auto-cached in outputs/court/videos/).",
    )
    parser.add_argument(
        "--device",
        type=str,
        choices=("auto", "cpu", "cuda"),
        default="cpu",
        help="Compute device: cpu (default), auto, or cuda.",
    )
    parser.add_argument(
        "--score-thresh",
        type=float,
        default=DEFAULT_SSDLITE_SCORE_THRESH,
        help=f"SSDLite detection confidence threshold (default: {DEFAULT_SSDLITE_SCORE_THRESH:.2f}).",
    )
    parser.add_argument(
        "--save-video",
        type=Path,
        default=None,
        help="Optional path to record the live 1280x720 dashboard video (.mp4).",
    )
    parser.add_argument(
        "--filter-cuts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable camera-cut filtering using court homography checks (default: enabled).",
    )
    parser.add_argument(
        "--frame-skip",
        type=int,
        default=1,
        help="Process 1 out of every N frames (default: 1, full video frames).",
    )
    parser.add_argument(
        "--paced",
        action="store_true",
        default=False,
        help="Enable frame pacing to match original video playback speed (default: off, run at max FPS).",
    )
    parser.add_argument(
        "--detect-every",
        type=int,
        default=DEFAULT_DETECT_EVERY,
        help=f"Run PlayerDetector every N processed frames and interpolate in between (default: {DEFAULT_DETECT_EVERY}).",
    )
    parser.add_argument(
        "--render-every",
        type=int,
        default=DEFAULT_RENDER_EVERY,
        help=f"Re-run Gaussian heatmap color render every N frames; rollbacks render immediately (default: {DEFAULT_RENDER_EVERY}).",
    )
    parser.add_argument(
        "--cut-check-interval",
        type=int,
        default=10,
        help="Run court cut-detection check every N sampled frames (default: 10).",
    )
    parser.add_argument(
        "--court-checkpoint",
        type=Path,
        default=court_defaults.best_checkpoint_path,
        help="Path to Phase 1 court keypoint model checkpoint (.pt).",
    )
    parser.add_argument(
        "--player-weights",
        type=Path,
        default=DEFAULT_SSDLITE_WEIGHTS_PATH,
        help="Path to fine-tuned SSDLite320 player detector weights "
        f"(default: {DEFAULT_SSDLITE_WEIGHTS_PATH.relative_to(PROJECT_ROOT).as_posix()}).",
    )
    parser.add_argument(
        "--dead-speed",
        type=float,
        default=MIN_COMBINED_SPEED_MPS,
        help=f"Minimum combined avg speed (m/s) over {SPEED_WINDOW_SEC:.1f}s window to stay PLAY (default: {MIN_COMBINED_SPEED_MPS:.2f}).",
    )
    parser.add_argument(
        "--no-dead-filter",
        action="store_true",
        default=False,
        help="Disable the DEAD (dead-ball/shuttle-pickup) filter and rollback for comparison.",
    )
    parser.add_argument(
        "--buffer-sec",
        type=float,
        default=DELAY_BUFFER_SEC,
        help="Retroactive delay buffer duration in seconds (default: 2.5).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "outputs" / "live",
        help="Directory to auto-save heatmaps, stats_summary.json, and CSV on exit.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    video_path: Optional[Path] = args.video if args.video is not None else args.video_pos
    if video_path is None:
        default_video = PROJECT_ROOT / "data" / "videos" / "demo1.mp4"
        if default_video.is_file():
            video_path = default_video
        else:
            print("Usage: python main.py <path_to_video>")
            return
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")

    frame_skip = max(1, int(args.frame_skip))
    detect_every = max(1, int(args.detect_every))
    render_every = max(1, int(args.render_every))
    filter_cuts = bool(args.filter_cuts)
    enable_dead_filter = not bool(args.no_dead_filter)
    enable_pacing = bool(args.paced)
    output_dir: Path = args.output_dir

    # Open window immediately so user sees instant feedback
    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW_NAME, CANVAS_W, CANVAS_H)
    cv2.imshow(WINDOW_NAME, _make_loading_canvas("Loading models..."))
    cv2.waitKey(1)

    torch.set_grad_enabled(False)
    device = _resolve_device(args.device)
    if device.type == "cpu":
        cpu_threads = os.cpu_count() or 4
        torch.set_num_threads(cpu_threads)
    else:
        torch.backends.cudnn.benchmark = True
    score_thresh = float(args.score_thresh)
    court_cfg = get_default_config()
    player_cfg = get_default_player_config()
    player_cfg.frame_skip = frame_skip
    player_cfg.use_amp = (device.type == "cuda")
    player_cfg.conf_threshold = score_thresh
    # Match extended valid court zone x_m in [-0.9, 7.0], y_m in [-1.0, 14.4]
    player_cfg.court_x_margin_m = 0.90
    player_cfg.court_y_margin_m = 1.00
    hm_cfg = get_default_heatmap_config()

    print(
        f"[live] Using device: {device} (requested={args.device}) | "
        f"detector=ssdlite (score_thresh={score_thresh:.2f}) | "
        f"dead_filter={'ON' if enable_dead_filter else 'OFF'} | "
        f"paced={'ON' if enable_pacing else 'OFF'} | "
        f"frame_skip={frame_skip} | detect_every={detect_every} | render_every={render_every}"
    )

    # Load SSDLite320 MobileNetV3-Large player detector
    player_detector = SSDLitePlayerDetector(
        device=device,
        score_thresh=score_thresh,
        min_box_area_ratio=player_cfg.min_box_area_ratio,
        use_amp=player_cfg.use_amp,
        weights_path=args.player_weights,
    )

    # Resolve homography: explicit path -> cache .npz -> auto-calibrate (~30 valid frames)
    static_homography: Optional[HomographyResult] = None
    court_model: Optional[torch.nn.Module] = None

    if args.homography is not None:
        static_homography = load_homography_npz(args.homography)
        print(f"[live] Loaded homography from {args.homography}")
    else:
        cache_npz_path = PROJECT_ROOT / "outputs" / "court" / "videos" / f"{video_path.stem}_homography.npz"
        if cache_npz_path.is_file():
            cached = load_homography_npz(cache_npz_path)
            if cached.is_valid:
                static_homography = cached
                print(
                    f"[live] Loaded cached homography from {cache_npz_path} "
                    f"(inliers={cached.num_inliers}/{court_cfg.num_keypoints}, "
                    f"err={cached.reproj_error_px:.2f}px)"
                )
            else:
                print(f"[live] Cached homography {cache_npz_path} is invalid; recalibrating...")

        if static_homography is None or not static_homography.is_valid:
            cv2.imshow(WINDOW_NAME, _make_loading_canvas("Calibrating court homography..."))
            cv2.waitKey(1)
            court_model, _ = load_court_model(
                checkpoint_path=args.court_checkpoint,
                config=court_cfg,
                device=device,
            )
            print(f"[live] Loaded court model from {args.court_checkpoint}")
            consensus = _auto_calibrate_homography(
                video_path=video_path,
                court_model=court_model,
                court_cfg=court_cfg,
                device=device,
                cache_npz_path=cache_npz_path,
            )
            if consensus.is_valid:
                static_homography = consensus
                del court_model
                court_model = None
                if device.type == "cuda":
                    torch.cuda.empty_cache()

    # Fallback: load court model only if no valid homography was obtained yet
    if (static_homography is None or not static_homography.is_valid) and court_model is None:
        court_model, _ = load_court_model(
            checkpoint_path=args.court_checkpoint,
            config=court_cfg,
            device=device,
        )
        print(f"[live] Loaded court model from {args.court_checkpoint}")

    try:
        reader = ThreadedVideoReader(video_path=video_path, frame_skip=frame_skip, queue_size=8)
    except RuntimeError:
        cv2.destroyAllWindows()
        raise

    video_fps = reader.fps
    effective_fps = video_fps / float(frame_skip)
    target_frame_dt = float(frame_skip) / video_fps

    # Optional video writer
    writer: Optional[cv2.VideoWriter] = None
    if args.save_video is not None:
        save_path: Path = args.save_video
        save_path.parent.mkdir(parents=True, exist_ok=True)
        out_fps = max(5.0, effective_fps)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(save_path), fourcc, out_fps, (CANVAS_W, CANVAS_H))
        print(f"[live] Recording live output to {save_path}")

    heatmap_panel = FastHeatmapPanel(RIGHT_W, CANVAS_H, hm_cfg, render_every=render_every)
    cut_detector = PatchHSVCutDetector()
    dead_ball_detector = DeadBallDetector(
        min_combined_speed_mps=max(0.0, float(args.dead_speed)),
    )
    motion_interp = PlayerMotionInterpolator()
    wireframe_cache = _CourtWireframeCache()
    buffer_sec = max(0.1, float(args.buffer_sec))
    recent_points: Deque[Tuple[float, str, int, int]] = deque()
    recent_rows: Deque[Tuple[float, List[PlayerTrackRow]]] = deque()
    last_diag_time_sec: Optional[float] = None

    active_homography: Optional[HomographyResult] = (
        static_homography if (static_homography is not None and static_homography.is_valid) else None
    )
    roi_box: Optional[Tuple[int, int, int, int]] = None
    is_cut_scene = False
    is_dead_ball = False
    eof_flushed = False
    detect_cycle_idx = 0

    track_rows: List[PlayerTrackRow] = []
    current_rows: List[PlayerTrackRow] = []

    # Filter accounting metrics printed on exit
    kept_frames = 0
    dropped_cut_scene = 0
    dropped_dead_ball = 0
    cleared_by_buffer = 0

    def _rollback_recent() -> None:
        nonlocal cleared_by_buffer
        if recent_points:
            heatmap_panel.rollback_points(recent_points)
            recent_points.clear()
        if recent_rows:
            cleared_by_buffer += len(recent_rows)
            recent_rows.clear()

    def _flush_recent_rows_if_valid() -> None:
        nonlocal kept_frames
        if (
            active_homography is not None
            and active_homography.is_valid
            and not is_cut_scene
            and not is_dead_ball
            and recent_rows
        ):
            while recent_rows:
                _, buffered_rows = recent_rows.popleft()
                track_rows.extend(buffered_rows)
                kept_frames += 1
            recent_points.clear()

    paused = False
    timestamps: Deque[float] = deque(maxlen=30)
    proc_durations: Deque[float] = deque(maxlen=30)
    real_fps = 0.0
    proc_fps = 0.0
    total_processed_frames = 0
    total_elapsed_sec = 0.0
    total_proc_sec = 0.0
    total_read_sec = 0.0
    total_detect_calls = 0
    total_detect_sec = 0.0
    total_render_sec = 0.0
    total_imshow_sec = 0.0
    play_segment_start: Optional[float] = None
    next_frame_deadline: Optional[float] = None
    canvas = np.empty((CANVAS_H, CANVAS_W, 3), dtype=np.uint8)
    has_canvas = False

    try:
        while True:
            wait_ms = 1
            if not paused:
                frame_start = time.perf_counter()
                read_t0 = frame_start
                ret, frame_idx, frame_bgr = reader.read()
                read_dt = time.perf_counter() - read_t0
                if not ret or frame_bgr is None:
                    if play_segment_start is not None:
                        total_elapsed_sec += time.perf_counter() - play_segment_start
                        play_segment_start = None
                    # End of video: commit remaining valid recent rows once and refresh heatmap
                    if not eof_flushed:
                        _flush_recent_rows_if_valid()
                        eof_flushed = True
                        if has_canvas:
                            right_panel = heatmap_panel.render(
                                current_rows=current_rows,
                                fps=real_fps,
                                force_render=True,
                            )
                            canvas[:, LEFT_W:] = right_panel
                    if has_canvas:
                        cv2.imshow(WINDOW_NAME, canvas)
                    key = cv2.waitKey(30) & 0xFF
                    if key in (ord("q"), 27):
                        break
                    if key in (ord("r"), ord("R")):
                        heatmap_panel.reset()
                        track_rows.clear()
                        current_rows = []
                        recent_points.clear()
                        recent_rows.clear()
                        dead_ball_detector.reset()
                        motion_interp.reset()
                        detect_cycle_idx = 0
                        kept_frames = 0
                        dropped_cut_scene = 0
                        dropped_dead_ball = 0
                        cleared_by_buffer = 0
                        if has_canvas:
                            right_panel = heatmap_panel.render(
                                current_rows=[],
                                fps=real_fps,
                                force_render=True,
                            )
                            canvas[:, LEFT_W:] = right_panel
                            cv2.imshow(WINDOW_NAME, canvas)
                    continue

                if play_segment_start is None:
                    play_segment_start = frame_start
                total_read_sec += read_dt

                time_sec = float(frame_idx) / video_fps
                fh, fw = frame_bgr.shape[:2]

                # One-time court calibration if no static homography was supplied
                if active_homography is None and court_model is not None:
                    h_check = _check_court_homography(frame_bgr, court_model, court_cfg, device)
                    if _is_strictly_valid_court(h_check):
                        active_homography = h_check
                        roi_box = None
                        print(
                            f"[live] Locked court homography at frame {frame_idx} "
                            f"(inliers={h_check.num_inliers}, err={h_check.reproj_error_px:.2f}px)"
                        )

                # Compute fixed court ROI crop box once homography & frame size are known
                if (
                    roi_box is None
                    and active_homography is not None
                    and active_homography.H_court_to_img is not None
                ):
                    roi_box = _compute_court_roi_box(active_homography.H_court_to_img, fw, fh)
                    rx1, ry1, rx2, ry2 = roi_box
                    area_pct = 100.0 * float((rx2 - rx1) * (ry2 - ry1)) / float(max(1, fw * fh))
                    print(
                        f"[live] Locked court ROI crop: ({rx1}, {ry1}) -> ({rx2}, {ry2}) "
                        f"[{rx2 - rx1}x{ry2 - ry1}, {area_pct:.1f}% of {fw}x{fh}]"
                    )

                # Initialize 6 HSV reference patches on the first valid court frame
                if (
                    filter_cuts
                    and active_homography is not None
                    and active_homography.H_court_to_img is not None
                    and not cut_detector.is_initialized
                ):
                    if cut_detector.initialize(frame_bgr, active_homography.H_court_to_img):
                        print(
                            f"[live] Initialized {len(cut_detector.patch_boxes)} HSV reference "
                            f"patches at frame {frame_idx} (rollback_window={buffer_sec:.1f}s)"
                        )

                # --- Stage 1: Fast Patch HSV Cut-Scene Filter ---
                if active_homography is None or active_homography.H_img_to_court is None:
                    is_cut_scene = True
                    is_dead_ball = False
                elif filter_cuts and cut_detector.is_initialized:
                    is_cut_scene = cut_detector.is_cut_scene(frame_bgr)
                else:
                    is_cut_scene = False

                if is_cut_scene:
                    # Drop cut-scene frame immediately without running detector; rollback recent points
                    current_rows = []
                    is_dead_ball = False
                    dropped_cut_scene += 1
                    _rollback_recent()
                    dead_ball_detector.reset()
                    motion_interp.reset()
                    detect_cycle_idx = 0
                else:
                    # --- Stage 2: ROI-Cropped Player Detection (every N frames) + Linear Interpolation ---
                    run_detector = (
                        detect_every == 1
                        or detect_cycle_idx == 0
                        or not motion_interp.has_state
                    )
                    if run_detector:
                        detect_t0 = time.perf_counter()
                        detections = _detect_players_in_roi(player_detector, frame_bgr, roi_box)
                        raw_rows = project_and_filter_players(
                            detections=detections,
                            H_img_to_court=active_homography.H_img_to_court,
                            frame_idx=frame_idx,
                            time_sec=time_sec,
                            config=player_cfg,
                        )
                        total_detect_sec += time.perf_counter() - detect_t0
                        total_detect_calls += 1
                        current_rows = motion_interp.update(frame_idx, time_sec, raw_rows)
                    else:
                        current_rows = motion_interp.predict(
                            frame_idx=frame_idx,
                            time_sec=time_sec,
                            H_img_to_court=active_homography.H_img_to_court,
                            frame_w=fw,
                            frame_h=fh,
                        )
                    detect_cycle_idx = (detect_cycle_idx + 1) % detect_every

                    is_dead_ball = (
                        dead_ball_detector.update(time_sec, current_rows)
                        if enable_dead_filter
                        else False
                    )

                    # --- Stage 3: 0-Latency Draw + Retroactive Rollback ---
                    if is_dead_ball:
                        dropped_dead_ball += 1
                        _rollback_recent()
                    else:
                        # Draw immediately onto grid_far / grid_near (0s visual delay)
                        is_play_state = (not is_cut_scene) and (not is_dead_ball)
                        for r in current_rows:
                            cell = heatmap_panel.add_point(
                                r.court_x_m,
                                r.court_y_m,
                                r.player_side,
                                is_play=is_play_state,
                            )
                            if cell is not None:
                                recent_points.append((time_sec, r.player_side, cell[0], cell[1]))
                        recent_rows.append((time_sec, list(current_rows)))

                        # Expire points & commit rows that have safely passed buffer_sec
                        while recent_points and (time_sec - recent_points[0][0]) > buffer_sec:
                            recent_points.popleft()
                        while recent_rows and (time_sec - recent_rows[0][0]) > buffer_sec:
                            _, safe_rows = recent_rows.popleft()
                            track_rows.extend(safe_rows)
                            kept_frames += 1

                # Measure wall-clock sliding-window FPS and raw processing FPS BEFORE waitKey
                render_t0 = time.perf_counter()
                _draw_left_panel(
                    frame_bgr=frame_bgr,
                    homography=active_homography,
                    rows=current_rows,
                    is_cut_scene=is_cut_scene,
                    is_dead_ball=is_dead_ball,
                    paused=False,
                    panel_w=LEFT_W,
                    panel_h=CANVAS_H,
                    wireframe_cache=wireframe_cache,
                    out_panel=canvas[:, :LEFT_W],
                )
                now = time.perf_counter()
                timestamps.append(now)
                if len(timestamps) >= 2:
                    win_span = timestamps[-1] - timestamps[0]
                    if win_span > 1e-6:
                        real_fps = (len(timestamps) - 1) / win_span

                right_panel = heatmap_panel.render(current_rows=current_rows, fps=real_fps)
                canvas[:, LEFT_W:] = right_panel
                has_canvas = True

                if writer is not None:
                    writer.write(canvas)
                total_render_sec += time.perf_counter() - render_t0

                imshow_t0 = time.perf_counter()
                cv2.imshow(WINDOW_NAME, canvas)

                frame_done = time.perf_counter()
                proc_dt = max(frame_done - frame_start, 1e-6)
                proc_durations.append(proc_dt)
                total_proc_sec += proc_dt
                total_processed_frames += 1
                proc_sum = sum(proc_durations)
                if proc_sum > 1e-6:
                    proc_fps = len(proc_durations) / proc_sum

                # Periodic diagnostic readout (~every 2s of video time)
                if last_diag_time_sec is None or (time_sec - last_diag_time_sec) >= DIAG_LOG_INTERVAL_SEC:
                    last_diag_time_sec = time_sec
                    if is_cut_scene:
                        status_str = "CUT_SCENE"
                        far_cnt, near_cnt, avg_spd, max_spd = 0, 0, 0.0, 0.0
                    else:
                        status_str = "DEAD_BALL" if is_dead_ball else "PLAY"
                        far_cnt = dead_ball_detector.last_far_count
                        near_cnt = dead_ball_detector.last_near_count
                        avg_spd = dead_ball_detector.last_avg_speed
                        max_spd = dead_ball_detector.last_max_speed
                    print(
                        f"[diag t={time_sec:6.1f}s] status={status_str:<9s} | "
                        f"far/near={far_cnt}/{near_cnt} | "
                        f"avg_spd={avg_spd:.2f} | max_spd={max_spd:.2f} | "
                        f"real_fps={real_fps:.1f} | proc_fps={proc_fps:.1f}"
                    )

                # Frame pacing: disabled by default to show true max CPU FPS; pass --paced to sync to video_fps
                if enable_pacing:
                    if next_frame_deadline is None:
                        next_frame_deadline = frame_start + target_frame_dt
                    else:
                        next_frame_deadline += target_frame_dt

                    remaining_sec = next_frame_deadline - frame_done
                    if remaining_sec > 0.0:
                        wait_ms = max(1, int(round(remaining_sec * 1000.0)))
                    else:
                        wait_ms = 1
                        # Clamp lag so slow CPU frames don't accumulate unbounded catch-up debt
                        max_lag = target_frame_dt * 4.0
                        if remaining_sec < -max_lag:
                            next_frame_deadline = frame_done - max_lag
                else:
                    wait_ms = 1
            else:
                wait_ms = 30
                if has_canvas:
                    paused_view = canvas.copy()
                    cv2.putText(
                        paused_view,
                        "PAUSED",
                        (LEFT_W - 92, 24),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (235, 235, 235),
                        2,
                        lineType=cv2.LINE_AA,
                    )
                    cv2.imshow(WINDOW_NAME, paused_view)

            # Handle keyboard shortcuts (and apply frame pacing delay)
            key = cv2.waitKey(wait_ms) & 0xFF
            if not paused:
                total_imshow_sec += time.perf_counter() - imshow_t0
            if key in (ord("q"), 27):  # q or ESC
                break
            elif key == 32:  # Space
                paused = not paused
                if paused:
                    if play_segment_start is not None:
                        total_elapsed_sec += time.perf_counter() - play_segment_start
                        play_segment_start = None
                    next_frame_deadline = None
                else:
                    timestamps.clear()
                    next_frame_deadline = None
                    play_segment_start = time.perf_counter()
            elif key in (ord("r"), ord("R")):
                heatmap_panel.reset()
                track_rows.clear()
                current_rows = []
                recent_points.clear()
                recent_rows.clear()
                dead_ball_detector.reset()
                motion_interp.reset()
                detect_cycle_idx = 0
                kept_frames = 0
                dropped_cut_scene = 0
                dropped_dead_ball = 0
                cleared_by_buffer = 0
                if has_canvas:
                    right_panel = heatmap_panel.render(
                        current_rows=[],
                        fps=real_fps,
                        force_render=True,
                    )
                    canvas[:, LEFT_W:] = right_panel
                    cv2.imshow(WINDOW_NAME, canvas)

    finally:
        if play_segment_start is not None:
            total_elapsed_sec += time.perf_counter() - play_segment_start
            play_segment_start = None
        if not eof_flushed:
            _flush_recent_rows_if_valid()
        reader.stop()
        if writer is not None:
            writer.release()
        cv2.destroyAllWindows()
        overall_fps = (
            float(total_processed_frames) / total_elapsed_sec
            if total_elapsed_sec > 1e-6
            else 0.0
        )
        overall_proc_fps = (
            float(total_processed_frames) / total_proc_sec
            if total_proc_sec > 1e-6
            else 0.0
        )
        denom_frames = float(max(1, total_processed_frames))
        avg_read_ms = (total_read_sec * 1000.0) / denom_frames
        avg_detect_ms = (total_detect_sec * 1000.0) / denom_frames
        avg_detect_per_call_ms = (
            (total_detect_sec * 1000.0) / float(total_detect_calls)
            if total_detect_calls > 0
            else 0.0
        )
        avg_render_ms = (total_render_sec * 1000.0) / denom_frames
        avg_imshow_ms = (total_imshow_sec * 1000.0) / denom_frames
        avg_loop_ms = avg_read_ms + avg_detect_ms + avg_render_ms + avg_imshow_ms
        implied_fps = (1000.0 / avg_loop_ms) if avg_loop_ms > 1e-6 else 0.0
        print(
            "[live] Performance summary: "
            f"total_processed_frames={total_processed_frames}, "
            f"total_elapsed_sec={total_elapsed_sec:.2f}s, "
            f"overall_fps={overall_fps:.2f}, "
            f"proc_fps={overall_proc_fps:.2f}, "
            f"target_paced_fps={effective_fps:.2f}"
        )
        print(
            "[live] Step profiling (avg ms/frame): "
            f"avg_read_ms={avg_read_ms:.2f} | "
            f"avg_detect_ms={avg_detect_ms:.2f} (per_call={avg_detect_per_call_ms:.2f}ms, {total_detect_calls} calls) | "
            f"avg_render_ms={avg_render_ms:.2f} | "
            f"avg_imshow_ms={avg_imshow_ms:.2f} | "
            f"avg_loop_ms={avg_loop_ms:.2f} | "
            f"1000/avg_loop_ms={implied_fps:.2f}"
        )
        print(
            "[live] Filter summary: "
            f"kept_frames={kept_frames}, "
            f"dropped_cut_scene={dropped_cut_scene}, "
            f"dropped_dead_ball={dropped_dead_ball}, "
            f"cleared_by_buffer={cleared_by_buffer}"
        )
        _save_live_outputs(track_rows=track_rows, output_dir=output_dir, hm_config=hm_cfg)


if __name__ == "__main__":
    main()
