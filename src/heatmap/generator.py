"""Phase 3 Activity Heatmap Generator.

Converts filtered player foot coordinates in BWF court meters (6.10m x 13.40m)
into smoothed 2D spatial density grids and high-resolution heatmap visualizations
overlaid on a regulation green BWF badminton court.

Implements `HeatmapGeneratorModuleSpec` from `configs/pipeline_config.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from scipy.ndimage import gaussian_filter

from configs.pipeline_config import (
    COURT_KEYPOINTS_METERS,
    COURT_LENGTH_M,
    COURT_LINE_KEYPOINT_PAIRS,
    COURT_WIDTH_M,
    FilteredTracks,
    HeatmapConfig,
    NET_LINE_METERS,
    NET_Y_M,
    PlayerTrackRow,
)


def _meters_to_canvas_px(points_m: np.ndarray, config: HeatmapConfig) -> np.ndarray:
    """Convert court coordinates in meters `(..., 2)` to canvas pixels `(..., 2)`."""
    x_min, x_max = config.x_bounds_m
    y_min, y_max = config.y_bounds_m
    canvas_w, canvas_h = config.render_canvas_size

    scale_x = float(canvas_w) / max(x_max - x_min, 1e-6)
    scale_y = float(canvas_h) / max(y_max - y_min, 1e-6)

    pts = np.asarray(points_m, dtype=np.float32)
    px = np.empty_like(pts, dtype=np.float32)
    px[..., 0] = (pts[..., 0] - x_min) * scale_x
    px[..., 1] = (pts[..., 1] - y_min) * scale_y
    return px


def _get_colormap_bgr_lut(colormap_name: str) -> np.ndarray:
    """Return a `(256, 3)` uint8 BGR lookup table for the requested colormap."""
    name = (colormap_name or "turbo").strip().lower()
    if name in matplotlib.colormaps:
        cmap = matplotlib.colormaps[name]
        rgba = cmap(np.linspace(0.0, 1.0, 256))
        rgb = np.clip(np.round(rgba[:, :3] * 255.0), 0, 255).astype(np.uint8)
        return rgb[:, ::-1].copy()

    cv_maps = {
        "turbo": cv2.COLORMAP_TURBO,
        "jet": cv2.COLORMAP_JET,
    }
    cv_code = cv_maps.get(name, cv2.COLORMAP_TURBO)
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
    return cv2.applyColorMap(ramp, cv_code).reshape(256, 3)


def _draw_dashed_line(
    canvas: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    thickness: int,
    dash_px: int = 12,
    gap_px: int = 8,
) -> None:
    """Draw a crisp anti-aliased dashed line between `pt1` and `pt2`."""
    p1 = np.array(pt1, dtype=np.float32)
    p2 = np.array(pt2, dtype=np.float32)
    diff = p2 - p1
    length = float(np.linalg.norm(diff))
    if length < 1e-3:
        return

    direction = diff / length
    step = float(max(dash_px + gap_px, 1))
    pos = 0.0
    while pos < length:
        end_pos = min(pos + dash_px, length)
        a = tuple(np.round(p1 + direction * pos).astype(int))
        b = tuple(np.round(p1 + direction * end_pos).astype(int))
        cv2.line(canvas, a, b, color, thickness=thickness, lineType=cv2.LINE_AA)
        pos += step


def _draw_court_base(config: HeatmapConfig) -> np.ndarray:
    """Render a regulation BWF 6.10m x 13.40m green badminton court canvas (BGR uint8)."""
    canvas_w, canvas_h = config.render_canvas_size
    bg_bgr = tuple(int(c) for c in config.court_bg_bgr)
    line_bgr = tuple(int(c) for c in config.court_line_bgr)
    net_bgr = tuple(int(c) for c in config.net_line_bgr)

    # Slightly darker surround outside the 6.10m x 13.40m playing boundary.
    outer_bgr = tuple(max(0, int(round(c * 0.82))) for c in bg_bgr)
    canvas = np.full((canvas_h, canvas_w, 3), outer_bgr, dtype=np.uint8)

    court_tl = _meters_to_canvas_px(np.array([0.0, 0.0], dtype=np.float32), config)
    court_br = _meters_to_canvas_px(
        np.array([COURT_WIDTH_M, COURT_LENGTH_M], dtype=np.float32), config
    )
    x0, y0 = int(round(float(court_tl[0]))), int(round(float(court_tl[1])))
    x1, y1 = int(round(float(court_br[0]))), int(round(float(court_br[1])))
    cv2.rectangle(canvas, (x0, y0), (x1, y1), bg_bgr, thickness=-1)

    line_thickness = max(2, int(round(0.03 * config.output_scale_px_per_m)))
    net_thickness = max(2, line_thickness)

    kps_px = _meters_to_canvas_px(COURT_KEYPOINTS_METERS, config)
    for start_idx, end_idx in COURT_LINE_KEYPOINT_PAIRS:
        p1 = tuple(np.round(kps_px[start_idx]).astype(int))
        p2 = tuple(np.round(kps_px[end_idx]).astype(int))
        cv2.line(canvas, p1, p2, line_bgr, thickness=line_thickness, lineType=cv2.LINE_AA)

    net_px = _meters_to_canvas_px(NET_LINE_METERS, config)
    net_p1 = tuple(np.round(net_px[0]).astype(int))
    net_p2 = tuple(np.round(net_px[1]).astype(int))
    dash_px = max(8, int(round(0.16 * config.output_scale_px_per_m)))
    gap_px = max(5, int(round(0.10 * config.output_scale_px_per_m)))
    _draw_dashed_line(canvas, net_p1, net_p2, net_bgr, net_thickness, dash_px=dash_px, gap_px=gap_px)

    return canvas


def _overlay_density(
    base_bgr: np.ndarray,
    density_grid: np.ndarray,
    config: HeatmapConfig,
) -> np.ndarray:
    """Alpha-blend a normalized `[0, 1]` density grid onto the BGR court base."""
    canvas_h, canvas_w = base_bgr.shape[:2]
    grid = np.asarray(density_grid, dtype=np.float32)
    grid = np.nan_to_num(grid, nan=0.0, posinf=1.0, neginf=0.0)
    grid = np.clip(grid, 0.0, 1.0)

    if grid.size == 0 or float(grid.max()) <= 0.0:
        return base_bgr.copy()

    if grid.shape != (canvas_h, canvas_w):
        density_resized = cv2.resize(
            grid, (canvas_w, canvas_h), interpolation=cv2.INTER_LINEAR
        )
    else:
        density_resized = grid

    lut_bgr = _get_colormap_bgr_lut(config.colormap)
    color_idx = np.clip(np.round(density_resized * 255.0), 0, 255).astype(np.uint8)
    heat_bgr = lut_bgr[color_idx].astype(np.float32)

    min_d = float(np.clip(config.min_display_density, 0.0, 1.0))
    overlay_alpha = float(np.clip(config.overlay_alpha, 0.0, 1.0))

    # Fully transparent below min_display_density; smooth ramp avoids harsh edges.
    alpha = np.zeros_like(density_resized, dtype=np.float32)
    mask = density_resized >= min_d
    if np.any(mask):
        ramp_width = max(0.12, min_d)
        ramp = np.clip((density_resized[mask] - min_d) / ramp_width, 0.0, 1.0)
        # Keep non-zero visible immediately above threshold while still feathering smoothly.
        alpha[mask] = overlay_alpha * (0.25 + 0.75 * ramp)

    alpha_3 = alpha[..., None]
    base_f = base_bgr.astype(np.float32)
    blended = base_f * (1.0 - alpha_3) + heat_bgr * alpha_3
    return np.clip(np.round(blended), 0, 255).astype(np.uint8)


def _draw_title_banner(image_bgr: np.ndarray, title: str) -> np.ndarray:
    """Draw a clean semi-transparent title banner near the top edge of `image_bgr`."""
    if not title:
        return image_bgr

    out = image_bgr.copy()
    h, w = out.shape[:2]
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = max(0.55, w / 950.0)
    thickness = max(1, int(round(font_scale * 2.0)))

    (text_w, text_h), baseline = cv2.getTextSize(title, font, font_scale, thickness)
    pad_x = 14
    pad_y = 8
    box_w = min(w - 16, text_w + 2 * pad_x)
    box_h = text_h + baseline + 2 * pad_y
    x0 = max(8, (w - box_w) // 2)
    y0 = 10
    x1 = x0 + box_w
    y1 = min(h - 4, y0 + box_h)

    roi = out[y0:y1, x0:x1].astype(np.float32)
    out[y0:y1, x0:x1] = np.clip(roi * 0.35, 0, 255).astype(np.uint8)

    text_x = max(x0 + pad_x, (w - text_w) // 2)
    text_y = y0 + pad_y + text_h
    cv2.putText(
        out,
        title,
        (text_x, text_y),
        font,
        font_scale,
        (255, 255, 255),
        thickness,
        lineType=cv2.LINE_AA,
    )
    return out


def compute_density_grid(
    rows: List[PlayerTrackRow],
    config: Optional[HeatmapConfig] = None,
) -> np.ndarray:
    """Accumulate player foot coordinates into a smoothed, normalized 2D density grid.

    Args:
        rows: Player track observations with `court_x_m` and `court_y_m` in meters.
        config: Heatmap configuration (uses defaults when `None`).

    Returns:
        Float32 array of shape `config.grid_shape` = `(grid_h, grid_w)` normalized
        to `[0.0, 1.0]`. Returns an all-zeros array when there are no valid points.
    """
    cfg = config if config is not None else HeatmapConfig()
    grid_h, grid_w = cfg.grid_shape
    if not rows:
        return np.zeros((grid_h, grid_w), dtype=np.float32)

    xs = np.array([r.court_x_m for r in rows], dtype=np.float64)
    ys = np.array([r.court_y_m for r in rows], dtype=np.float64)
    finite_mask = np.isfinite(xs) & np.isfinite(ys)
    xs = xs[finite_mask]
    ys = ys[finite_mask]
    if xs.size == 0:
        return np.zeros((grid_h, grid_w), dtype=np.float32)

    x_min, x_max = cfg.x_bounds_m
    y_min, y_max = cfg.y_bounds_m

    hist, _, _ = np.histogram2d(
        ys,
        xs,
        bins=(grid_h, grid_w),
        range=[[y_min, y_max], [x_min, x_max]],
    )
    density = hist.astype(np.float32)

    sigma_cells = float(cfg.gaussian_sigma_cells)
    if sigma_cells > 0.0:
        density = gaussian_filter(density, sigma=sigma_cells, mode="constant", cval=0.0).astype(
            np.float32
        )

    positive = density[density > 0.0]
    if positive.size == 0:
        return np.zeros((grid_h, grid_w), dtype=np.float32)

    pct = float(np.clip(cfg.density_clip_percentile, 0.0, 100.0))
    scale = float(np.percentile(positive, pct))
    if not np.isfinite(scale) or scale <= 0.0:
        scale = float(positive.max())
    if scale <= 0.0:
        return np.zeros((grid_h, grid_w), dtype=np.float32)

    normalized = np.clip(density / scale, 0.0, 1.0).astype(np.float32)
    return normalized


def render_heatmap_image(
    density_grid: np.ndarray,
    config: Optional[HeatmapConfig] = None,
    title: str = "",
) -> np.ndarray:
    """Render a normalized 2D density grid overlaid on a BWF green badminton court.

    Args:
        density_grid: 2D array with values in `[0.0, 1.0]`.
        config: Heatmap configuration (uses defaults when `None`).
        title: Optional title drawn at the top of the image.

    Returns:
        BGR uint8 image of shape `(canvas_h, canvas_w, 3)`.
    """
    cfg = config if config is not None else HeatmapConfig()
    base_court = _draw_court_base(cfg)
    blended = _overlay_density(base_court, density_grid, cfg)
    if title:
        blended = _draw_title_banner(blended, title)
    return blended


def _save_report_panel(
    panel_path: Path,
    panels: List[Tuple[str, np.ndarray]],
    filtered: FilteredTracks,
    config: HeatmapConfig,
) -> None:
    """Save a 3-panel matplotlib comparison figure with metric axes and colorbar."""
    x_min, x_max = config.x_bounds_m
    y_min, y_max = config.y_bounds_m
    extent = [x_min, x_max, y_max, y_min]  # top=y_min (far), bottom=y_max (near)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 8.2), sharey=True, constrained_layout=True)

    cmap_name = (config.colormap or "turbo").strip().lower()
    if cmap_name not in matplotlib.colormaps:
        cmap_name = "turbo"

    for idx, (ax, (panel_title, img_bgr)) in enumerate(zip(axes, panels)):
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        ax.imshow(img_rgb, extent=extent, aspect="equal", interpolation="bilinear")
        ax.set_title(panel_title, fontsize=11, fontweight="bold", pad=8)
        ax.set_xlabel("Court Width X (m)", fontsize=10)
        if idx == 0:
            ax.set_ylabel("Court Length Y (m)", fontsize=10)
        ax.set_xticks([0.0, 0.46, 3.05, 5.64, 6.10])
        ax.set_yticks([0.0, 4.72, NET_Y_M, 8.68, 13.40])
        ax.tick_params(labelsize=8)

    sm = ScalarMappable(norm=Normalize(vmin=0.0, vmax=1.0), cmap=matplotlib.colormaps[cmap_name])
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), shrink=0.86, pad=0.02)
    cbar.set_label("Normalized Activity Density", fontsize=10)
    cbar.ax.tick_params(labelsize=8)

    duration_label = f"{filtered.actual_duration_sec:.1f}s / {config.duration_sec:.0f}s"
    if filtered.is_shorter_than_target:
        duration_label += " (video shorter than target)"
    fig.suptitle(
        f"Badminton Player Activity Heatmap  |  Window: {duration_label}  |  "
        f"Kept samples: {len(filtered.rows):,}",
        fontsize=13,
        fontweight="bold",
    )

    fig.savefig(panel_path, dpi=config.report_dpi, bbox_inches="tight")
    plt.close(fig)


def save_heatmap_outputs(
    filtered: FilteredTracks,
    config: Optional[HeatmapConfig] = None,
    output_prefix: str = "",
) -> Dict[str, Path]:
    """Generate and save combined, near, far, and 3-panel report heatmaps.

    Args:
        filtered: Cleaned player tracks returned by `filter_and_smooth_tracks`.
        config: Heatmap configuration (uses defaults when `None`).
        output_prefix: Optional filename prefix (e.g. `"demo1_"`).

    Returns:
        Dictionary mapping `{"combined", "near", "far", "panel"}` to output `Path`s.
    """
    cfg = config if config is not None else HeatmapConfig()
    cfg.ensure_output_dirs()

    combined_grid = compute_density_grid(filtered.rows, cfg)
    near_grid = compute_density_grid(filtered.near_rows, cfg)
    far_grid = compute_density_grid(filtered.far_rows, cfg)

    combined_img = render_heatmap_image(
        combined_grid,
        cfg,
        title=f"Combined (n={len(filtered.rows):,})",
    )
    near_img = render_heatmap_image(
        near_grid,
        cfg,
        title=f"Near Player (n={len(filtered.near_rows):,})",
    )
    far_img = render_heatmap_image(
        far_grid,
        cfg,
        title=f"Far Player (n={len(filtered.far_rows):,})",
    )

    out_paths: Dict[str, Path] = {
        "combined": cfg.output_dir / f"{output_prefix}heatmap_combined.png",
        "near": cfg.output_dir / f"{output_prefix}heatmap_near.png",
        "far": cfg.output_dir / f"{output_prefix}heatmap_far.png",
        "panel": cfg.output_dir / f"{output_prefix}heatmap_report_panel.png",
    }

    if not cv2.imwrite(str(out_paths["combined"]), combined_img):
        raise IOError(f"Failed to write heatmap image: {out_paths['combined']}")
    if not cv2.imwrite(str(out_paths["near"]), near_img):
        raise IOError(f"Failed to write heatmap image: {out_paths['near']}")
    if not cv2.imwrite(str(out_paths["far"]), far_img):
        raise IOError(f"Failed to write heatmap image: {out_paths['far']}")

    # Render clean images (without OpenCV title banners) for the matplotlib report panel.
    panel_inputs = [
        (f"Far Player (y < {NET_Y_M:.2f}m)\nn = {len(filtered.far_rows):,}", render_heatmap_image(far_grid, cfg)),
        (f"Near Player (y >= {NET_Y_M:.2f}m)\nn = {len(filtered.near_rows):,}", render_heatmap_image(near_grid, cfg)),
        (f"Combined Activity\nn = {len(filtered.rows):,}", render_heatmap_image(combined_grid, cfg)),
    ]
    _save_report_panel(out_paths["panel"], panel_inputs, filtered, cfg)

    return out_paths
