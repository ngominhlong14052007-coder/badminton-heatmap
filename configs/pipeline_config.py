"""Central configuration and module interface contracts for Phase 2 (Player Integration)
and Phase 3 (10-Minute Activity Heatmap).

All Phase 2 integration modules (`src/player/detector.py`, `src/player/court_projection.py`,
`scripts/run_player_tracking.py`) and Phase 3 modules (`src/heatmap/filter.py`,
`src/heatmap/generator.py`, `scripts/run_heatmap.py`) MUST import schemas, paths,
constants, and configs from this file so parallel implementations plug together cleanly.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Protocol, Tuple, TypedDict

import numpy as np

from configs.court_config import (
    COURT_KEYPOINTS_METERS,
    COURT_LENGTH_M,
    COURT_LINE_KEYPOINT_PAIRS,
    COURT_WIDTH_M,
    CourtConfig,
    HomographyResult,
    NET_LINE_METERS,
    NET_Y_M,
    PROJECT_ROOT,
)

if TYPE_CHECKING:
    import torch


VALID_PLAYER_SIDES: Tuple[str, str] = ("far", "near")

# Exact CSV header for `outputs/player/tracks/<video_stem>_player_tracks.csv`
PLAYER_TRACKS_CSV_COLUMNS: Tuple[str, ...] = (
    "frame_idx",
    "time_sec",
    "player_side",
    "score",
    "x1",
    "y1",
    "x2",
    "y2",
    "foot_x_px",
    "foot_y_px",
    "court_x_m",
    "court_y_m",
)

# BWF longitudinal zone boundaries for report statistics (distance from net y=6.70m):
# - Front court (net zone): within 1.98m of net (short service line)
# - Mid court:              between 1.98m and 4.50m from net
# - Back court:             beyond 4.50m from net (towards baseline at 6.70m)
FRONT_COURT_DIST_M: float = 1.98
MID_COURT_DIST_M: float = 4.50


@dataclass
class PlayerConfig:
    """Configuration for Phase 2 player detection and court-coordinate projection."""

    # --- Paths ---
    project_root: Path = PROJECT_ROOT
    weights_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "outputs" / "player" / "badminton_cnn_detector.pth"
    )
    output_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs" / "player")
    court_video_dir: Path = field(
        default_factory=lambda: PROJECT_ROOT / "outputs" / "court" / "videos"
    )

    # --- Model (matches teammate's `src/player/train.py` & `predict.py`) ---
    arch: str = "fasterrcnn_resnet50_fpn"
    num_classes: int = 2                # 0 = background, 1 = player (merged Player1 + Player2)
    conf_threshold: float = 0.45
    min_box_area_ratio: float = 0.0003  # Reject tiny noise boxes relative to frame area
    use_amp: bool = True                # Mixed precision inference on RTX 4050
    batch_size: int = 4                 # Batch size when running batched video inference

    # --- Video Sampling Window ---
    frame_skip: int = 3                 # Process 1 of every N frames (30fps -> 10 samples/sec)
    start_sec: float = 0.0
    duration_sec: Optional[float] = 600.0  # 10-minute window (600s); None = full video

    # --- Court ROI Filtering & Half-Court Assignment ---
    # Valid foot zone in meters after `image_points_to_court(foot_xy, H_img_to_court)`.
    # Rejects referees, line judges, umpires, and spectators outside the court.
    court_x_margin_m: float = 0.80      # Allowed x_m in [-0.80, 6.90]
    court_y_margin_m: float = 1.00      # Allowed y_m in [-1.00, 14.40]
    net_y_m: float = NET_Y_M            # y_m < 6.70 -> "far", y_m >= 6.70 -> "near"
    max_players_per_half: int = 1       # 1 for singles, 2 for doubles

    # --- Derived Paths ---
    @property
    def tracks_dir(self) -> Path:
        return self.output_dir / "tracks"

    @property
    def video_out_dir(self) -> Path:
        return self.output_dir / "videos"

    @property
    def valid_x_range_m(self) -> Tuple[float, float]:
        return (-self.court_x_margin_m, COURT_WIDTH_M + self.court_x_margin_m)

    @property
    def valid_y_range_m(self) -> Tuple[float, float]:
        return (-self.court_y_margin_m, COURT_LENGTH_M + self.court_y_margin_m)

    def default_tracks_path(self, video_stem: str) -> Path:
        return self.tracks_dir / f"{video_stem}_player_tracks.csv"

    def default_overlay_video_path(self, video_stem: str) -> Path:
        return self.video_out_dir / f"{video_stem}_player_overlay.mp4"

    def default_homography_npz_path(self, video_stem: str) -> Path:
        return self.court_video_dir / f"{video_stem}_homography.npz"

    def ensure_output_dirs(self) -> None:
        for d in (self.output_dir, self.tracks_dir, self.video_out_dir):
            d.mkdir(parents=True, exist_ok=True)

    def to_serializable_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        return {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}


@dataclass
class HeatmapConfig:
    """Configuration for Phase 3 trajectory filtering, 10-min statistics, and 2D heatmap."""

    # --- Paths ---
    project_root: Path = PROJECT_ROOT
    output_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs" / "heatmap")

    # --- 10-Minute Window & Outlier Filtering ---
    start_sec: float = 0.0
    duration_sec: float = 600.0          # Required 10-minute statistics window (600 seconds)
    min_confidence: float = 0.45
    max_speed_mps: float = 12.0          # Reject impossible teleportation jumps (> 12 m/s)
    max_dt_for_speed_check_sec: float = 1.5  # Skip speed check across long missing gaps
    smooth_method: str = "ema"           # One of: "ema", "median", "none"
    ema_alpha: float = 0.55              # Used when smooth_method == "ema"
    median_window: int = 5               # Odd integer window when smooth_method == "median"

    # --- 2D Heatmap Density Grid (in BWF court meters) ---
    roi_padding_m: float = 0.50          # Visual border around 6.10m x 13.40m court
    grid_resolution_m: float = 0.05      # 5cm per cell -> crisp spatial resolution
    gaussian_sigma_m: float = 0.35       # Gaussian smoothing radius in meters (7 cells)
    density_clip_percentile: float = 99.0  # Robust normalization percentile
    min_display_density: float = 0.05    # Below this normalized value, show green court bg

    # --- Visual Styling ---
    colormap: str = "turbo"              # OpenCV/matplotlib colormap ("turbo" or "jet")
    overlay_alpha: float = 0.78          # Heatmap opacity over green BWF court
    court_bg_bgr: Tuple[int, int, int] = (82, 128, 58)    # Classic green badminton mat (BGR)
    court_line_bgr: Tuple[int, int, int] = (255, 255, 255)
    net_line_bgr: Tuple[int, int, int] = (0, 235, 255)
    output_scale_px_per_m: int = 100     # High-res PNG output: ~710 x 1440 px per court
    report_dpi: int = 200

    # --- Demo Video (< 2 minutes per assignment) ---
    demo_clip_max_sec: float = 90.0
    demo_clip_fps: float = 15.0

    @property
    def x_bounds_m(self) -> Tuple[float, float]:
        return (-self.roi_padding_m, COURT_WIDTH_M + self.roi_padding_m)

    @property
    def y_bounds_m(self) -> Tuple[float, float]:
        return (-self.roi_padding_m, COURT_LENGTH_M + self.roi_padding_m)

    @property
    def grid_shape(self) -> Tuple[int, int]:
        """Returns `(grid_h, grid_w)` = `(num_y_cells, num_x_cells)`."""
        x_min, x_max = self.x_bounds_m
        y_min, y_max = self.y_bounds_m
        grid_w = int(round((x_max - x_min) / self.grid_resolution_m))
        grid_h = int(round((y_max - y_min) / self.grid_resolution_m))
        return (grid_h, grid_w)

    @property
    def gaussian_sigma_cells(self) -> float:
        return self.gaussian_sigma_m / self.grid_resolution_m

    @property
    def render_canvas_size(self) -> Tuple[int, int]:
        """Returns `(width_px, height_px)` for rendered high-res heatmap image."""
        x_min, x_max = self.x_bounds_m
        y_min, y_max = self.y_bounds_m
        w = int(round((x_max - x_min) * self.output_scale_px_per_m))
        h = int(round((y_max - y_min) * self.output_scale_px_per_m))
        return (w, h)

    def ensure_output_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def to_serializable_dict(self) -> Dict[str, Any]:
        raw = asdict(self)
        return {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}


@dataclass
class RawPlayerDetection:
    """Single player detection in ORIGINAL video frame pixel coordinates."""

    box: Tuple[float, float, float, float]  # (x1, y1, x2, y2) in pixels
    score: float                            # Detection confidence in [0.0, 1.0]
    foot_xy: Tuple[float, float]            # Bottom-center ((x1 + x2) / 2, y2) in pixels


@dataclass
class PlayerTrackRow:
    """Single projected player foot observation — exact 1-to-1 match with CSV columns."""

    frame_idx: int
    time_sec: float
    player_side: str        # "far" (y_m < 6.70) or "near" (y_m >= 6.70)
    score: float
    x1: float
    y1: float
    x2: float
    y2: float
    foot_x_px: float
    foot_y_px: float
    court_x_m: float
    court_y_m: float

    def to_csv_row(self) -> List[Any]:
        """Serialize strictly in `PLAYER_TRACKS_CSV_COLUMNS` order."""
        return [
            int(self.frame_idx),
            round(float(self.time_sec), 3),
            str(self.player_side),
            round(float(self.score), 4),
            round(float(self.x1), 2),
            round(float(self.y1), 2),
            round(float(self.x2), 2),
            round(float(self.y2), 2),
            round(float(self.foot_x_px), 2),
            round(float(self.foot_y_px), 2),
            round(float(self.court_x_m), 4),
            round(float(self.court_y_m), 4),
        ]

    @classmethod
    def from_csv_row(cls, row: Dict[str, str]) -> "PlayerTrackRow":
        """Deserialize from `csv.DictReader` row."""
        return cls(
            frame_idx=int(row["frame_idx"]),
            time_sec=float(row["time_sec"]),
            player_side=str(row["player_side"]).strip().lower(),
            score=float(row["score"]),
            x1=float(row["x1"]),
            y1=float(row["y1"]),
            x2=float(row["x2"]),
            y2=float(row["y2"]),
            foot_x_px=float(row["foot_x_px"]),
            foot_y_px=float(row["foot_y_px"]),
            court_x_m=float(row["court_x_m"]),
            court_y_m=float(row["court_y_m"]),
        )


@dataclass
class FilteredTracks:
    """Cleaned and smoothed player tracks within the target 10-minute window."""

    rows: List[PlayerTrackRow]        # All kept rows (both sides, sorted by frame_idx)
    far_rows: List[PlayerTrackRow]    # Kept rows for player_side == "far"
    near_rows: List[PlayerTrackRow]   # Kept rows for player_side == "near"
    window_start_sec: float
    window_end_sec: float
    actual_duration_sec: float        # Observed (max_time - min_time) in rows
    num_raw_rows: int
    num_removed_outliers: int
    is_shorter_than_target: bool      # True if observed video duration < config.duration_sec


class SideActivityStats(TypedDict):
    """Per-side activity breakdown for the 10-page report."""

    num_samples: int
    total_distance_m: float
    avg_speed_mps: float
    front_court_pct: float
    mid_court_pct: float
    back_court_pct: float
    left_half_pct: float
    right_half_pct: float
    mean_x_m: float
    mean_y_m: float


class HeatmapStatsPayload(TypedDict):
    """Top-level JSON schema saved as `stats_summary.json`."""

    window_start_sec: float
    window_end_sec: float
    target_duration_sec: float
    actual_duration_sec: float
    is_shorter_than_target: bool
    num_raw_rows: int
    num_kept_rows: int
    num_removed_outliers: int
    far: SideActivityStats
    near: SideActivityStats


class PlayerDetectorProtocol(Protocol):
    """Contract for `src/player/detector.py` (Wave 1 - Tab 1):

    - Class `PlayerDetector`:
        * `__init__(self, weights_path: Path | str, config: Optional[PlayerConfig] = None, device: Optional[str | torch.device] = None)`
            - Builds `torchvision.models.detection.fasterrcnn_resnet50_fpn(weights=None)`
              and replaces `roi_heads.box_predictor` with `FastRCNNPredictor(in_features, num_classes=2)`.
            - Loads weights supporting both raw `state_dict` and dict with `"model_state_dict"`.
            - Sets `.to(device).eval()`.
        * `detect_frame(self, frame_bgr: np.ndarray) -> List[RawPlayerDetection]`
            - Converts BGR -> RGB tensor (`[0, 1]`), runs inference under `torch.no_grad()`
              (and `torch.amp.autocast('cuda')` when `config.use_amp` and CUDA).
            - Filters by `score >= config.conf_threshold` and `area_ratio >= config.min_box_area_ratio`.
            - Computes `foot_xy = ((x1 + x2) / 2.0, y2)`.
            - IMPORTANT: Returns ALL passing detections sorted by `score` desc (DO NOT slice `[:2]`
              before court-ROI projection, so referees never displace real players).
        * `detect_batch(self, frames_bgr: List[np.ndarray]) -> List[List[RawPlayerDetection]]`
            - Batched version of `detect_frame` for fast processing of 10-minute videos.
    - Function `load_player_detector(weights_path: Optional[Path | str] = None, config: Optional[PlayerConfig] = None, device: Optional[str | torch.device] = None) -> PlayerDetector`
    """

    def detect_frame(self, frame_bgr: np.ndarray) -> List[RawPlayerDetection]: ...
    def detect_batch(self, frames_bgr: List[np.ndarray]) -> List[List[RawPlayerDetection]]: ...


class CourtProjectionModuleSpec:
    """Contract for `src/player/court_projection.py` (Wave 1 - Tab 2):

    1. `load_homography_npz(npz_path: Path | str) -> HomographyResult`
       - Loads `*_homography.npz` saved by `scripts/run_court_video.py`
         (keys: `H_img_to_court`, `H_court_to_img`, `corners_img`, `reproj_error_px`, `num_inliers`)
         and reconstructs a valid `HomographyResult`.

    2. `project_and_filter_players(detections: List[RawPlayerDetection], H_img_to_court: np.ndarray, frame_idx: int, time_sec: float, config: Optional[PlayerConfig] = None) -> List[PlayerTrackRow]`
       - Projects all `det.foot_xy` via `image_points_to_court(points_xy, H_img_to_court)`
         imported directly from `src.court.homography`.
       - Rejects detections whose `(court_x_m, court_y_m)` is non-finite or outside
         `config.valid_x_range_m` x `config.valid_y_range_m` (removes referees/spectators).
       - Assigns `player_side = "far"` if `court_y_m < config.net_y_m` else `"near"`.
       - Keeps up to `config.max_players_per_half` highest-score detections per side.
       - Returns `List[PlayerTrackRow]` ordered `["far", "near"]`.

    3. `write_tracks_csv(rows: List[PlayerTrackRow], csv_path: Path | str) -> Path`
       - Writes header `PLAYER_TRACKS_CSV_COLUMNS` and `row.to_csv_row()` for each row.

    4. `read_tracks_csv(csv_path: Path | str) -> List[PlayerTrackRow]`
       - Reads CSV with `csv.DictReader` and returns `[PlayerTrackRow.from_csv_row(r) ...]`.

    5. `draw_player_overlay(frame_bgr: np.ndarray, rows: List[PlayerTrackRow], homography: Optional[HomographyResult] = None, config: Optional[PlayerConfig] = None) -> np.ndarray`
       - Optionally draws court wireframe (`draw_court_overlay`), then draws player bbox,
         bottom-center foot marker, and `(x_m, y_m)` metric label per tracked player.

    6. `draw_minicourt_players(rows: List[PlayerTrackRow], court_config: Optional[CourtConfig] = None, trail_rows: Optional[List[PlayerTrackRow]] = None) -> np.ndarray`
       - Renders a crisp 2D top-down BWF court canvas (`court_config.topdown_canvas_size`)
         plotting current player positions (and optional recent trail) in metric coordinates.
    """


class HeatmapFilterModuleSpec:
    """Contract for `src/heatmap/filter.py` (Wave 1 - Tab 3):

    1. `filter_and_smooth_tracks(rows: List[PlayerTrackRow], config: Optional[HeatmapConfig] = None) -> FilteredTracks`
       - Filters `rows` to `time_sec` in `[config.start_sec, config.start_sec + config.duration_sec]`
         and `score >= config.min_confidence`.
       - Splits into `far` and `near` streams sorted by `(frame_idx, time_sec)`.
       - Removes outlier jumps where `distance_m / dt > config.max_speed_mps`
         (when `0 < dt <= config.max_dt_for_speed_check_sec`).
       - Smooths `(court_x_m, court_y_m)` per side using `config.smooth_method` (`"ema"` / `"median"` / `"none"`).
       - Sets `is_shorter_than_target = actual_duration_sec < (config.duration_sec * 0.95)`.

    2. `compute_activity_stats(filtered: FilteredTracks, config: Optional[HeatmapConfig] = None) -> HeatmapStatsPayload`
       - Computes `SideActivityStats` for both `"far"` and `"near"` players:
         sample counts, total distance (m), avg speed (m/s), front/mid/back court zone %,
         left/right half %, mean `(x_m, y_m)`.

    3. `save_stats_json(stats: HeatmapStatsPayload, out_path: Path | str) -> Path`
       - Writes formatted UTF-8 JSON to `out_path`.
    """


class HeatmapGeneratorModuleSpec:
    """Contract for `src/heatmap/generator.py` (Wave 1 - Tab 4):

    1. `compute_density_grid(rows: List[PlayerTrackRow], config: Optional[HeatmapConfig] = None) -> np.ndarray`
       - Accumulates `(court_x_m, court_y_m)` into a 2D histogram of shape `config.grid_shape`
         covering `config.x_bounds_m` x `config.y_bounds_m`.
       - Applies `scipy.ndimage.gaussian_filter(..., sigma=config.gaussian_sigma_cells)`.
       - Normalizes to `[0.0, 1.0]` using `config.density_clip_percentile` (returns all-zeros if empty).

    2. `render_heatmap_image(density_grid: np.ndarray, config: Optional[HeatmapConfig] = None, title: str = "") -> np.ndarray`
       - Draws BWF green mat background (`config.court_bg_bgr`) + crisp white court lines
         (`COURT_LINE_KEYPOINT_PAIRS`) + net line (`NET_LINE_METERS`) at `config.render_canvas_size`.
       - Maps normalized `density_grid` through `config.colormap`, blends with `config.overlay_alpha`
         where `density >= config.min_display_density` (transparent below threshold).
       - Returns BGR uint8 image `(H, W, 3)` ready for OpenCV/PNG saving.

    3. `save_heatmap_outputs(filtered: FilteredTracks, config: Optional[HeatmapConfig] = None, output_prefix: str = "") -> Dict[str, Path]`
       - Generates and saves high-res PNGs into `config.output_dir`:
         * `combined`: `<prefix>heatmap_combined.png`
         * `near`:     `<prefix>heatmap_near.png`
         * `far`:      `<prefix>heatmap_far.png`
         * `panel`:    `<prefix>heatmap_report_panel.png` (3-panel matplotlib figure with colorbar & titles)
       - Returns dict mapping keys `{"combined", "near", "far", "panel"}` -> `Path`.
    """


class Wave2ScriptsSpec:
    """Contract for Wave 2 CLI scripts (2 parallel tabs after Wave 1 finishes):

    - `scripts/run_player_tracking.py` (Wave 2 - Tab 1):
        * Function: `run_player_tracking(video_path, player_weights, homography_npz, player_config, court_config, save_video=True) -> Path`
        * CLI: `python -m scripts.run_player_tracking --video data/videos/demo1.mp4 [--player-weights outputs/player/badminton_cnn_detector.pth] [--homography outputs/court/videos/demo1_homography.npz] [--start-sec 0] [--duration-sec 600] [--frame-skip 3] [--no-video]`
        * Writes `outputs/player/tracks/<stem>_player_tracks.csv` and (if `save_video`)
          side-by-side overlay video `outputs/player/videos/<stem>_player_overlay.mp4`.

    - `scripts/run_heatmap.py` (Wave 2 - Tab 2):
        * Function: `run_heatmap_pipeline(tracks_csv, config, video_path=None, homography_npz=None, make_demo_clip=False) -> Dict[str, Path]`
        * CLI: `python -m scripts.run_heatmap --tracks outputs/player/tracks/demo1_player_tracks.csv [--start-sec 0] [--duration-sec 600] [--make-demo-clip] [--video data/videos/demo1.mp4]`
        * Runs `read_tracks_csv` -> `filter_and_smooth_tracks` -> `compute_activity_stats` + `save_stats_json`
          -> `save_heatmap_outputs`, and optionally renders a `< 2 min` progressive heatmap demo clip.
    """


def get_default_player_config() -> PlayerConfig:
    return PlayerConfig()


def get_default_heatmap_config() -> HeatmapConfig:
    return HeatmapConfig()
