"""Trajectory filtering, smoothing, and 10-minute activity statistics for Phase 3.

Implements the `HeatmapFilterModuleSpec` contract defined in `configs/pipeline_config.py`:
- `filter_and_smooth_tracks`: Window CSV rows to `[start_sec, start_sec + duration_sec]`,
  filter low-confidence detections and speed-jump outliers, smooth `(court_x_m, court_y_m)`
  per player side (`ema`, `median`, or `none`), and warn if duration < target window.
- `compute_activity_stats`: Compute per-side BWF court zone percentages (front / mid / back,
  left / right), distance, average speed, and mean position.
- `save_stats_json`: Save `HeatmapStatsPayload` as formatted UTF-8 JSON.

Can also be executed directly as a CLI:
    python -m src.heatmap.filter --tracks outputs/player/tracks/demo1_player_tracks.csv \
        --start-sec 0 --duration-sec 600 --out-json outputs/heatmap/stats_summary.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import warnings
from dataclasses import replace
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from configs.court_config import COURT_WIDTH_M, NET_Y_M
from configs.pipeline_config import (
    FRONT_COURT_DIST_M,
    FilteredTracks,
    HeatmapConfig,
    HeatmapStatsPayload,
    MID_COURT_DIST_M,
    PLAYER_TRACKS_CSV_COLUMNS,
    PlayerTrackRow,
    SideActivityStats,
    VALID_PLAYER_SIDES,
    get_default_heatmap_config,
)

_CENTER_X_M: float = COURT_WIDTH_M * 0.5
_MIN_TARGET_COVERAGE_RATIO: float = 0.95


def _read_tracks_csv_local(csv_path: Union[Path, str]) -> List[PlayerTrackRow]:
    """Read player track rows directly from a standardized CSV file."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Player tracks CSV not found: {path}")

    with path.open("r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            return []
        missing = [col for col in PLAYER_TRACKS_CSV_COLUMNS if col not in reader.fieldnames]
        if missing:
            raise ValueError(
                f"CSV {path} is missing required PlayerTrackRow columns: {missing}"
            )
        return [PlayerTrackRow.from_csv_row(row) for row in reader]


def _is_finite_row(row: PlayerTrackRow) -> bool:
    """Return True iff key numerical fields on the row are finite."""
    return (
        math.isfinite(row.time_sec)
        and math.isfinite(row.score)
        and math.isfinite(row.court_x_m)
        and math.isfinite(row.court_y_m)
    )


def _remove_speed_outliers(
    rows: List[PlayerTrackRow],
    max_speed_mps: float,
    max_dt_for_speed_check_sec: float,
) -> Tuple[List[PlayerTrackRow], int]:
    """Remove teleportation outlier jumps exceeding `max_speed_mps` between consecutive frames.

    When the gap between two consecutive kept observations exceeds
    `max_dt_for_speed_check_sec`, the speed check is skipped so legitimate
    re-acquisitions after occlusions or rally breaks are preserved.

    Args:
        rows: Side-specific rows sorted by `(frame_idx, time_sec)`.
        max_speed_mps: Maximum physically plausible player speed (m/s).
        max_dt_for_speed_check_sec: Maximum time delta (s) over which speed is checked.

    Returns:
        Tuple `(kept_rows, num_removed)`.
    """
    if len(rows) <= 1 or max_speed_mps <= 0.0:
        return list(rows), 0

    kept: List[PlayerTrackRow] = [rows[0]]
    removed = 0

    for row in rows[1:]:
        prev = kept[-1]
        dt = row.time_sec - prev.time_sec
        if 0.0 < dt <= max_dt_for_speed_check_sec:
            dist = math.hypot(row.court_x_m - prev.court_x_m, row.court_y_m - prev.court_y_m)
            speed = dist / dt
            if speed > max_speed_mps:
                removed += 1
                continue
        kept.append(row)

    return kept, removed


def _split_into_segments(
    rows: List[PlayerTrackRow],
    max_gap_sec: float,
) -> List[List[PlayerTrackRow]]:
    """Split a sorted side track into contiguous segments separated by gaps > `max_gap_sec`."""
    if not rows:
        return []

    segments: List[List[PlayerTrackRow]] = [[rows[0]]]
    for row in rows[1:]:
        dt = row.time_sec - segments[-1][-1].time_sec
        if dt > max_gap_sec or dt < 0.0:
            segments.append([row])
        else:
            segments[-1].append(row)
    return segments


def _smooth_segment_ema(
    segment: List[PlayerTrackRow],
    alpha: float,
) -> List[PlayerTrackRow]:
    """Apply causal exponential moving average to `(court_x_m, court_y_m)`."""
    a = float(np.clip(alpha, 0.0, 1.0))
    if not segment:
        return []

    smoothed: List[PlayerTrackRow] = []
    sx = float(segment[0].court_x_m)
    sy = float(segment[0].court_y_m)
    smoothed.append(replace(segment[0], court_x_m=sx, court_y_m=sy))

    for row in segment[1:]:
        sx = a * float(row.court_x_m) + (1.0 - a) * sx
        sy = a * float(row.court_y_m) + (1.0 - a) * sy
        smoothed.append(replace(row, court_x_m=sx, court_y_m=sy))

    return smoothed


def _smooth_segment_median(
    segment: List[PlayerTrackRow],
    window: int,
) -> List[PlayerTrackRow]:
    """Apply centered rolling median filter to `(court_x_m, court_y_m)`."""
    n = len(segment)
    if n <= 1 or window <= 1:
        return [replace(r) for r in segment]

    win = int(window)
    if win % 2 == 0:
        win += 1
    half = win // 2

    xs = np.array([r.court_x_m for r in segment], dtype=np.float64)
    ys = np.array([r.court_y_m for r in segment], dtype=np.float64)

    smoothed: List[PlayerTrackRow] = []
    for i, row in enumerate(segment):
        lo = max(0, i - half)
        hi = min(n, i + half + 1)
        sx = float(np.median(xs[lo:hi]))
        sy = float(np.median(ys[lo:hi]))
        smoothed.append(replace(row, court_x_m=sx, court_y_m=sy))

    return smoothed


def _smooth_side_rows(
    rows: List[PlayerTrackRow],
    config: HeatmapConfig,
) -> List[PlayerTrackRow]:
    """Smooth `(court_x_m, court_y_m)` per contiguous segment according to `config.smooth_method`."""
    method = str(config.smooth_method).strip().lower()
    if method not in {"ema", "median", "none"}:
        raise ValueError(
            f"Unsupported smooth_method '{config.smooth_method}'. "
            "Expected one of: 'ema', 'median', 'none'."
        )

    if not rows or method == "none":
        return [replace(r) for r in rows]

    segments = _split_into_segments(rows, config.max_dt_for_speed_check_sec)
    result: List[PlayerTrackRow] = []
    for seg in segments:
        if method == "ema":
            result.extend(_smooth_segment_ema(seg, config.ema_alpha))
        else:
            result.extend(_smooth_segment_median(seg, config.median_window))
    return result


def filter_and_smooth_tracks(
    rows: List[PlayerTrackRow],
    config: Optional[HeatmapConfig] = None,
) -> FilteredTracks:
    """Filter player tracks to the target window, reject jump outliers, and smooth trajectories.

    Steps:
        1. Keep finite rows with `time_sec` in `[start_sec, start_sec + duration_sec]`
           and `score >= min_confidence` and valid `player_side`.
        2. Split into `"far"` and `"near"` streams sorted by `(frame_idx, time_sec)`.
        3. Drop outlier jumps where `distance_m / dt > max_speed_mps`
           (when `0 < dt <= max_dt_for_speed_check_sec`).
        4. Smooth `(court_x_m, court_y_m)` using `config.smooth_method`.
        5. Compute observed duration and emit a warning if shorter than 95% of `duration_sec`.

    Args:
        rows: Raw `PlayerTrackRow` observations (e.g. from `read_tracks_csv`).
        config: Optional `HeatmapConfig`. Defaults to `get_default_heatmap_config()`.

    Returns:
        `FilteredTracks` containing cleaned combined, far, and near trajectories plus metadata.
    """
    cfg = config if config is not None else get_default_heatmap_config()
    window_start = float(cfg.start_sec)
    target_duration = float(cfg.duration_sec)
    window_end = window_start + target_duration
    num_raw_rows = len(rows)

    buckets: Dict[str, List[PlayerTrackRow]] = {side: [] for side in VALID_PLAYER_SIDES}
    for row in rows:
        if not _is_finite_row(row):
            continue
        side = str(row.player_side).strip().lower()
        if side not in buckets:
            continue
        if not (window_start <= row.time_sec <= window_end):
            continue
        if row.score < cfg.min_confidence:
            continue
        buckets[side].append(row)

    side_smoothed: Dict[str, List[PlayerTrackRow]] = {}
    total_removed_outliers = 0

    for side in VALID_PLAYER_SIDES:
        sorted_side = sorted(buckets[side], key=lambda r: (r.frame_idx, r.time_sec))
        deduped, removed = _remove_speed_outliers(
            sorted_side,
            max_speed_mps=cfg.max_speed_mps,
            max_dt_for_speed_check_sec=cfg.max_dt_for_speed_check_sec,
        )
        total_removed_outliers += removed
        side_smoothed[side] = _smooth_side_rows(deduped, cfg)

    far_rows = side_smoothed["far"]
    near_rows = side_smoothed["near"]
    all_rows = sorted(
        far_rows + near_rows,
        key=lambda r: (r.frame_idx, r.time_sec, r.player_side),
    )

    if all_rows:
        times = [r.time_sec for r in all_rows]
        actual_duration = float(max(times) - min(times))
    else:
        actual_duration = 0.0

    is_shorter = actual_duration < (target_duration * _MIN_TARGET_COVERAGE_RATIO)
    if is_shorter:
        warnings.warn(
            f"Observed track duration ({actual_duration:.1f}s) is shorter than "
            f"target window ({target_duration:.1f}s / {target_duration / 60.0:.1f} min). "
            "Statistics will still be computed on the available data.",
            UserWarning,
            stacklevel=2,
        )

    return FilteredTracks(
        rows=all_rows,
        far_rows=far_rows,
        near_rows=near_rows,
        window_start_sec=window_start,
        window_end_sec=window_end,
        actual_duration_sec=actual_duration,
        num_raw_rows=num_raw_rows,
        num_removed_outliers=total_removed_outliers,
        is_shorter_than_target=is_shorter,
    )


def _compute_side_stats(
    rows: List[PlayerTrackRow],
    config: HeatmapConfig,
) -> SideActivityStats:
    """Compute spatial zone percentages and kinematic metrics for one player side."""
    n = len(rows)
    if n == 0:
        return SideActivityStats(
            num_samples=0,
            total_distance_m=0.0,
            avg_speed_mps=0.0,
            front_court_pct=0.0,
            mid_court_pct=0.0,
            back_court_pct=0.0,
            left_half_pct=0.0,
            right_half_pct=0.0,
            mean_x_m=0.0,
            mean_y_m=0.0,
        )

    total_distance = 0.0
    total_valid_dt = 0.0
    max_dt = float(config.max_dt_for_speed_check_sec)

    for prev, curr in zip(rows[:-1], rows[1:]):
        dt = curr.time_sec - prev.time_sec
        if 0.0 < dt <= max_dt:
            total_distance += math.hypot(
                curr.court_x_m - prev.court_x_m,
                curr.court_y_m - prev.court_y_m,
            )
            total_valid_dt += dt

    avg_speed = (total_distance / total_valid_dt) if total_valid_dt > 0.0 else 0.0

    front_count = 0
    mid_count = 0
    back_count = 0
    left_count = 0
    right_count = 0
    sum_x = 0.0
    sum_y = 0.0

    for r in rows:
        dist_from_net = abs(r.court_y_m - NET_Y_M)
        if dist_from_net <= FRONT_COURT_DIST_M:
            front_count += 1
        elif dist_from_net <= MID_COURT_DIST_M:
            mid_count += 1
        else:
            back_count += 1

        if r.court_x_m < _CENTER_X_M:
            left_count += 1
        else:
            right_count += 1

        sum_x += r.court_x_m
        sum_y += r.court_y_m

    inv_n = 100.0 / float(n)
    return SideActivityStats(
        num_samples=n,
        total_distance_m=round(total_distance, 3),
        avg_speed_mps=round(avg_speed, 3),
        front_court_pct=round(front_count * inv_n, 2),
        mid_court_pct=round(mid_count * inv_n, 2),
        back_court_pct=round(back_count * inv_n, 2),
        left_half_pct=round(left_count * inv_n, 2),
        right_half_pct=round(right_count * inv_n, 2),
        mean_x_m=round(sum_x / float(n), 3),
        mean_y_m=round(sum_y / float(n), 3),
    )


def compute_activity_stats(
    filtered: FilteredTracks,
    config: Optional[HeatmapConfig] = None,
) -> HeatmapStatsPayload:
    """Compute BWF court-zone activity statistics for both `"far"` and `"near"` players.

    Zone definitions (distance from net `y = 6.70m`):
        - Front court (net zone): `|y - 6.70| <= 1.98m`
        - Mid court:              `1.98m < |y - 6.70| <= 4.50m`
        - Back court:             `|y - 6.70| > 4.50m`
    """
    cfg = config if config is not None else get_default_heatmap_config()
    far_stats = _compute_side_stats(filtered.far_rows, cfg)
    near_stats = _compute_side_stats(filtered.near_rows, cfg)

    return HeatmapStatsPayload(
        window_start_sec=round(float(filtered.window_start_sec), 3),
        window_end_sec=round(float(filtered.window_end_sec), 3),
        target_duration_sec=round(float(cfg.duration_sec), 3),
        actual_duration_sec=round(float(filtered.actual_duration_sec), 3),
        is_shorter_than_target=bool(filtered.is_shorter_than_target),
        num_raw_rows=int(filtered.num_raw_rows),
        num_kept_rows=len(filtered.rows),
        num_removed_outliers=int(filtered.num_removed_outliers),
        far=far_stats,
        near=near_stats,
    )


def save_stats_json(
    stats: HeatmapStatsPayload,
    out_path: Union[Path, str],
) -> Path:
    """Serialize `HeatmapStatsPayload` as formatted UTF-8 JSON."""
    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(stats, fh, indent=2, ensure_ascii=False)
    return path


def _build_arg_parser() -> argparse.ArgumentParser:
    defaults = get_default_heatmap_config()
    parser = argparse.ArgumentParser(
        description="Filter & smooth badminton player tracks and export stats_summary.json."
    )
    parser.add_argument(
        "--tracks",
        type=Path,
        required=True,
        help="Path to input player tracks CSV (*_player_tracks.csv).",
    )
    parser.add_argument(
        "--start-sec",
        type=float,
        default=defaults.start_sec,
        help=f"Window start time in seconds (default: {defaults.start_sec}).",
    )
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=defaults.duration_sec,
        help=f"Window duration in seconds (default: {defaults.duration_sec} / 10 min).",
    )
    parser.add_argument(
        "--min-confidence",
        type=float,
        default=defaults.min_confidence,
        help=f"Minimum detection score threshold (default: {defaults.min_confidence}).",
    )
    parser.add_argument(
        "--max-speed-mps",
        type=float,
        default=defaults.max_speed_mps,
        help=f"Maximum plausible player speed in m/s (default: {defaults.max_speed_mps}).",
    )
    parser.add_argument(
        "--smooth-method",
        type=str,
        choices=("ema", "median", "none"),
        default=defaults.smooth_method,
        help=f"Trajectory smoothing method (default: {defaults.smooth_method}).",
    )
    parser.add_argument(
        "--ema-alpha",
        type=float,
        default=defaults.ema_alpha,
        help=f"EMA smoothing factor in [0, 1] (default: {defaults.ema_alpha}).",
    )
    parser.add_argument(
        "--median-window",
        type=int,
        default=defaults.median_window,
        help=f"Odd window size for median smoothing (default: {defaults.median_window}).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=defaults.output_dir / "stats_summary.json",
        help="Output path for stats_summary.json.",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    config = HeatmapConfig(
        start_sec=args.start_sec,
        duration_sec=args.duration_sec,
        min_confidence=args.min_confidence,
        max_speed_mps=args.max_speed_mps,
        smooth_method=args.smooth_method,
        ema_alpha=args.ema_alpha,
        median_window=args.median_window,
    )

    rows = _read_tracks_csv_local(args.tracks)
    filtered = filter_and_smooth_tracks(rows, config=config)
    stats = compute_activity_stats(filtered, config=config)
    saved_path = save_stats_json(stats, args.out_json)

    print(
        f"[filter] Loaded {stats['num_raw_rows']} rows -> kept {stats['num_kept_rows']} "
        f"(removed {stats['num_removed_outliers']} speed outliers, "
        f"window={stats['window_start_sec']:.1f}-{stats['window_end_sec']:.1f}s, "
        f"observed={stats['actual_duration_sec']:.1f}s)."
    )
    if stats["is_shorter_than_target"]:
        print(
            f"[WARNING] Video/tracks duration ({stats['actual_duration_sec']:.1f}s) is shorter "
            f"than target ({stats['target_duration_sec']:.1f}s / "
            f"{stats['target_duration_sec'] / 60.0:.1f} min)."
        )
    for side in VALID_PLAYER_SIDES:
        s = stats[side]
        print(
            f"  [{side.upper()}] samples={s['num_samples']}, dist={s['total_distance_m']:.2f}m, "
            f"avg_speed={s['avg_speed_mps']:.2f}m/s | "
            f"front={s['front_court_pct']:.1f}%, mid={s['mid_court_pct']:.1f}%, "
            f"back={s['back_court_pct']:.1f}%"
        )
    print(f"[filter] Saved statistics JSON to {saved_path}")


if __name__ == "__main__":
    main()
