"""Sub-pixel keypoint decoding, RANSAC Homography estimation, and BWF court visualization.

Implements the `HomographyModuleSpec` contract defined in `configs/court_config.py`:
- `decode_heatmaps`: Extract 30 sub-pixel keypoint coordinates from stride-4 heatmaps.
- `estimate_homography`: Compute planar Homography between image pixels and BWF court
  meters (6.10m x 13.40m) using OpenCV RANSAC with pixel-space reprojection threshold.
- `aggregate_video_homography`: Fixed-camera consensus Homography via per-keypoint median.
- `image_points_to_court` / `court_points_to_image`: Project 2D points via Homography.
- `draw_court_overlay`: Render the BWF court wireframe, net line, and 4 outer corners.
- `warp_court_topdown`: Warp a broadcast frame to a metric top-down court canvas.
"""

from __future__ import annotations

from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

from configs.court_config import (
    COURT_KEYPOINTS_METERS,
    COURT_LINE_KEYPOINT_PAIRS,
    CourtConfig,
    HomographyResult,
    KeypointPrediction,
    NET_LINE_METERS,
    NUM_KEYPOINTS,
    OUTER_CORNERS_METERS,
    get_default_config,
    meters_to_topdown_px,
)

# Corner labels matching OUTER_CORNER_INDICES = (0, 3, 2, 1) -> [TL, TR, BR, BL]
_CORNER_LABELS: Tuple[str, str, str, str] = ("TL", "TR", "BR", "BL")


def _to_numpy_heatmaps(heatmaps: Union[np.ndarray, "object"]) -> np.ndarray:
    """Convert a numpy array or torch.Tensor heatmap batch/sample to float32 (K, H, W)."""
    if hasattr(heatmaps, "detach"):
        arr = heatmaps.detach().cpu().numpy()
    else:
        arr = np.asarray(heatmaps)

    arr = np.asarray(arr, dtype=np.float32)
    if arr.ndim == 4 and arr.shape[0] == 1:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError(
            f"Expected heatmaps of shape (K, H, W) or (1, K, H, W), got {arr.shape}."
        )
    if arr.shape[0] != NUM_KEYPOINTS:
        raise ValueError(
            f"Expected {NUM_KEYPOINTS} keypoint heatmap channels, got {arr.shape[0]}."
        )
    return arr


def _subpixel_quadratic_offset(v_prev: float, v_curr: float, v_next: float) -> float:
    """Estimate 1D sub-pixel peak offset in [-0.5, 0.5] via log-parabolic interpolation.

    For a 2D Gaussian heatmap, `log(hm)` is an exact quadratic around the peak.
    Falls back to linear parabolic interpolation if values are non-positive, and
    clamps the offset to [-0.5, 0.5] for numerical stability on noisy heatmaps.
    """
    eps = 1e-6
    if v_prev > eps and v_curr > eps and v_next > eps:
        a = float(np.log(v_prev))
        b = float(np.log(v_curr))
        c = float(np.log(v_next))
    else:
        a, b, c = v_prev, v_curr, v_next

    denom = a - 2.0 * b + c
    if denom >= -1e-12:
        return 0.0

    offset = 0.5 * (a - c) / denom
    if not np.isfinite(offset):
        return 0.0
    return float(np.clip(offset, -0.5, 0.5))


def decode_heatmaps(
    heatmaps: Union[np.ndarray, "object"],
    orig_size: Tuple[int, int],
    conf_threshold: float = 0.35,
    subpixel: bool = True,
) -> KeypointPrediction:
    """Decode 30 keypoint heatmaps into sub-pixel coordinates in original image space.

    Args:
        heatmaps: `np.ndarray` or `torch.Tensor` of shape `(30, H_hm, W_hm)` with
            probabilities in `[0.0, 1.0]`.
        orig_size: `(orig_h, orig_w)` of the target image.
        conf_threshold: Minimum peak score in `[0.0, 1.0]` to mark a keypoint valid.
        subpixel: If True, refine each integer argmax using 1D log-quadratic
            interpolation along X and Y within the 3x3 neighborhood.

    Returns:
        `KeypointPrediction` with coordinates in original image pixels `(x, y)`.
    """
    hm = _to_numpy_heatmaps(heatmaps)
    num_kps, h_hm, w_hm = hm.shape
    orig_h, orig_w = int(orig_size[0]), int(orig_size[1])
    if orig_h <= 0 or orig_w <= 0:
        raise ValueError(f"orig_size must be positive (h, w), got {orig_size}.")

    scale_x = float(orig_w) / float(w_hm)
    scale_y = float(orig_h) / float(h_hm)

    keypoints_xy = np.zeros((num_kps, 2), dtype=np.float32)
    scores = np.zeros((num_kps,), dtype=np.float32)

    for k in range(num_kps):
        channel = hm[k]
        flat_idx = int(np.argmax(channel))
        py, px = divmod(flat_idx, w_hm)
        peak_val = float(channel[py, px])
        scores[k] = peak_val if np.isfinite(peak_val) else 0.0

        dx = 0.0
        dy = 0.0
        if subpixel and scores[k] > 0.0:
            if 1 <= px < w_hm - 1:
                dx = _subpixel_quadratic_offset(
                    float(channel[py, px - 1]),
                    float(channel[py, px]),
                    float(channel[py, px + 1]),
                )
            if 1 <= py < h_hm - 1:
                dy = _subpixel_quadratic_offset(
                    float(channel[py - 1, px]),
                    float(channel[py, px]),
                    float(channel[py + 1, px]),
                )

        keypoints_xy[k, 0] = (float(px) + dx) * scale_x
        keypoints_xy[k, 1] = (float(py) + dy) * scale_y

    valid_mask = np.isfinite(scores) & (scores >= float(conf_threshold))
    return KeypointPrediction(
        keypoints_xy=keypoints_xy,
        scores=scores,
        valid_mask=valid_mask,
    )


def _apply_homography(points: np.ndarray, H: np.ndarray) -> np.ndarray:
    """Apply a 3x3 homography matrix `H` to 2D points `(N, 2)` or `(2,)`."""
    pts = np.asarray(points, dtype=np.float64)
    single_point = pts.ndim == 1
    if single_point:
        if pts.shape != (2,):
            raise ValueError(f"Expected point of shape (2,), got {pts.shape}.")
        pts = pts.reshape(1, 2)
    elif pts.ndim != 2 or pts.shape[1] != 2:
        raise ValueError(f"Expected points of shape (N, 2), got {pts.shape}.")

    if pts.shape[0] == 0:
        return np.empty((0, 2), dtype=np.float32)

    H_64 = np.asarray(H, dtype=np.float64)
    if H_64.shape != (3, 3):
        raise ValueError(f"Expected 3x3 homography matrix, got {H_64.shape}.")

    ones = np.ones((pts.shape[0], 1), dtype=np.float64)
    homog = np.hstack([pts, ones])  # (N, 3)
    projected = homog @ H_64.T      # (N, 3)

    w = projected[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(np.abs(w) > 1e-12, projected[:, :2] / w, np.nan)

    out_f32 = out.astype(np.float32)
    return out_f32[0] if single_point else out_f32


def image_points_to_court(
    points_xy: np.ndarray,
    H_img_to_court: np.ndarray,
) -> np.ndarray:
    """Project `(N, 2)` image pixel coordinates -> `(N, 2)` BWF court meters `(x_m, y_m)`."""
    return _apply_homography(points_xy, H_img_to_court)


def court_points_to_image(
    points_m: np.ndarray,
    H_court_to_img: np.ndarray,
) -> np.ndarray:
    """Project `(N, 2)` BWF court meters `(x_m, y_m)` -> `(N, 2)` image pixel coordinates."""
    return _apply_homography(points_m, H_court_to_img)


def _invalid_homography_result() -> HomographyResult:
    """Construct a standard failed `HomographyResult`."""
    return HomographyResult(
        H_img_to_court=None,
        H_court_to_img=None,
        inlier_mask=np.zeros((NUM_KEYPOINTS,), dtype=bool),
        num_inliers=0,
        reproj_error_px=float("inf"),
        corners_img=None,
        is_valid=False,
    )


def _normalize_homography(H: np.ndarray) -> np.ndarray:
    """Normalize a 3x3 homography matrix so H[2, 2] == 1.0 when non-zero."""
    H_out = np.asarray(H, dtype=np.float64).copy()
    if abs(H_out[2, 2]) > 1e-12:
        H_out /= H_out[2, 2]
    return H_out


def _corners_in_front_of_camera(H_court_to_img: np.ndarray) -> bool:
    """Verify all 4 outer court corners share the same homogeneous w-sign (no vanishing-line split)."""
    ones = np.ones((OUTER_CORNERS_METERS.shape[0], 1), dtype=np.float64)
    homog = np.hstack([OUTER_CORNERS_METERS.astype(np.float64), ones])
    w = (homog @ H_court_to_img.T)[:, 2]
    if not np.all(np.isfinite(w)) or np.any(np.abs(w) <= 1e-9):
        return False
    return bool(np.all(w > 0.0) or np.all(w < 0.0))


def estimate_homography(
    pred: KeypointPrediction,
    config: Optional[CourtConfig] = None,
) -> HomographyResult:
    """Estimate planar Homography between image pixels and BWF court meters via RANSAC.

    Note on OpenCV RANSAC threshold units:
        `cv2.findHomography(src, dst, cv2.RANSAC, thresh)` evaluates reprojection error
        in the `dst` coordinate space. We therefore estimate `H_court_to_img` with
        `src = court_meters` and `dst = image_pixels` so `config.ransac_reproj_thresh_px`
        is applied strictly in original image pixels, then invert to obtain `H_img_to_court`.

    Args:
        pred: Decoded 30-keypoint prediction in original image pixel coordinates.
        config: `CourtConfig` instance (defaults to `get_default_config()`).

    Returns:
        `HomographyResult` with both forward/inverse matrices, inlier mask,
        mean pixel reprojection error, 4 projected outer corners, and validity flag.
    """
    cfg = config if config is not None else get_default_config()

    valid_indices = np.flatnonzero(
        np.asarray(pred.valid_mask, dtype=bool)
        & np.all(np.isfinite(pred.keypoints_xy), axis=1)
    )
    if valid_indices.size < 4:
        return _invalid_homography_result()

    src_court_pts = COURT_KEYPOINTS_METERS[valid_indices].astype(np.float64)
    dst_img_pts = np.asarray(pred.keypoints_xy[valid_indices], dtype=np.float64)

    H_court_to_img, ransac_mask = cv2.findHomography(
        src_court_pts,
        dst_img_pts,
        method=cv2.RANSAC,
        ransacReprojThreshold=float(cfg.ransac_reproj_thresh_px),
    )

    if (
        H_court_to_img is None
        or ransac_mask is None
        or not np.all(np.isfinite(H_court_to_img))
    ):
        return _invalid_homography_result()

    H_court_to_img = _normalize_homography(H_court_to_img)

    try:
        H_img_to_court = _normalize_homography(np.linalg.inv(H_court_to_img))
    except np.linalg.LinAlgError:
        return _invalid_homography_result()

    if not np.all(np.isfinite(H_img_to_court)):
        return _invalid_homography_result()

    inlier_mask = np.zeros((NUM_KEYPOINTS,), dtype=bool)
    inlier_flags = ransac_mask.ravel().astype(bool)
    inlier_mask[valid_indices[inlier_flags]] = True
    num_inliers = int(inlier_mask.sum())

    if num_inliers == 0:
        return _invalid_homography_result()

    reproj_img_pts = court_points_to_image(
        COURT_KEYPOINTS_METERS[inlier_mask], H_court_to_img
    )
    errors_px = np.linalg.norm(
        reproj_img_pts - pred.keypoints_xy[inlier_mask], axis=1
    )
    reproj_error_px = (
        float(np.mean(errors_px))
        if np.all(np.isfinite(errors_px))
        else float("inf")
    )

    corners_img = court_points_to_image(OUTER_CORNERS_METERS, H_court_to_img)
    corners_ok = (
        corners_img is not None
        and corners_img.shape == (4, 2)
        and bool(np.all(np.isfinite(corners_img)))
        and _corners_in_front_of_camera(H_court_to_img)
    )

    is_valid = (
        num_inliers >= int(cfg.min_homography_inliers)
        and reproj_error_px <= float(cfg.max_reproj_error_px)
        and corners_ok
    )

    return HomographyResult(
        H_img_to_court=H_img_to_court,
        H_court_to_img=H_court_to_img,
        inlier_mask=inlier_mask,
        num_inliers=num_inliers,
        reproj_error_px=reproj_error_px,
        corners_img=corners_img if corners_ok else None,
        is_valid=is_valid,
    )


def aggregate_video_homography(
    predictions: List[KeypointPrediction],
    config: Optional[CourtConfig] = None,
) -> HomographyResult:
    """Compute a consensus Homography across multiple frames of a fixed-camera video.

    For each of the 30 keypoints, takes the elementwise median `(x, y)` and median
    confidence across all frames where `score >= config.conf_threshold`, then
    estimates the Homography with `estimate_homography`.
    """
    cfg = config if config is not None else get_default_config()
    if not predictions:
        return _invalid_homography_result()

    all_xy = np.stack([p.keypoints_xy for p in predictions], axis=0)   # (T, 30, 2)
    all_scores = np.stack([p.scores for p in predictions], axis=0)     # (T, 30)

    median_xy = np.zeros((NUM_KEYPOINTS, 2), dtype=np.float32)
    median_scores = np.zeros((NUM_KEYPOINTS,), dtype=np.float32)
    valid_mask = np.zeros((NUM_KEYPOINTS,), dtype=bool)

    for k in range(NUM_KEYPOINTS):
        kp_scores = all_scores[:, k]
        accepted = np.isfinite(kp_scores) & (kp_scores >= float(cfg.conf_threshold))
        if np.any(accepted):
            median_xy[k] = np.median(all_xy[accepted, k, :], axis=0).astype(np.float32)
            median_scores[k] = float(np.median(kp_scores[accepted]))
            valid_mask[k] = True
        else:
            finite_scores = kp_scores[np.isfinite(kp_scores)]
            median_scores[k] = float(np.median(finite_scores)) if finite_scores.size > 0 else 0.0
            valid_mask[k] = False

    consensus_pred = KeypointPrediction(
        keypoints_xy=median_xy,
        scores=median_scores,
        valid_mask=valid_mask,
    )
    return estimate_homography(consensus_pred, cfg)


def _safe_int_point(pt: np.ndarray, limit: int = 100000) -> Optional[Tuple[int, int]]:
    """Safely convert a 2D float point to an integer (x, y) tuple for OpenCV drawing."""
    if not np.all(np.isfinite(pt)):
        return None
    x = float(pt[0])
    y = float(pt[1])
    if abs(x) > limit or abs(y) > limit:
        return None
    return (int(round(x)), int(round(y)))


def draw_court_overlay(
    frame_bgr: np.ndarray,
    homography: HomographyResult,
    pred: Optional[KeypointPrediction] = None,
    config: Optional[CourtConfig] = None,
) -> np.ndarray:
    """Draw the reprojected BWF court wireframe (6.1m x 13.4m), net line, and 4 corners.

    Args:
        frame_bgr: Input OpenCV BGR uint8 image `(H, W, 3)`.
        homography: Estimated `HomographyResult`.
        pred: Optional `KeypointPrediction` to visualize raw detected keypoints
            (inliers vs outliers).
        config: Optional `CourtConfig` (unused currently, kept for contract parity).

    Returns:
        Annotated copy of `frame_bgr`.
    """
    _ = config
    vis = frame_bgr.copy()

    if homography.is_valid and homography.H_court_to_img is not None:
        proj_kps = court_points_to_image(
            COURT_KEYPOINTS_METERS, homography.H_court_to_img
        )

        # Draw BWF court lines (outer doubles boundary thicker than interior lines)
        for seg_idx, (i, j) in enumerate(COURT_LINE_KEYPOINT_PAIRS):
            p1 = _safe_int_point(proj_kps[i])
            p2 = _safe_int_point(proj_kps[j])
            if p1 is not None and p2 is not None:
                is_outer = seg_idx < 4
                color = (0, 255, 0) if is_outer else (0, 215, 110)
                thickness = 2 if is_outer else 1
                cv2.line(vis, p1, p2, color, thickness, lineType=cv2.LINE_AA)

        # Draw net line at y = 6.70m
        net_pts = court_points_to_image(NET_LINE_METERS, homography.H_court_to_img)
        n1 = _safe_int_point(net_pts[0])
        n2 = _safe_int_point(net_pts[1])
        if n1 is not None and n2 is not None:
            cv2.line(vis, n1, n2, (0, 255, 255), 2, lineType=cv2.LINE_AA)

        # Draw 4 outer corners [TL, TR, BR, BL]
        corners = (
            homography.corners_img
            if homography.corners_img is not None
            else court_points_to_image(OUTER_CORNERS_METERS, homography.H_court_to_img)
        )
        for idx, label in enumerate(_CORNER_LABELS):
            cpt = _safe_int_point(corners[idx])
            if cpt is not None:
                cv2.circle(vis, cpt, 6, (255, 255, 255), -1, lineType=cv2.LINE_AA)
                cv2.circle(vis, cpt, 4, (0, 0, 255), -1, lineType=cv2.LINE_AA)
                cv2.putText(
                    vis,
                    label,
                    (cpt[0] + 6, cpt[1] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 0, 255),
                    2,
                    lineType=cv2.LINE_AA,
                )

        status_text = (
            f"Court OK | inliers: {homography.num_inliers}/{NUM_KEYPOINTS} "
            f"| err: {homography.reproj_error_px:.2f}px"
        )
        status_color = (0, 255, 0)
    else:
        status_text = (
            f"Court INVALID | inliers: {homography.num_inliers}/{NUM_KEYPOINTS}"
        )
        status_color = (0, 0, 255)

    # Optionally overlay detected keypoints (inliers = cyan, outliers = orange-red)
    if pred is not None:
        for k in range(NUM_KEYPOINTS):
            if not pred.valid_mask[k]:
                continue
            kpt = _safe_int_point(pred.keypoints_xy[k])
            if kpt is None:
                continue
            is_inlier = bool(homography.inlier_mask[k]) if homography.is_valid else False
            dot_color = (255, 220, 0) if is_inlier else (0, 128, 255)
            cv2.circle(vis, kpt, 3, dot_color, -1, lineType=cv2.LINE_AA)

    # Status HUD banner
    cv2.putText(
        vis,
        status_text,
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (0, 0, 0),
        3,
        lineType=cv2.LINE_AA,
    )
    cv2.putText(
        vis,
        status_text,
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        status_color,
        1,
        lineType=cv2.LINE_AA,
    )

    return vis


def get_topdown_homography(
    homography: HomographyResult,
    config: Optional[CourtConfig] = None,
) -> Optional[np.ndarray]:
    """Build the 3x3 matrix mapping image pixels -> top-down canvas pixels."""
    if not homography.is_valid or homography.H_img_to_court is None:
        return None
    cfg = config if config is not None else get_default_config()
    scale = float(cfg.topdown_scale_px_per_m)
    pad_px = float(cfg.topdown_padding_m) * scale
    T_court_to_canvas = np.array(
        [
            [scale, 0.0, pad_px],
            [0.0, scale, pad_px],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return T_court_to_canvas @ np.asarray(homography.H_img_to_court, dtype=np.float64)


def draw_topdown_court_lines(
    canvas_bgr: np.ndarray,
    config: Optional[CourtConfig] = None,
    line_color: Tuple[int, int, int] = (0, 255, 0),
    net_color: Tuple[int, int, int] = (0, 255, 255),
) -> np.ndarray:
    """Overlay BWF 6.10m x 13.40m court lines and net on a top-down canvas copy."""
    cfg = config if config is not None else get_default_config()
    vis = canvas_bgr.copy()

    kps_px = meters_to_topdown_px(COURT_KEYPOINTS_METERS, cfg)
    for seg_idx, (i, j) in enumerate(COURT_LINE_KEYPOINT_PAIRS):
        p1 = _safe_int_point(kps_px[i])
        p2 = _safe_int_point(kps_px[j])
        if p1 is not None and p2 is not None:
            thickness = 2 if seg_idx < 4 else 1
            cv2.line(vis, p1, p2, line_color, thickness, lineType=cv2.LINE_AA)

    net_px = meters_to_topdown_px(NET_LINE_METERS, cfg)
    n1 = _safe_int_point(net_px[0])
    n2 = _safe_int_point(net_px[1])
    if n1 is not None and n2 is not None:
        cv2.line(vis, n1, n2, net_color, 2, lineType=cv2.LINE_AA)

    return vis


def warp_court_topdown(
    frame_bgr: np.ndarray,
    homography: HomographyResult,
    config: Optional[CourtConfig] = None,
    draw_lines: bool = True,
) -> np.ndarray:
    """Warp `frame_bgr` onto the metric top-down court canvas (`config.topdown_canvas_size`).

    Args:
        frame_bgr: Input OpenCV BGR uint8 image `(H, W, 3)`.
        homography: Estimated `HomographyResult`.
        config: `CourtConfig` instance (defaults to `get_default_config()`).
        draw_lines: If True, overlays crisp BWF court lines & net on the warped canvas.

    Returns:
        Top-down BGR uint8 image of shape `(canvas_h, canvas_w, 3)`.
    """
    cfg = config if config is not None else get_default_config()
    canvas_w, canvas_h = cfg.topdown_canvas_size

    H_img_to_canvas = get_topdown_homography(homography, cfg)
    if H_img_to_canvas is None:
        blank = np.full((canvas_h, canvas_w, 3), 24, dtype=np.uint8)
        if draw_lines:
            blank = draw_topdown_court_lines(blank, cfg, line_color=(80, 80, 80))
        cv2.putText(
            blank,
            "Homography INVALID",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 0, 255),
            2,
            lineType=cv2.LINE_AA,
        )
        return blank

    warped = cv2.warpPerspective(
        frame_bgr,
        H_img_to_canvas,
        (canvas_w, canvas_h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(20, 20, 20),
    )

    if draw_lines:
        warped = draw_topdown_court_lines(warped, cfg)

    return warped
