"""Central configuration and module interface contracts for Phase 1: Court Detection & Homography.

All Phase 1 modules (`src/court/*.py`, `scripts/run_court_video.py`) and downstream
Phase 2/3 modules (`src/player/`, `src/heatmap/`) MUST import constants, paths,
court geometry, and shared data structures from this file to guarantee format consistency.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Protocol, Tuple, TypedDict

import numpy as np

if TYPE_CHECKING:
    import torch
    from torch.utils.data import DataLoader


# BWF standard court geometry (6.10m x 13.40m, 30 keypoints)
# Coordinate system in meters (top-down view):
#   - Origin (0.0, 0.0) = Far-Left outer doubles corner (keypoint 0)
#   - X-axis: left -> right across court width  [0.00, 6.10] m
#       Vertical lines: x = 0.00 (L doubles), 0.46 (L singles), 3.05 (center),
#                           5.64 (R singles), 6.10 (R doubles)
#   - Y-axis: far -> near along court length    [0.00, 13.40] m
#       Horizontal lines: y = 0.00 (far baseline), 0.76 (far doubles long service),
#                             4.72 (far short service), [6.70 = net],
#                             8.68 (near short service), 12.64 (near doubles long service),
#                             13.40 (near baseline)
#
# Verified against all 779 annotations in `data/court/train/_annotations.coco.json`
# (median RANSAC reprojection error = 0.79 px across all 30 keypoints).

COURT_WIDTH_M: float = 6.10
COURT_LENGTH_M: float = 13.40
NET_Y_M: float = 6.70
NUM_KEYPOINTS: int = 30

# Shape: (30, 2), dtype: float32, columns: (x_m, y_m)
# Index strictly matches COCO `keypoints` order (`new-point-0` .. `new-point-29`).
COURT_KEYPOINTS_METERS: np.ndarray = np.array(
    [
        [0.00, 0.00],   # 0:  Far baseline - Left doubles (TL outer corner)
        [0.00, 13.40],  # 1:  Near baseline - Left doubles (BL outer corner)
        [6.10, 13.40],  # 2:  Near baseline - Right doubles (BR outer corner)
        [6.10, 0.00],   # 3:  Far baseline - Right doubles (TR outer corner)
        [0.00, 0.76],   # 4:  Far doubles long service - Left doubles
        [0.00, 4.72],   # 5:  Far short service - Left doubles
        [0.00, 8.68],   # 6:  Near short service - Left doubles
        [0.00, 12.64],  # 7:  Near doubles long service - Left doubles
        [0.46, 0.00],   # 8:  Far baseline - Left singles
        [3.05, 0.00],   # 9:  Far baseline - Center
        [5.64, 0.00],   # 10: Far baseline - Right singles
        [0.46, 0.76],   # 11: Far doubles long service - Left singles
        [3.05, 0.76],   # 12: Far doubles long service - Center
        [5.64, 0.76],   # 13: Far doubles long service - Right singles
        [6.10, 0.76],   # 14: Far doubles long service - Right doubles
        [6.10, 4.72],   # 15: Far short service - Right doubles
        [6.10, 8.68],   # 16: Near short service - Right doubles
        [6.10, 12.64],  # 17: Near doubles long service - Right doubles
        [3.05, 4.72],   # 18: Far short service - Center
        [5.64, 4.72],   # 19: Far short service - Right singles
        [5.64, 8.68],   # 20: Near short service - Right singles
        [5.64, 12.64],  # 21: Near doubles long service - Right singles
        [5.64, 13.40],  # 22: Near baseline - Right singles
        [0.46, 13.40],  # 23: Near baseline - Left singles
        [3.05, 13.40],  # 24: Near baseline - Center
        [3.05, 12.64],  # 25: Near doubles long service - Center
        [0.46, 12.64],  # 26: Near doubles long service - Left singles
        [0.46, 8.68],   # 27: Near short service - Left singles
        [3.05, 8.68],   # 28: Near short service - Center
        [0.46, 4.72],   # 29: Far short service - Left singles
    ],
    dtype=np.float32,
)

# 4 outer corners in clockwise order: [TL, TR, BR, BL]
OUTER_CORNER_INDICES: Tuple[int, int, int, int] = (0, 3, 2, 1)
OUTER_CORNERS_METERS: np.ndarray = COURT_KEYPOINTS_METERS[list(OUTER_CORNER_INDICES)].copy()

# Symmetric left-right keypoint index pairs for horizontal-flip augmentation.
# Center-line keypoints (9, 12, 18, 28, 25, 24) stay unchanged on horizontal flip.
HORIZONTAL_FLIP_PAIRS: Tuple[Tuple[int, int], ...] = (
    (0, 3),    # y = 0.00  outer
    (8, 10),   # y = 0.00  singles
    (4, 14),   # y = 0.76  outer
    (11, 13),  # y = 0.76  singles
    (5, 15),   # y = 4.72  outer
    (29, 19),  # y = 4.72  singles
    (6, 16),   # y = 8.68  outer
    (27, 20),  # y = 8.68  singles
    (7, 17),   # y = 12.64 outer
    (26, 21),  # y = 12.64 singles
    (1, 2),    # y = 13.40 outer
    (23, 22),  # y = 13.40 singles
)

# Clean court line segments expressed as (kp_start_idx, kp_end_idx) for visualization.
COURT_LINE_KEYPOINT_PAIRS: Tuple[Tuple[int, int], ...] = (
    # Outer doubles boundary
    (0, 3),
    (3, 2),
    (2, 1),
    (1, 0),
    # Singles sidelines
    (8, 23),
    (10, 22),
    # Doubles long service lines
    (4, 14),
    (7, 17),
    # Short service lines
    (5, 15),
    (6, 16),
    # Center service lines (far half and near half)
    (9, 18),
    (28, 24),
)

# Net line endpoints in court meters: [(0.0, 6.70), (6.10, 6.70)]
NET_LINE_METERS: np.ndarray = np.array(
    [[0.00, NET_Y_M], [COURT_WIDTH_M, NET_Y_M]], dtype=np.float32
)

# ImageNet normalization constants (for ResNet34 encoder)
IMAGENET_MEAN: Tuple[float, float, float] = (0.485, 0.456, 0.406)
IMAGENET_STD: Tuple[float, float, float] = (0.229, 0.224, 0.225)


PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent


@dataclass
class CourtConfig:
    """Single source of truth for paths, model dimensions, training, and Homography params."""

    # --- Paths ---
    project_root: Path = PROJECT_ROOT
    data_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "court")
    coco_ann_filename: str = "_annotations.coco.json"
    video_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "data" / "videos")
    default_video_path: Path = field(
        default_factory=lambda: PROJECT_ROOT / "data" / "videos" / "demo1.mp4"
    )
    output_dir: Path = field(default_factory=lambda: PROJECT_ROOT / "outputs" / "court")

    # --- Input & Heatmap Geometry ---
    # ResNet34-UNet takes (B, 3, 512, 512) and outputs stride-4 heatmaps (B, 30, 128, 128).
    num_keypoints: int = NUM_KEYPOINTS
    input_size: Tuple[int, int] = (512, 512)      # (H_in, W_in)
    heatmap_stride: int = 4                       # ResNet34 layer1 stride
    heatmap_size: Tuple[int, int] = (128, 128)    # (H_hm, W_hm) = input_size // heatmap_stride
    heatmap_sigma: float = 2.5                    # Gaussian sigma in heatmap pixels (~10px on 512x512)

    # --- Model ---
    encoder_name: str = "resnet34"
    pretrained: bool = True
    dropout: float = 0.1

    # --- Training (tuned for RTX 4050 Laptop 6GB VRAM) ---
    seed: int = 42
    batch_size: int = 8
    num_workers: int = 2
    epochs: int = 60
    lr: float = 3e-4
    weight_decay: float = 1e-4
    min_lr: float = 1e-6
    use_amp: bool = True
    grad_clip_norm: float = 5.0
    # Gaussian Focal / Weighted loss params
    pos_weight: float = 20.0
    focal_alpha: float = 2.0
    focal_beta: float = 4.0

    # --- Inference & Homography ---
    conf_threshold: float = 0.35          # Min heatmap peak score in [0, 1] to accept a keypoint
    ransac_reproj_thresh_px: float = 6.0  # OpenCV RANSAC threshold in original image pixels
    min_homography_inliers: int = 6       # Minimum RANSAC inliers to trust Homography
    max_reproj_error_px: float = 12.0     # Max mean inlier reprojection error (px)
    video_calibration_frames: int = 30    # Number of frames sampled for fixed-camera consensus H

    # --- Evaluation ---
    pck_thresholds_px: Tuple[float, ...] = (5.0, 10.0, 15.0)  # Evaluated in original image px (640x640)
    eval_vis_samples: int = 16

    # --- Top-down Canvas (used for warping court & Phase 3 heatmap) ---
    topdown_scale_px_per_m: int = 50      # 6.1m x 13.4m -> 305 x 670 px court area
    topdown_padding_m: float = 1.0        # 1m margin around court -> 405 x 770 px canvas

    def __post_init__(self) -> None:
        expected_hm = (
            self.input_size[0] // self.heatmap_stride,
            self.input_size[1] // self.heatmap_stride,
        )
        if self.heatmap_size != expected_hm:
            raise ValueError(
                f"heatmap_size {self.heatmap_size} must equal input_size // heatmap_stride {expected_hm}"
            )

    # --- Derived Paths ---
    def split_dir(self, split: str) -> Path:
        if split not in {"train", "valid", "test"}:
            raise ValueError(f"Unsupported split '{split}'. Expected 'train', 'valid', or 'test'.")
        return self.data_dir / split

    def split_ann_path(self, split: str) -> Path:
        return self.split_dir(split) / self.coco_ann_filename

    @property
    def checkpoint_dir(self) -> Path:
        return self.output_dir / "checkpoints"

    @property
    def best_checkpoint_path(self) -> Path:
        return self.checkpoint_dir / "court_resnet34_unet_best.pt"

    @property
    def last_checkpoint_path(self) -> Path:
        return self.checkpoint_dir / "court_resnet34_unet_last.pt"

    @property
    def eval_dir(self) -> Path:
        return self.output_dir / "eval"

    @property
    def video_out_dir(self) -> Path:
        return self.output_dir / "videos"

    @property
    def topdown_canvas_size(self) -> Tuple[int, int]:
        """Returns (width_px, height_px) of the top-down court visualization canvas."""
        w = int(round((COURT_WIDTH_M + 2.0 * self.topdown_padding_m) * self.topdown_scale_px_per_m))
        h = int(round((COURT_LENGTH_M + 2.0 * self.topdown_padding_m) * self.topdown_scale_px_per_m))
        return (w, h)

    def ensure_output_dirs(self) -> None:
        for d in (self.output_dir, self.checkpoint_dir, self.eval_dir, self.video_out_dir):
            d.mkdir(parents=True, exist_ok=True)

    def to_serializable_dict(self) -> Dict[str, Any]:
        """Serialize core config fields for saving inside model checkpoints."""
        raw = asdict(self)
        return {k: str(v) if isinstance(v, Path) else v for k, v in raw.items()}


def meters_to_topdown_px(points_m: np.ndarray, config: CourtConfig) -> np.ndarray:
    """Convert court coordinates in meters (N, 2) -> top-down canvas pixels (N, 2) float32."""
    pts = np.asarray(points_m, dtype=np.float32)
    px = (pts + config.topdown_padding_m) * float(config.topdown_scale_px_per_m)
    return px


class CourtSample(TypedDict):
    """Exact dictionary returned by `CourtKeypointDataset.__getitem__` in `src/court/dataset.py`.

    Shapes & dtypes:
        image:      torch.Tensor (3, H_in, W_in), float32, RGB normalized with IMAGENET_MEAN/STD.
        heatmaps:   torch.Tensor (30, H_hm, W_hm), float32, values in [0.0, 1.0].
                    Visible keypoints have a 2D Gaussian peak (max=1.0); invisible keypoints are all zeros.
        keypoints:  torch.Tensor (30, 2), float32, (x, y) in resized model-input coords [0, W_in) x [0, H_in).
        visibility: torch.Tensor (30,), float32, 1.0 if visible inside frame, else 0.0.
        orig_size:  torch.Tensor (2,), int64, (orig_h, orig_w) of the source image before resize.
        image_id:   int, COCO image id.
        file_name:  str, image filename within split folder.
    """

    image: "torch.Tensor"
    heatmaps: "torch.Tensor"
    keypoints: "torch.Tensor"
    visibility: "torch.Tensor"
    orig_size: "torch.Tensor"
    image_id: int
    file_name: str


@dataclass
class KeypointPrediction:
    """Decoded 30-keypoint prediction in ORIGINAL frame pixel coordinates."""

    keypoints_xy: np.ndarray  # (30, 2) float32, (x, y) in original frame pixels
    scores: np.ndarray        # (30,)   float32, peak confidence in [0.0, 1.0]
    valid_mask: np.ndarray    # (30,)   bool,    True where scores >= conf_threshold


@dataclass
class HomographyResult:
    """Estimated planar Homography between image pixels and BWF court meters (6.10m x 13.40m)."""

    H_img_to_court: Optional[np.ndarray]  # (3, 3) float64: image (x, y) px -> court (x_m, y_m) m
    H_court_to_img: Optional[np.ndarray]  # (3, 3) float64: court (x_m, y_m) m -> image (x, y) px
    inlier_mask: np.ndarray               # (30,)  bool: RANSAC inliers among 30 keypoints
    num_inliers: int                      # Number of RANSAC inliers
    reproj_error_px: float                # Mean inlier reprojection error in image px (inf if failed)
    corners_img: Optional[np.ndarray]     # (4, 2) float32: projected outer corners [TL, TR, BR, BL]
    is_valid: bool                        # True iff H exists and meets inlier/reprojection thresholds


class CheckpointPayload(TypedDict):
    """Standard `.pt` checkpoint schema written by `train.py` and loaded by `model.py`/`evaluate.py`."""

    epoch: int
    model_state_dict: Dict[str, Any]
    optimizer_state_dict: Dict[str, Any]
    best_val_metric: float
    metrics: Dict[str, float]
    config: Dict[str, Any]


class CourtDatasetProtocol(Protocol):
    """Contract for `src/court/dataset.py`:
    - Class `CourtKeypointDataset(split: str, config: CourtConfig, augment: bool = False)`
        * Reads `config.split_ann_path(split)` (`_annotations.coco.json`).
        * Skips images with 0 annotations.
        * Deduplication rule: if an `image_id` has multiple annotations (known Roboflow ghost clicks
          with tiny area), MUST select the annotation with the LARGEST `area`.
        * When `augment=True` (train only):
            - Horizontal flip MUST swap keypoint indices using `HORIZONTAL_FLIP_PAIRS`.
            - Optional mild random affine (scale/translate/rotate) & color jitter.
            - Mark any keypoint falling outside `[0, W_in) x [0, H_in)` as `visibility=0.0`.
        * Returns `CourtSample`.
    - Function `build_dataloader(split: str, config: CourtConfig, augment: bool = False, shuffle: Optional[bool] = None) -> DataLoader`
    - Function `preprocess_frame(frame_bgr: np.ndarray, config: CourtConfig) -> Tuple[torch.Tensor, Tuple[int, int]]`
        * Converts OpenCV BGR uint8 image (H, W, 3) -> normalized RGB tensor `(1, 3, H_in, W_in)` float32
          and returns `(tensor, (orig_h, orig_w))`.
    """

    def __len__(self) -> int: ...
    def __getitem__(self, idx: int) -> CourtSample: ...


class CourtModelProtocol(Protocol):
    """Contract for `src/court/model.py`:
    - Class `CourtKeypointNet(num_keypoints: int = 30, pretrained: bool = True, dropout: float = 0.1)`
        * Backbone: `torchvision.models.resnet34` (extracts features at strides 4, 8, 16, 32).
        * Decoder: UNet / transposed-conv upsampling path from stride 32 -> 16 -> 8 -> 4 with skip
          connections, ending in a `Conv2d` head producing `num_keypoints` channels.
        * `forward(x)`: input `(B, 3, H_in, W_in)` -> raw logits `(B, 30, H_in//4, W_in//4)` (NO sigmoid,
          so AMP + logits losses remain numerically stable).
        * `predict_heatmaps(x)`: returns `torch.sigmoid(self.forward(x))` in `[0.0, 1.0]`.
    - Function `build_court_model(config: CourtConfig, pretrained: Optional[bool] = None) -> CourtKeypointNet`
    - Function `load_court_model(checkpoint_path: Path | str, config: Optional[CourtConfig] = None, device: str | torch.device = "cpu") -> Tuple[CourtKeypointNet, Dict[str, Any]]`
        * Loads `CheckpointPayload`, restores weights in `.eval()` mode, returns `(model, checkpoint_dict)`.
    """

    def forward(self, x: "torch.Tensor") -> "torch.Tensor": ...
    def predict_heatmaps(self, x: "torch.Tensor") -> "torch.Tensor": ...


class HomographyModuleSpec:
    """Contract summary for `src/court/homography.py` (exact public function signatures):

    1. `decode_heatmaps(heatmaps, orig_size, conf_threshold=0.35, subpixel=True) -> KeypointPrediction`
       - `heatmaps`: np.ndarray or torch.Tensor of shape `(30, H_hm, W_hm)` with probabilities in `[0, 1]`.
       - `orig_size`: `(orig_h, orig_w)` of target image.
       - Extracts peak `(x, y)` per channel (with 3x3 local soft-argmax / quadratic refinement if `subpixel=True`),
         rescales to `(orig_w, orig_h)`, and returns `KeypointPrediction`.

    2. `estimate_homography(pred: KeypointPrediction, config: CourtConfig) -> HomographyResult`
       - Filters keypoints with `pred.valid_mask`, requires >= 4 points.
       - Calls `cv2.findHomography(src_img_pts, dst_court_pts, cv2.RANSAC, config.ransac_reproj_thresh_px)`
         using `COURT_KEYPOINTS_METERS`.
       - Computes `H_court_to_img = np.linalg.inv(H_img_to_court)`, projects `OUTER_CORNERS_METERS`
         to `corners_img`, computes inlier pixel reprojection error, and sets `is_valid`.

    3. `aggregate_video_homography(predictions: List[KeypointPrediction], config: CourtConfig) -> HomographyResult`
       - For fixed-camera videos: for each of the 30 keypoints, takes the elementwise median `(x, y)`
         and median score across frames where `score >= config.conf_threshold`, then calls `estimate_homography`.

    4. `image_points_to_court(points_xy: np.ndarray, H_img_to_court: np.ndarray) -> np.ndarray`
       - Projects `(N, 2)` image pixel coordinates -> `(N, 2)` court meters `(x_m, y_m)`.
       - Reused directly in Phase 2/3 to map player foot points onto the 6.10m x 13.40m court.

    5. `court_points_to_image(points_m: np.ndarray, H_court_to_img: np.ndarray) -> np.ndarray`
       - Projects `(N, 2)` court meters -> `(N, 2)` image pixel coordinates.

    6. `draw_court_overlay(frame_bgr: np.ndarray, homography: HomographyResult, pred: Optional[KeypointPrediction] = None, config: Optional[CourtConfig] = None) -> np.ndarray`
       - Draws reprojected `COURT_LINE_KEYPOINT_PAIRS`, `NET_LINE_METERS`, and 4 outer corners on a copy of `frame_bgr`.

    7. `warp_court_topdown(frame_bgr: np.ndarray, homography: HomographyResult, config: Optional[CourtConfig] = None) -> np.ndarray`
       - Warps `frame_bgr` onto the top-down canvas (`config.topdown_canvas_size`) using `H_img_to_court`
         and `config.topdown_scale_px_per_m` / `config.topdown_padding_m`.
    """


class PipelineScriptsSpec:
    """Contract summary for files 5, 6, 7:

    - File 5 `src/court/train.py`:
        * Public function: `train_court_model(config: CourtConfig) -> Path` (returns `best_checkpoint_path`).
        * CLI: `python -m src.court.train [--epochs 60] [--batch-size 8] [--lr 3e-4] [--no-amp]`
        * Saves `best_checkpoint_path` & `last_checkpoint_path` following `CheckpointPayload`,
          plus `outputs/court/train_history.json`.

    - File 6 `src/court/evaluate.py`:
        * Public function: `evaluate_court_model(checkpoint_path: Path | str, config: CourtConfig, split: str = "test") -> Dict[str, float]`
        * CLI: `python -m src.court.evaluate --checkpoint outputs/court/checkpoints/court_resnet34_unet_best.pt --split test`
        * Computes: `mean_px_error`, `median_px_error`, `pck@5px`, `pck@10px`, `pck@15px`,
          `homography_valid_rate`, `mean_reproj_error_px`.
        * Saves `outputs/court/eval/metrics_<split>.json` and visual comparison grids in `outputs/court/eval/`.

    - File 7 `scripts/run_court_video.py`:
        * Public function: `process_court_video(video_path: Path | str, checkpoint_path: Path | str, config: CourtConfig, output_video_path: Optional[Path | str] = None) -> HomographyResult`
        * CLI: `python -m scripts.run_court_video --video data/videos/demo1.mp4 --checkpoint outputs/court/checkpoints/court_resnet34_unet_best.pt`
        * Samples `config.video_calibration_frames` frames -> computes static `HomographyResult` via
          `aggregate_video_homography` -> saves:
            1) Overlay video in `outputs/court/videos/<stem>_court_overlay.mp4`
            2) Top-down warped snapshot in `outputs/court/videos/<stem>_topdown.jpg`
            3) Calibrated matrices in `outputs/court/videos/<stem>_homography.npz`
               (keys: `H_img_to_court`, `H_court_to_img`, `corners_img`, `reproj_error_px`, `num_inliers`)
               for direct reuse by Phase 2 (Player) and Phase 3 (Heatmap).
    """


def get_default_config() -> CourtConfig:
    """Convenience factory returning default `CourtConfig`."""
    return CourtConfig()
