"""COCO keypoint dataset, augmentation, and Gaussian heatmap generator for Phase 1 Court Detection.

Follows `CourtDatasetProtocol` and `CourtSample` defined in `configs/court_config.py`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from configs.court_config import (
    HORIZONTAL_FLIP_PAIRS,
    IMAGENET_MEAN,
    IMAGENET_STD,
    CourtConfig,
    CourtSample,
)

_MEAN_NP = np.array(IMAGENET_MEAN, dtype=np.float32).reshape(1, 1, 3)
_STD_NP = np.array(IMAGENET_STD, dtype=np.float32).reshape(1, 1, 3)


def _normalize_image(image_rgb: np.ndarray) -> torch.Tensor:
    """Convert RGB uint8 image (H, W, 3) to ImageNet-normalized float32 tensor (3, H, W)."""
    img = image_rgb.astype(np.float32) / 255.0
    img = (img - _MEAN_NP) / _STD_NP
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1)))


def _annotation_area(ann: Dict[str, Any]) -> float:
    """Return annotation area for deduplication (falls back to bbox area if needed)."""
    area = ann.get("area")
    if area is not None:
        try:
            return float(area)
        except (TypeError, ValueError):
            pass
    bbox = ann.get("bbox")
    if isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
        return float(bbox[2]) * float(bbox[3])
    return 0.0


def _generate_heatmaps(
    keypoints: np.ndarray,
    visibility: np.ndarray,
    heatmap_size: Tuple[int, int],
    stride: float,
    sigma: float,
) -> np.ndarray:
    """Generate unnormalized 2D Gaussian heatmaps of shape (K, H_hm, W_hm) in [0.0, 1.0].

    Visible keypoints produce a Gaussian peak equal to 1.0 centered at (x / stride, y / stride).
    Invisible keypoints produce an all-zero channel.
    """
    num_kpts = keypoints.shape[0]
    h_hm, w_hm = heatmap_size
    heatmaps = np.zeros((num_kpts, h_hm, w_hm), dtype=np.float32)

    radius = max(1, int(math.ceil(3.0 * sigma)))
    two_sigma_sq = 2.0 * (sigma ** 2)

    for k in range(num_kpts):
        if visibility[k] <= 0.0:
            continue

        mu_x = float(keypoints[k, 0]) / stride
        mu_y = float(keypoints[k, 1]) / stride

        cx = int(round(mu_x))
        cy = int(round(mu_y))

        x0 = max(0, cx - radius)
        x1 = min(w_hm, cx + radius + 1)
        y0 = max(0, cy - radius)
        y1 = min(h_hm, cy + radius + 1)

        if x0 >= x1 or y0 >= y1:
            continue

        xs = np.arange(x0, x1, dtype=np.float32)
        ys = np.arange(y0, y1, dtype=np.float32)
        yy, xx = np.meshgrid(ys, xs, indexing="ij")
        patch = np.exp(-((xx - mu_x) ** 2 + (yy - mu_y) ** 2) / two_sigma_sq)
        heatmaps[k, y0:y1, x0:x1] = np.clip(patch, 0.0, 1.0)

    return heatmaps


def _apply_horizontal_flip(
    image: np.ndarray,
    keypoints: np.ndarray,
    visibility: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flip image horizontally and swap symmetric left-right keypoint indices."""
    _, width = image.shape[:2]
    image = cv2.flip(image, 1)

    kpts = keypoints.copy()
    vis = visibility.copy()

    # Mirror x-coordinates for visible keypoints only.
    visible_mask = vis > 0.0
    kpts[visible_mask, 0] = (width - 1.0) - kpts[visible_mask, 0]

    for left_idx, right_idx in HORIZONTAL_FLIP_PAIRS:
        kpts[[left_idx, right_idx]] = kpts[[right_idx, left_idx]]
        vis[[left_idx, right_idx]] = vis[[right_idx, left_idx]]

    return image, kpts, vis


def _apply_random_affine(
    image: np.ndarray,
    keypoints: np.ndarray,
    visibility: np.ndarray,
    max_rotate_deg: float = 8.0,
    scale_range: Tuple[float, float] = (0.90, 1.10),
    max_translate_frac: float = 0.05,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Apply mild random scale/rotation/translation and update keypoint coordinates & visibility."""
    h, w = image.shape[:2]
    angle = float(np.random.uniform(-max_rotate_deg, max_rotate_deg))
    scale = float(np.random.uniform(scale_range[0], scale_range[1]))
    tx = float(np.random.uniform(-max_translate_frac, max_translate_frac) * w)
    ty = float(np.random.uniform(-max_translate_frac, max_translate_frac) * h)

    center = (w * 0.5, h * 0.5)
    mat = cv2.getRotationMatrix2D(center, angle, scale)
    mat[0, 2] += tx
    mat[1, 2] += ty

    image = cv2.warpAffine(
        image,
        mat,
        (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(0, 0, 0),
    )

    kpts = keypoints.copy()
    vis = visibility.copy()
    visible_mask = vis > 0.0
    if np.any(visible_mask):
        pts = kpts[visible_mask]  # (M, 2)
        ones = np.ones((pts.shape[0], 1), dtype=np.float32)
        pts_h = np.concatenate([pts, ones], axis=1)  # (M, 3)
        kpts[visible_mask] = (pts_h @ mat.T).astype(np.float32)

    return image, kpts, vis


def _apply_color_jitter(image_rgb: np.ndarray) -> np.ndarray:
    """Apply mild random brightness, contrast, and saturation jitter to RGB uint8 image."""
    img = image_rgb.astype(np.float32)

    # Brightness & contrast
    alpha = float(np.random.uniform(0.80, 1.20))  # contrast
    beta = float(np.random.uniform(-20.0, 20.0))  # brightness
    img = np.clip(img * alpha + beta, 0.0, 255.0).astype(np.uint8)

    # Saturation in HSV space
    if np.random.rand() < 0.7:
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)
        sat_scale = float(np.random.uniform(0.80, 1.20))
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_scale, 0.0, 255.0)
        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    return img


def _mask_out_of_bounds(
    keypoints: np.ndarray,
    visibility: np.ndarray,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Mark any keypoint outside [0, width) x [0, height) as invisible (0.0)."""
    kpts = keypoints.copy()
    vis = visibility.copy()

    inside = (
        (vis > 0.0)
        & (kpts[:, 0] >= 0.0)
        & (kpts[:, 0] < float(width))
        & (kpts[:, 1] >= 0.0)
        & (kpts[:, 1] < float(height))
    )
    vis = np.where(inside, 1.0, 0.0).astype(np.float32)
    kpts[~inside] = 0.0
    return kpts, vis


class CourtKeypointDataset(Dataset):
    """Dataset reading COCO keypoint annotations for 30-keypoint badminton court detection.

    Rules enforced (per `CourtDatasetProtocol`):
    - Reads `config.split_ann_path(split)`.
    - Skips images with 0 annotations.
    - Deduplicates multiple annotations per `image_id` by choosing the largest `area`.
    - Supports horizontal flip (swapping `HORIZONTAL_FLIP_PAIRS`), mild random affine,
      and color jitter when `augment=True`.
    - Generates 30-channel unnormalized 2D Gaussian heatmaps in [0.0, 1.0].
    """

    def __init__(self, split: str, config: CourtConfig, augment: bool = False) -> None:
        super().__init__()
        self.split = split
        self.config = config
        self.augment = augment
        self.split_dir: Path = config.split_dir(split)
        ann_path: Path = config.split_ann_path(split)

        if not ann_path.is_file():
            raise FileNotFoundError(f"COCO annotation file not found: {ann_path}")

        with ann_path.open("r", encoding="utf-8") as f:
            coco = json.load(f)

        images_by_id: Dict[int, Dict[str, Any]] = {
            int(img["id"]): img for img in coco.get("images", [])
        }

        # Group annotations by image_id and keep only the one with the largest area.
        best_ann_by_image: Dict[int, Dict[str, Any]] = {}
        for ann in coco.get("annotations", []):
            img_id = int(ann["image_id"])
            if img_id not in images_by_id:
                continue
            prev = best_ann_by_image.get(img_id)
            if prev is None or _annotation_area(ann) > _annotation_area(prev):
                best_ann_by_image[img_id] = ann

        expected_kpt_len = config.num_keypoints * 3
        self.records: List[Dict[str, Any]] = []
        for img_id in sorted(best_ann_by_image.keys()):
            img_info = images_by_id[img_id]
            ann = best_ann_by_image[img_id]
            raw_kpts = ann.get("keypoints", [])
            if len(raw_kpts) != expected_kpt_len:
                continue

            file_name = str(img_info["file_name"])
            img_path = self.split_dir / file_name
            if not img_path.is_file():
                continue

            self.records.append(
                {
                    "image_id": img_id,
                    "file_name": file_name,
                    "image_path": img_path,
                    "keypoints_raw": np.asarray(raw_kpts, dtype=np.float32).reshape(
                        config.num_keypoints, 3
                    ),
                }
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> CourtSample:
        rec = self.records[idx]
        image_bgr = cv2.imread(str(rec["image_path"]), cv2.IMREAD_COLOR)
        if image_bgr is None:
            raise RuntimeError(f"Failed to read image: {rec['image_path']}")

        orig_h, orig_w = image_bgr.shape[:2]
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)

        h_in, w_in = self.config.input_size
        image_rgb = cv2.resize(image_rgb, (w_in, h_in), interpolation=cv2.INTER_LINEAR)

        raw = rec["keypoints_raw"]  # (K, 3): (x, y, v)
        keypoints = raw[:, :2].copy()
        visibility = (raw[:, 2] > 0.0).astype(np.float32)

        # Rescale keypoints from original image dimensions to model input dimensions.
        scale_x = float(w_in) / float(orig_w)
        scale_y = float(h_in) / float(orig_h)
        keypoints[:, 0] *= scale_x
        keypoints[:, 1] *= scale_y

        # Initial bounds check before augmentation.
        keypoints, visibility = _mask_out_of_bounds(keypoints, visibility, w_in, h_in)

        if self.augment:
            if np.random.rand() < 0.5:
                image_rgb, keypoints, visibility = _apply_horizontal_flip(
                    image_rgb, keypoints, visibility
                )
            if np.random.rand() < 0.5:
                image_rgb, keypoints, visibility = _apply_random_affine(
                    image_rgb, keypoints, visibility
                )
            if np.random.rand() < 0.5:
                image_rgb = _apply_color_jitter(image_rgb)

            keypoints, visibility = _mask_out_of_bounds(keypoints, visibility, w_in, h_in)

        heatmaps_np = _generate_heatmaps(
            keypoints=keypoints,
            visibility=visibility,
            heatmap_size=self.config.heatmap_size,
            stride=float(self.config.heatmap_stride),
            sigma=self.config.heatmap_sigma,
        )

        sample: CourtSample = {
            "image": _normalize_image(image_rgb),
            "heatmaps": torch.from_numpy(heatmaps_np),
            "keypoints": torch.from_numpy(keypoints.astype(np.float32)),
            "visibility": torch.from_numpy(visibility.astype(np.float32)),
            "orig_size": torch.tensor([orig_h, orig_w], dtype=torch.int64),
            "image_id": int(rec["image_id"]),
            "file_name": str(rec["file_name"]),
        }
        return sample


def build_dataloader(
    split: str,
    config: CourtConfig,
    augment: bool = False,
    shuffle: Optional[bool] = None,
) -> DataLoader:
    """Create a PyTorch DataLoader for the requested dataset split."""
    dataset = CourtKeypointDataset(split=split, config=config, augment=augment)
    if shuffle is None:
        shuffle = split == "train"

    return DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=shuffle,
        num_workers=config.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )


def preprocess_frame(
    frame_bgr: np.ndarray,
    config: CourtConfig,
) -> Tuple[torch.Tensor, Tuple[int, int]]:
    """Convert an OpenCV BGR uint8 frame (H, W, 3) into a normalized RGB tensor (1, 3, H_in, W_in)."""
    orig_h, orig_w = frame_bgr.shape[:2]
    h_in, w_in = config.input_size

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    frame_rgb = cv2.resize(frame_rgb, (w_in, h_in), interpolation=cv2.INTER_LINEAR)
    tensor = _normalize_image(frame_rgb).unsqueeze(0)
    return tensor, (orig_h, orig_w)
