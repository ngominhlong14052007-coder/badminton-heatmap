"""ResNet34-UNet keypoint heatmap model for Phase 1 Court Detection.

Follows `CourtModelProtocol` defined in `configs/court_config.py`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import ResNet34_Weights, resnet34

from configs.court_config import NUM_KEYPOINTS, CourtConfig


class _DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv-BN-ReLU blocks with optional spatial dropout."""

    def __init__(self, in_channels: int, out_channels: int, dropout: float = 0.0) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout > 0.0:
            layers.append(nn.Dropout2d(p=dropout))
        layers.extend(
            [
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
        )
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class _UpBlock(nn.Module):
    """Transposed-conv upsampling block concatenated with encoder skip feature."""

    def __init__(
        self,
        in_channels: int,
        skip_channels: int,
        out_channels: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.up = nn.ConvTranspose2d(
            in_channels, out_channels, kernel_size=2, stride=2, bias=False
        )
        self.conv = _DoubleConv(out_channels + skip_channels, out_channels, dropout=dropout)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape[-2:] != skip.shape[-2:]:
            x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


class CourtKeypointNet(nn.Module):
    """ResNet34 encoder + UNet/Deconv decoder outputting 30 stride-4 keypoint heatmaps.

    Input:  (B, 3, H_in, W_in)
    Output:
        - `forward(x)`: raw logits (B, num_keypoints, H_in // 4, W_in // 4)
        - `predict_heatmaps(x)`: sigmoid probabilities in [0.0, 1.0]
    """

    def __init__(
        self,
        num_keypoints: int = NUM_KEYPOINTS,
        pretrained: bool = True,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.num_keypoints = num_keypoints

        weights = ResNet34_Weights.DEFAULT if pretrained else None
        backbone = resnet34(weights=weights)

        # Encoder stages extracting features at strides 4, 8, 16, 32
        self.stem = nn.Sequential(
            backbone.conv1,
            backbone.bn1,
            backbone.relu,
            backbone.maxpool,
        )
        self.enc1 = backbone.layer1  # 64  ch, stride 4
        self.enc2 = backbone.layer2  # 128 ch, stride 8
        self.enc3 = backbone.layer3  # 256 ch, stride 16
        self.enc4 = backbone.layer4  # 512 ch, stride 32

        # UNet / Transposed-conv decoder: stride 32 -> 16 -> 8 -> 4
        self.up3 = _UpBlock(in_channels=512, skip_channels=256, out_channels=256, dropout=dropout)
        self.up2 = _UpBlock(in_channels=256, skip_channels=128, out_channels=128, dropout=dropout)
        self.up1 = _UpBlock(in_channels=128, skip_channels=64, out_channels=64, dropout=dropout)

        self.head = nn.Conv2d(64, num_keypoints, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw heatmap logits of shape (B, num_keypoints, H_in // 4, W_in // 4)."""
        x0 = self.stem(x)
        f1 = self.enc1(x0)  # stride 4
        f2 = self.enc2(f1)  # stride 8
        f3 = self.enc3(f2)  # stride 16
        f4 = self.enc4(f3)  # stride 32

        d3 = self.up3(f4, f3)  # stride 16
        d2 = self.up2(d3, f2)  # stride 8
        d1 = self.up1(d2, f1)  # stride 4
        return self.head(d1)

    @torch.no_grad()
    def predict_heatmaps(self, x: torch.Tensor) -> torch.Tensor:
        """Return sigmoid heatmap probabilities in [0.0, 1.0]."""
        return torch.sigmoid(self.forward(x))


def build_court_model(
    config: CourtConfig,
    pretrained: Optional[bool] = None,
) -> CourtKeypointNet:
    """Instantiate `CourtKeypointNet` from `CourtConfig`."""
    use_pretrained = config.pretrained if pretrained is None else pretrained
    return CourtKeypointNet(
        num_keypoints=config.num_keypoints,
        pretrained=use_pretrained,
        dropout=config.dropout,
    )


def load_court_model(
    checkpoint_path: Union[Path, str],
    config: Optional[CourtConfig] = None,
    device: Union[str, torch.device] = "cpu",
) -> Tuple[CourtKeypointNet, Dict[str, Any]]:
    """Load a `CheckpointPayload` `.pt` file and return `(model_in_eval_mode, checkpoint_dict)`."""
    ckpt_path = Path(checkpoint_path)
    if not ckpt_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    checkpoint: Dict[str, Any] = torch.load(
        str(ckpt_path),
        map_location=device,
        weights_only=False,
    )

    if config is not None:
        num_keypoints = config.num_keypoints
        dropout = config.dropout
    else:
        saved_cfg = checkpoint.get("config", {})
        num_keypoints = int(saved_cfg.get("num_keypoints", NUM_KEYPOINTS))
        dropout = float(saved_cfg.get("dropout", 0.1))

    model = CourtKeypointNet(
        num_keypoints=num_keypoints,
        pretrained=False,
        dropout=dropout,
    )
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, checkpoint
