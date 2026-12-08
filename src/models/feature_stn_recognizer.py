"""E3：在 LPRNet 浅层特征图上执行仿射 STN。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.models.lprnet import LPRNet, decode_batch
from src.models.plate_recognizer import RecognizerOutput
from src.models.stn import (
    ALIGN_CORNERS,
    IDENTITY_PARAMS,
    PADDING_MODE,
    RESIDUAL_BOUNDS,
    STN_INPUT_SIZE,
    LocalizationNet,
    RectifyStats,
    count_parameters,
)
from src.inference.schemas import RectificationMode


@dataclass(frozen=True)
class FeatureSTNDescription:
    insertion_after: int
    channels: int


class FeatureAffineSTN(nn.Module):
    """使用浅层特征定位，并对同一特征图采样的仿射 STN。"""

    def __init__(self, channels: int = 32, hidden_dim: int = 64, depth: int = 2) -> None:
        super().__init__()
        self.channels = int(channels)
        self.hidden_dim = int(hidden_dim)
        self.depth = int(depth)
        self.localization = LocalizationNet(
            num_params=6,
            hidden_dim=self.hidden_dim,
            identity=IDENTITY_PARAMS[RectificationMode.AFFINE],
            residual_bounds=RESIDUAL_BOUNDS[RectificationMode.AFFINE],
            num_conv_blocks=self.depth,
            in_channels=self.channels,
        )

    def forward(
        self, features: torch.Tensor, return_stats: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, RectifyStats]:
        if features.dim() != 4 or int(features.shape[1]) != self.channels:
            raise ValueError(
                f"features 应为 (N,{self.channels},H,W)，收到 {tuple(features.shape)}"
            )
        theta = self.localization(features).view(features.shape[0], 2, 3)
        grid = F.affine_grid(theta, features.size(), align_corners=ALIGN_CORNERS)
        outside = float((grid.abs() > 1).any(dim=-1).float().mean().item())
        warped = F.grid_sample(
            features, grid, align_corners=ALIGN_CORNERS, padding_mode=PADDING_MODE
        )
        stats = RectifyStats("feature_affine", out_of_range_fraction=outside)
        return (warped, stats) if return_stats else warped


class FeatureSTNRecognizer(nn.Module):
    """LPRNet conv1+pool1 后插入 STN，其余网络保持不变。"""

    INSERTION_AFTER = 4  # Conv+BN+ReLU+Pool 在 Sequential 中的模块数

    def __init__(self, stn_hidden_dim: int = 192, stn_depth: int = 2) -> None:
        super().__init__()
        self.input_size = STN_INPUT_SIZE
        self.stn_hidden_dim = int(stn_hidden_dim)
        self.stn_depth = int(stn_depth)
        base = LPRNet()
        modules = list(base.backbone.children())
        self.shallow = nn.Sequential(*modules[: self.INSERTION_AFTER])
        self.deep = nn.Sequential(*modules[self.INSERTION_AFTER :])
        self.head = base.head
        self.stn = FeatureAffineSTN(
            channels=32, hidden_dim=self.stn_hidden_dim, depth=self.stn_depth
        )

    def forward(
        self, images: torch.Tensor, return_details: bool = False
    ) -> torch.Tensor | RecognizerOutput:
        if images.dim() != 4 or tuple(images.shape[-2:]) != (48, 188):
            raise ValueError(f"images 应为 (N,3,48,188)，收到 {tuple(images.shape)}")
        # 图像域基线在 STN 后的 LPRNet 输入是 24x94；特征域组先做同样的
        # 双线性尺寸归一化，然后在浅层特征上学习变换。
        resized = F.interpolate(images, size=(24, 94), mode="bilinear", align_corners=False)
        shallow = self.shallow(resized)
        warped, stats = self.stn(shallow, return_stats=True)
        features = self.deep(warped)
        logits_2d = self.head(features)
        logits = logits_2d.mean(dim=2).permute(2, 0, 1)
        if return_details:
            return RecognizerOutput(logits=logits, rectified=resized, stats=stats)
        return logits

    @torch.no_grad()
    def recognize(self, images: torch.Tensor) -> list[str]:
        self.eval()
        return decode_batch(self(images))

    def describe(self) -> dict[str, object]:
        stn_parameters = count_parameters(self.stn)
        recognizer_parameters = count_parameters(self.shallow) + count_parameters(self.deep) + count_parameters(self.head)
        return {
            "mode": "feature_affine",
            "input_size": list(self.input_size),
            "insertion": "after_conv1_pool1",
            "stn_parameters": stn_parameters,
            "lprnet_parameters": recognizer_parameters,
            "total_parameters": stn_parameters + recognizer_parameters,
        }

    def model_config(self) -> dict[str, object]:
        return {
            "architecture": "feature_stn_recognizer",
            "mode": "feature_affine",
            "stn_hidden_dim": self.stn_hidden_dim,
            "stn_depth": self.stn_depth,
            "insertion": "after_conv1_pool1",
        }

    def initialize_lprnet(self, state_dict: dict[str, torch.Tensor]) -> None:
        """从标准 off/image-STN 检查点复用同一个 LPRNet 初始化。"""
        mapped: dict[str, torch.Tensor] = {}
        backbone_prefix = "lprnet.backbone."
        for key, value in state_dict.items():
            if key.startswith(backbone_prefix):
                remainder = key[len(backbone_prefix) :]
                index_text, dot, suffix = remainder.partition(".")
                if not dot:
                    continue
                index = int(index_text)
                target = (
                    f"shallow.{index}.{suffix}"
                    if index < self.INSERTION_AFTER
                    else f"deep.{index - self.INSERTION_AFTER}.{suffix}"
                )
                mapped[target] = value
            elif key.startswith("lprnet.head."):
                mapped["head." + key[len("lprnet.head.") :]] = value
        missing, unexpected = self.load_state_dict(mapped, strict=False)
        non_stn_missing = [key for key in missing if not key.startswith("stn.")]
        if non_stn_missing or unexpected:
            raise RuntimeError(
                f"LPRNet 初始化不完整：missing={non_stn_missing}, unexpected={unexpected}"
            )


def build_feature_stn_recognizer(
    device: torch.device | None = None,
    stn_hidden_dim: int = 192,
    stn_depth: int = 2,
) -> FeatureSTNRecognizer:
    model = FeatureSTNRecognizer(stn_hidden_dim=stn_hidden_dim, stn_depth=stn_depth)
    return model.to(device) if device is not None else model

