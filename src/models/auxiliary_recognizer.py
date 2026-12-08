"""E5：CTC 主分支之外的独立 8 位置字符辅助头。"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn

from src.models.plate_recognizer import PlateRecognizer
from src.models.stn import RectifyStats
from src.utils.plate_charset import NUM_CLASSES


MAX_PLATE_POSITIONS = 8


@dataclass(frozen=True)
class AuxiliaryRecognizerOutput:
    logits: torch.Tensor
    position_logits: torch.Tensor
    rectified: torch.Tensor
    stats: RectifyStats


class PositionClassificationHead(nn.Module):
    """从 LPRNet 特征图直接预测最多 8 个字符位置。"""

    def __init__(
        self,
        in_channels: int = 64,
        num_classes: int = NUM_CLASSES,
        positions: int = MAX_PLATE_POSITIONS,
    ) -> None:
        super().__init__()
        self.positions = int(positions)
        self.classifier = nn.Conv1d(in_channels, num_classes, kernel_size=1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        # (N,C,H,W) -> (N,C,W) -> 固定 8 个语义位置 -> (N,8,classes)
        sequence = features.mean(dim=2)
        sequence = F.adaptive_avg_pool1d(sequence, self.positions)
        return self.classifier(sequence).transpose(1, 2)


class AuxiliaryPlateRecognizer(PlateRecognizer):
    """CTC 推理路径不变；位置头只在训练和分析时使用。"""

    def __init__(
        self,
        mode: str = "affine",
        stn_hidden_dim: int = 64,
        stn_depth: int = 3,
        positions: int = MAX_PLATE_POSITIONS,
    ) -> None:
        super().__init__(
            mode=mode, stn_hidden_dim=stn_hidden_dim, stn_depth=stn_depth
        )
        self.positions = int(positions)
        self.position_head = PositionClassificationHead(positions=self.positions)

    def forward(
        self,
        images: torch.Tensor,
        return_details: bool = False,
    ) -> torch.Tensor | AuxiliaryRecognizerOutput:
        rectified, stats = self.stn(images, return_stats=True)
        features = self.lprnet.backbone(rectified)
        logits_2d = self.lprnet.head(features)
        logits = logits_2d.mean(dim=2).permute(2, 0, 1)
        if return_details:
            return AuxiliaryRecognizerOutput(
                logits=logits,
                position_logits=self.position_head(features),
                rectified=rectified,
                stats=stats,
            )
        return logits

    def model_config(self) -> dict[str, object]:
        config = super().model_config()
        config.update(
            {
                "architecture": "auxiliary_recognizer",
                "positions": self.positions,
            }
        )
        return config

    def describe(self) -> dict[str, object]:
        info = super().describe()
        auxiliary_parameters = sum(
            parameter.numel() for parameter in self.position_head.parameters()
        )
        info.update(
            {
                "auxiliary_parameters": auxiliary_parameters,
                "total_parameters": int(info["total_parameters"]) + auxiliary_parameters,
                "positions": self.positions,
            }
        )
        return info


def masked_position_cross_entropy(
    position_logits: torch.Tensor,
    labels: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """对真实字符位置计算交叉熵，7 位牌的第 8 位不计损失。"""
    if position_logits.dim() != 3:
        raise ValueError(
            f"position_logits 应为 (N,P,C)，收到 {tuple(position_logits.shape)}"
        )
    batch, positions, _classes = position_logits.shape
    if labels.shape[0] != batch or lengths.shape[0] != batch:
        raise ValueError("位置头的 batch 与标签 batch 不一致")
    if bool((lengths > positions).any()):
        raise ValueError(f"标签长度超过位置头容量 {positions}")
    targets = torch.zeros(
        batch, positions, dtype=torch.long, device=position_logits.device
    )
    copied = min(positions, int(labels.shape[1]))
    targets[:, :copied] = labels[:, :copied].to(position_logits.device, dtype=torch.long)
    mask = (
        torch.arange(positions, device=position_logits.device).unsqueeze(0)
        < lengths.to(position_logits.device).unsqueeze(1)
    )
    if not bool(mask.any()):
        return position_logits.sum() * 0.0
    return F.cross_entropy(position_logits[mask], targets[mask])


@torch.no_grad()
def masked_position_accuracy(
    position_logits: torch.Tensor,
    labels: torch.Tensor,
    lengths: torch.Tensor,
) -> float:
    positions = int(position_logits.shape[1])
    targets = torch.zeros(
        int(position_logits.shape[0]),
        positions,
        dtype=torch.long,
        device=position_logits.device,
    )
    copied = min(positions, int(labels.shape[1]))
    targets[:, :copied] = labels[:, :copied].to(position_logits.device, dtype=torch.long)
    mask = (
        torch.arange(positions, device=position_logits.device).unsqueeze(0)
        < lengths.to(position_logits.device).unsqueeze(1)
    )
    if not bool(mask.any()):
        return 0.0
    correct = position_logits.argmax(dim=2)[mask] == targets[mask]
    return float(correct.float().mean().item())


@torch.no_grad()
def masked_position_counts(
    position_logits: torch.Tensor,
    labels: torch.Tensor,
    lengths: torch.Tensor,
) -> tuple[int, int]:
    """返回位置头的（正确字符数，有效字符数），便于跨 batch 汇总。"""
    positions = int(position_logits.shape[1])
    targets = torch.zeros(
        int(position_logits.shape[0]),
        positions,
        dtype=torch.long,
        device=position_logits.device,
    )
    copied = min(positions, int(labels.shape[1]))
    targets[:, :copied] = labels[:, :copied].to(position_logits.device, dtype=torch.long)
    mask = (
        torch.arange(positions, device=position_logits.device).unsqueeze(0)
        < lengths.to(position_logits.device).unsqueeze(1)
    )
    correct = (position_logits.argmax(dim=2) == targets) & mask
    return int(correct.sum().item()), int(mask.sum().item())


def build_auxiliary_recognizer(
    mode: str = "affine",
    device: torch.device | None = None,
    stn_hidden_dim: int = 64,
    stn_depth: int = 3,
    positions: int = MAX_PLATE_POSITIONS,
) -> AuxiliaryPlateRecognizer:
    model = AuxiliaryPlateRecognizer(
        mode=mode,
        stn_hidden_dim=stn_hidden_dim,
        stn_depth=stn_depth,
        positions=positions,
    )
    return model.to(device) if device is not None else model

