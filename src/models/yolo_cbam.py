"""E6 使用的 YOLOv8 + CBAM 项目内构建器。"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn


class CBAMAfter(nn.Module):
    """在指定 YOLO 层后附加 CBAM，同时保留 Ultralytics 的图元数据。"""

    def __init__(self, block: nn.Module, channels: int, kernel_size: int = 7) -> None:
        super().__init__()
        from ultralytics.nn.modules import CBAM

        self.block = block
        self.attention = CBAM(channels, kernel_size=kernel_size)
        for name, default in (
            ("i", 0),
            ("f", -1),
            ("type", f"{type(block).__module__}.{type(block).__name__}"),
        ):
            setattr(self, name, getattr(block, name, default))
        self.np = sum(parameter.numel() for parameter in self.parameters())

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.attention(self.block(inputs))


def infer_output_channels(module: nn.Module) -> int:
    """从指定层的最后一个 Conv2d 读取输出通道数。"""
    convolutions = [item for item in module.modules() if isinstance(item, nn.Conv2d)]
    if not convolutions:
        raise ValueError(f"无法从 {type(module).__name__} 推断输出通道")
    return int(convolutions[-1].out_channels)


def attach_cbam(model: nn.Module, layer_index: int = 9, kernel_size: int = 7) -> CBAMAfter:
    """将 CBAM 固定插入到 YOLO 的单一预注册层后。"""
    layers = getattr(model, "model", None)
    if not isinstance(layers, nn.Sequential):
        raise TypeError("YOLO model.model 应为 nn.Sequential")
    if not 0 <= layer_index < len(layers):
        raise IndexError(f"CBAM 层索引越界：{layer_index} / {len(layers)}")
    current = layers[layer_index]
    if isinstance(current, CBAMAfter):
        return current
    wrapped = CBAMAfter(current, infer_output_channels(current), kernel_size=kernel_size)
    layers[layer_index] = wrapped
    return wrapped


class CBAMDetectionTrainer:  # 延迟导入的代理类，避免认识模块导入就启动 Ultralytics
    """返回真正 DetectionTrainer 子类的工厂入口。"""

    layer_index = 9
    kernel_size = 7

    def __new__(cls, *args: Any, **kwargs: Any) -> Any:
        trainer_class = make_cbam_trainer(cls.layer_index, cls.kernel_size)
        return trainer_class(*args, **kwargs)


def make_cbam_trainer(layer_index: int = 9, kernel_size: int = 7) -> type:
    """生成在构建模型时注入 CBAM 的 DetectionTrainer 子类。"""
    from ultralytics.models.yolo.detect import DetectionTrainer

    class _CBAMTrainer(DetectionTrainer):
        cbam_layer_index = int(layer_index)
        cbam_kernel_size = int(kernel_size)

        def get_model(self, cfg=None, weights=None, verbose=True):  # type: ignore[no-untyped-def]
            # 先构建与数据集类别数一致的标准模型并加载预训权重，
            # 再包装 SPPF。若先包装，状态字典的 ``model.9.*`` 会变成
            # ``model.9.block.*``，Ultralytics 就不能复用该层的预训权重。
            model = super().get_model(cfg=cfg, weights=None, verbose=verbose)
            if weights:
                model.load(weights)
            attach_cbam(model, self.cbam_layer_index, self.cbam_kernel_size)
            return model

    _CBAMTrainer.__name__ = f"CBAMDetectionTrainerL{layer_index}"
    return _CBAMTrainer

