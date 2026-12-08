"""E6 YOLO + CBAM 构建冒烟测试。"""

from __future__ import annotations

import unittest

import torch

from src.models.yolo_cbam import CBAMAfter, attach_cbam


class _FakeLayer(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.conv = torch.nn.Conv2d(8, 16, 1)
        self.i = 0
        self.f = -1
        self.type = "fake"

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        return self.conv(inputs)


class _FakeYolo(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.model = torch.nn.Sequential(_FakeLayer())


class YoloCBAMTests(unittest.TestCase):
    def test_attach_preserves_shape_and_metadata(self) -> None:
        model = _FakeYolo()
        before = sum(parameter.numel() for parameter in model.parameters())
        wrapped = attach_cbam(model, 0)
        after = sum(parameter.numel() for parameter in model.parameters())
        self.assertIsInstance(model.model[0], CBAMAfter)
        self.assertEqual(wrapped.i, 0)
        self.assertEqual(wrapped.f, -1)
        self.assertGreater(after, before)
        self.assertEqual(tuple(model.model(torch.rand(2, 8, 10, 10)).shape), (2, 16, 10, 10))

    def test_attach_is_idempotent(self) -> None:
        model = _FakeYolo()
        first = attach_cbam(model, 0)
        second = attach_cbam(model, 0)
        self.assertIs(first, second)


if __name__ == "__main__":
    unittest.main()

