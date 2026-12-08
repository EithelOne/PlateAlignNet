"""E3 浅层特征域 STN 测试。"""

from __future__ import annotations

import unittest

import torch

from src.models.feature_stn_recognizer import build_feature_stn_recognizer
from src.models.plate_recognizer import build_recognizer


class FeatureSTNTests(unittest.TestCase):
    def test_shapes_and_gradient(self) -> None:
        torch.manual_seed(0)
        model = build_feature_stn_recognizer()
        output = model(torch.rand(2, 3, 48, 188), return_details=True)
        self.assertEqual(tuple(output.logits.shape), (23, 2, 70))
        self.assertEqual(tuple(output.rectified.shape), (2, 3, 24, 94))
        output.logits.sum().backward()
        gradient = model.stn.localization.fc2.weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(float(gradient.abs().sum()), 0.0)

    def test_lprnet_warm_start_is_exact(self) -> None:
        source = build_recognizer("off")
        target = build_feature_stn_recognizer()
        target.initialize_lprnet(source.state_dict())
        self.assertTrue(torch.equal(target.shallow[0].weight, source.lprnet.backbone[0].weight))
        self.assertTrue(torch.equal(target.head.weight, source.lprnet.head.weight))


if __name__ == "__main__":
    unittest.main()

