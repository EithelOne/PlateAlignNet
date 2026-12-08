"""E5 独立 8 位置辅助头测试。"""

from __future__ import annotations

import unittest

import torch

from src.models.auxiliary_recognizer import (
    build_auxiliary_recognizer,
    masked_position_cross_entropy,
)


class AuxiliaryRecognizerTests(unittest.TestCase):
    def test_output_shapes(self) -> None:
        model = build_auxiliary_recognizer()
        model.eval()
        with torch.no_grad():
            output = model(torch.rand(3, 3, 48, 188), return_details=True)
        self.assertEqual(tuple(output.logits.shape), (23, 3, 70))
        self.assertEqual(tuple(output.position_logits.shape), (3, 8, 70))

    def test_mask_ignores_unused_eighth_position(self) -> None:
        logits_a = torch.zeros(1, 8, 70)
        logits_b = logits_a.clone()
        logits_b[:, 7, 12] = 100.0
        labels = torch.tensor([[1, 2, 3, 4, 5, 6, 7]])
        lengths = torch.tensor([7])
        loss_a = masked_position_cross_entropy(logits_a, labels, lengths)
        loss_b = masked_position_cross_entropy(logits_b, labels, lengths)
        self.assertAlmostEqual(float(loss_a), float(loss_b), places=6)

    def test_auxiliary_gradient_reaches_head(self) -> None:
        model = build_auxiliary_recognizer()
        output = model(torch.rand(2, 3, 48, 188), return_details=True)
        labels = torch.tensor([[1, 2, 3, 4, 5, 6, 7], [1, 2, 3, 4, 5, 6, 7]])
        lengths = torch.tensor([7, 7])
        masked_position_cross_entropy(output.position_logits, labels, lengths).backward()
        gradient = model.position_head.classifier.weight.grad
        self.assertIsNotNone(gradient)
        self.assertGreater(float(gradient.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()

