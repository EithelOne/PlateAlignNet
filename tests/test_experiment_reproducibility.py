"""实验种子与数据增强复现性测试。"""

from __future__ import annotations

import random
import unittest

import numpy as np
import torch

from src.train.train_end2end import seed_everything


class ReproducibilityTests(unittest.TestCase):
    def test_seed_everything_resets_all_rngs(self) -> None:
        seed_everything(2026)
        first = (random.random(), np.random.random(), torch.rand(3))
        seed_everything(2026)
        second = (random.random(), np.random.random(), torch.rand(3))
        self.assertEqual(first[0], second[0])
        self.assertEqual(first[1], second[1])
        self.assertTrue(torch.equal(first[2], second[2]))


if __name__ == "__main__":
    unittest.main()

