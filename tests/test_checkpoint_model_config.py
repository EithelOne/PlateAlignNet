"""检查点结构配置与 E2 旧权重兼容测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from src.eval.evaluate import load_checkpoint
from src.models.plate_recognizer import build_recognizer
from src.train.train_end2end import save_checkpoint


class CheckpointConfigTests(unittest.TestCase):
    def test_non_default_e2_roundtrip(self) -> None:
        model = build_recognizer("affine", stn_depth=2, stn_hidden_dim=128)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "e2.pt"
            save_checkpoint(model, path, "affine", {"note": "test"})
            loaded, payload = load_checkpoint(path, torch.device("cpu"))
        self.assertEqual(payload["model_config"]["stn_depth"], 2)
        self.assertEqual(payload["model_config"]["stn_hidden_dim"], 128)
        self.assertEqual(loaded.stn_depth, 2)
        self.assertEqual(loaded.stn_hidden_dim, 128)

    def test_run_history_and_best_epoch_are_archived(self) -> None:
        model = build_recognizer("off")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "archive.pt"
            save_checkpoint(
                model,
                path,
                "off",
                {"test_accuracy": 0.5},
                run_config={"seed": 17, "manifest": Path("samples.jsonl")},
                history=[{"epoch": 1, "val_accuracy": 0.5}],
                best_epoch=1,
            )
            payload = torch.load(path, map_location="cpu", weights_only=False)
        self.assertEqual(payload["run_config"]["seed"], 17)
        self.assertEqual(payload["run_config"]["manifest"], "samples.jsonl")
        self.assertEqual(payload["history"][0]["epoch"], 1)
        self.assertEqual(payload["best_epoch"], 1)

    def test_legacy_e2_shape_inference(self) -> None:
        model = build_recognizer("affine", stn_depth=4, stn_hidden_dim=64)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "legacy.pt"
            torch.save({"mode": "affine", "state_dict": model.state_dict()}, path)
            loaded, _payload = load_checkpoint(path, torch.device("cpu"))
        self.assertEqual(loaded.stn_depth, 4)
        self.assertEqual(loaded.stn_hidden_dim, 64)


if __name__ == "__main__":
    unittest.main()

