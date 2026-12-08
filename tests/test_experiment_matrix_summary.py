from __future__ import annotations

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch

from scripts.summarize_experiment_matrix import (
    T_95_DF2,
    build_experiment_matrix,
)


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class ExperimentMatrixSummaryTests(unittest.TestCase):
    def test_missing_artifacts_are_explicit(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            payload = build_experiment_matrix(root)
            by_id = {row["experiment_id"]: row for row in payload["experiments"]}

            self.assertEqual(by_id["E3"]["status"], "missing")
            self.assertEqual(by_id["E5"]["status"], "missing")
            self.assertEqual(by_id["E6"]["status"], "missing")
            self.assertEqual(by_id["SEEDS"]["status"], "missing")
            self.assertEqual(_read_csv(root / "outputs/report_inputs/e5_results.csv")[0]["status"], "missing")
            self.assertTrue((root / "outputs/experiment_matrix.json").exists())
            self.assertTrue((root / "outputs/experiment_matrix.md").exists())

    def test_merges_checkpoints_e6_and_seed_confidence_interval(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outputs = root / "outputs"
            outputs.mkdir()
            (outputs / "ablation_e1.json").write_text(
                json.dumps(
                    {
                        "rows": [
                            {"mode": "off", "samples": 10, "accuracy": 0.7, "cer": 0.1},
                            {"mode": "affine", "samples": 10, "accuracy": 0.8, "cer": 0.05},
                            {"mode": "perspective", "samples": 10, "accuracy": 0.75, "cer": 0.08},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            torch.save(
                {
                    "metrics": {
                        "seed": 17,
                        "test_accuracy": 0.82,
                        "test_cer": 0.04,
                        "parameters": {"total_parameters": 123},
                    }
                },
                outputs / "e3_feature_stn_seed17.pt",
            )
            for weight, accuracy in ((0.0, 0.80), (0.1, 0.83)):
                torch.save(
                    {
                        "metrics": {
                            "seed": 17,
                            "aux_weight": weight,
                            "test_accuracy": accuracy,
                            "test_cer": 0.04,
                        }
                    },
                    outputs / f"e5_aux{weight:g}_seed17.pt",
                )

            yolo_fields = [
                "epoch",
                "metrics/precision(B)",
                "metrics/recall(B)",
                "metrics/mAP50(B)",
                "metrics/mAP50-95(B)",
            ]
            for name, map_value in (("yolo_plate", 0.70), ("yolo_plate_cbam", 0.72)):
                _write_csv(
                    outputs / "detect" / name / "results.csv",
                    yolo_fields,
                    [
                        {
                            "epoch": 1,
                            "metrics/precision(B)": 0.9,
                            "metrics/recall(B)": 0.8,
                            "metrics/mAP50(B)": 0.95,
                            "metrics/mAP50-95(B)": map_value,
                        }
                    ],
                )
                (outputs / "detect" / name / "args.yaml").write_text(
                    "epochs: 1\n", encoding="utf-8"
                )
            (outputs / "e6_validation.json").write_text(
                json.dumps(
                    {
                        "data": "data/yolo_detect/data.yaml",
                        "device": "cpu",
                        "imgsz": 416,
                        "batch": 16,
                        "variants": [
                            {
                                "variant": "yolov8n",
                                "weights": "outputs/detect/yolo_plate/weights/best.pt",
                                "weights_sha256": "baseline-hash",
                                "parameters": 3_000_000,
                                "trainable_parameters": 3_000_000,
                                "gflops": 8.0,
                                "layer9_type": "SPPF",
                                "metrics": {
                                    "metrics/precision(B)": 0.91,
                                    "metrics/recall(B)": 0.92,
                                    "metrics/mAP50(B)": 0.96,
                                    "metrics/mAP50-95(B)": 0.71,
                                },
                                "speed_ms_per_image": {"inference": 2.1},
                            },
                            {
                                "variant": "yolov8n_cbam",
                                "weights": "outputs/detect/yolo_plate_cbam/weights/best.pt",
                                "weights_sha256": "cbam-hash",
                                "parameters": 3_100_000,
                                "trainable_parameters": 3_100_000,
                                "gflops": 8.2,
                                "layer9_type": "CBAMAfter",
                                "metrics": {
                                    "metrics/precision(B)": 0.93,
                                    "metrics/recall(B)": 0.94,
                                    "metrics/mAP50(B)": 0.97,
                                    "metrics/mAP50-95(B)": 0.73,
                                },
                                "speed_ms_per_image": {"inference": 2.4},
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            for variant, accuracy in (("baseline", 0.8), ("cbam", 0.82)):
                (outputs / f"end2end_e6_{variant}.json").write_text(
                    json.dumps(
                        {
                            "samples": 10,
                            "detected": 9,
                            "detection_recall": 0.9,
                            "correct": 8,
                            "recognition_acc_given_detected": 8 / 9,
                            "end2end_accuracy": accuracy,
                        }
                    ),
                    encoding="utf-8",
                )

            seed_rows = []
            for method, values in {
                "off": [0.8, 0.9, 1.0],
                "affine": [0.7, 0.8, 0.9],
            }.items():
                for seed, accuracy in zip((17, 42, 2026), values):
                    seed_rows.append({"seed": seed, "method": method, "accuracy": accuracy})
            _write_csv(
                outputs / "report_inputs/seed_results.csv",
                ["seed", "method", "accuracy"],
                seed_rows,
            )

            payload = build_experiment_matrix(root)
            by_id = {row["experiment_id"]: row for row in payload["experiments"]}
            self.assertEqual(by_id["E3"]["status"], "complete")
            self.assertEqual(by_id["E5"]["status"], "complete")
            self.assertEqual(by_id["E6"]["status"], "complete")
            self.assertEqual(by_id["SEEDS"]["status"], "complete")

            e3 = _read_csv(outputs / "report_inputs/e3_results.csv")
            self.assertEqual({row["variant"] for row in e3}, {"image_off", "image_affine", "feature_affine"})
            e6 = _read_csv(outputs / "report_inputs/e6_results.csv")
            self.assertEqual([row["status"] for row in e6], ["complete", "complete"])
            self.assertTrue(
                all(row["detector_metric_source"] == "outputs/e6_validation.json" for row in e6)
            )
            self.assertEqual(float(e6[1]["map50_95"]), 0.73)
            seeds = {
                row["method"]: row
                for row in _read_csv(outputs / "report_inputs/seed_summary.csv")
            }
            expected_half_width = T_95_DF2 * 0.1 / math.sqrt(3)
            self.assertAlmostEqual(float(seeds["off"]["mean_accuracy"]), 0.9)
            self.assertAlmostEqual(float(seeds["off"]["sample_std"]), 0.1)
            self.assertAlmostEqual(
                float(seeds["off"]["ci95_half_width"]),
                expected_half_width,
                places=6,
            )


if __name__ == "__main__":
    unittest.main()
