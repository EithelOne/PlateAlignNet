from __future__ import annotations

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.build_acceptance_archive import build_archive


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


class AcceptanceArchiveTests(unittest.TestCase):
    def test_missing_artifacts_are_recorded_without_placeholder_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "requirements.txt").write_text("numpy>=1\n", encoding="utf-8")

            summary = build_archive(root)
            archive = root / "outputs" / "acceptance"

            self.assertEqual(Path(str(summary["output_dir"])).resolve(), archive.resolve())
            for name in (
                "environment.json",
                "artifact_checksums.csv",
                "experiment_matrix.csv",
                "results_index.json",
                "reproduction.md",
                "README.md",
            ):
                self.assertTrue((archive / name).is_file(), name)

            artifacts = {row["artifact_id"]: row for row in _read_csv(archive / "artifact_checksums.csv")}
            self.assertEqual(artifacts["yolo_best"]["status"], "missing")
            self.assertEqual(artifacts["yolo_best"]["sha256"], "")
            self.assertEqual(artifacts["yolo_best"]["size_bytes"], "")

            matrix = {row["experiment_id"]: row for row in _read_csv(archive / "experiment_matrix.csv")}
            self.assertEqual(matrix["E3"]["status"], "missing")
            self.assertEqual(matrix["E5"]["status"], "missing")
            self.assertEqual(matrix["E6"]["status"], "missing")

            results = json.loads((archive / "results_index.json").read_text(encoding="utf-8"))
            self.assertIsNone(results["experiments"]["E3"]["metrics"])
            self.assertEqual(results["experiments"]["E3"]["status"], "missing")

    def test_complete_e2_is_indexed_from_real_csv_values(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result_dir = root / "outputs" / "report_inputs"
            result_dir.mkdir(parents=True)
            (result_dir / "e2_results.csv").write_text(
                "name,conv_depth,hidden_dim,parameters,accuracy\n"
                "d2_w64,2,64,129484,0.9187\n"
                "d3_w64,3,64,164364,0.9106\n"
                "d4_w64,4,64,201292,0.8943\n"
                "d3_w128,3,128,197580,0.9146\n",
                encoding="utf-8",
            )
            for name in ("d2_w64", "d3_w64", "d4_w64", "d3_w128"):
                (root / "outputs" / f"e2_{name}.pt").write_bytes(f"weight:{name}".encode())

            build_archive(root)
            archive = root / "outputs" / "acceptance"
            matrix = {row["experiment_id"]: row for row in _read_csv(archive / "experiment_matrix.csv")}
            self.assertEqual(matrix["E2"]["status"], "complete")

            results = json.loads((archive / "results_index.json").read_text(encoding="utf-8"))
            e2 = results["experiments"]["E2"]
            self.assertEqual(e2["status"], "complete")
            self.assertEqual(e2["metrics"]["best_by_accuracy"]["name"], "d2_w64")
            self.assertAlmostEqual(e2["metrics"]["best_by_accuracy"]["accuracy"], 0.9187)
            self.assertIsNone(e2["metrics"]["rows"][0]["training_epochs"])
            self.assertIn("does not store", e2["metrics"]["rows"][0]["training_provenance_note"])

            artifacts = {row["artifact_id"]: row for row in _read_csv(archive / "artifact_checksums.csv")}
            self.assertEqual(artifacts["e2_csv"]["status"], "present")
            self.assertEqual(len(artifacts["e2_csv"]["sha256"]), 64)

    def test_challenge_scope_stays_partial_until_all_six_subsets_are_evaluated(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for subset in ("base", "base_large", "rotate", "tilt", "db", "blur", "fn", "challenge"):
                path = root / "data" / f"ccpd_manifest_{subset}" / "samples.jsonl"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}\n", encoding="utf-8")
            for subset in ("db", "blur", "fn", "challenge"):
                manifest_dir = root / "data" / f"ccpd_manifest_{subset}"
                (manifest_dir / "issues.jsonl").write_text("", encoding="utf-8")
                (manifest_dir / "summary.json").write_text("{}\n", encoding="utf-8")
            for mode in ("off", "affine", "perspective"):
                (root / "outputs" / f"end2end_{mode}_rot.pt").parent.mkdir(
                    parents=True, exist_ok=True
                )
                (root / "outputs" / f"end2end_{mode}_rot.pt").write_bytes(b"weight")
            rows = [
                {"mode": mode, "samples": 20, "accuracy": 0.5, "cer": 0.1}
                for mode in ("off", "affine", "perspective")
            ]
            (root / "outputs" / "challenge_eval.json").write_text(
                json.dumps(
                    {
                        "rotate": {"rows": rows},
                        "tilt": {"rows": rows},
                    }
                ),
                encoding="utf-8",
            )
            report_inputs = root / "outputs" / "report_inputs"
            report_inputs.mkdir(parents=True, exist_ok=True)
            (report_inputs / "e3_results.csv").write_text(
                "status,variant\ncomplete,image_off\ncomplete,image_affine\nmissing,feature_affine\n",
                encoding="utf-8",
            )
            (report_inputs / "e5_results.csv").write_text(
                "status,variant,aux_weight,seed\nmissing,auxiliary_position_head,,\n",
                encoding="utf-8",
            )
            (report_inputs / "e6_results.csv").write_text(
                "status,variant,detector_status,end2end_status\n"
                "partial,baseline,complete,missing\npartial,cbam,partial,missing\n",
                encoding="utf-8",
            )

            build_archive(root)
            archive = root / "outputs" / "acceptance"
            matrix = {
                row["experiment_id"]: row
                for row in _read_csv(archive / "experiment_matrix.csv")
            }
            self.assertEqual(matrix["DATA"]["status"], "complete")
            self.assertEqual(matrix["CHALLENGE"]["status"], "partial")
            self.assertEqual(matrix["E3"]["status"], "partial")
            self.assertEqual(matrix["E5"]["status"], "missing")
            self.assertEqual(matrix["E6"]["status"], "partial")
            self.assertIn("evaluation_db", matrix["CHALLENGE"]["missing_artifacts"])
            self.assertIn("evaluation_blur", matrix["CHALLENGE"]["missing_artifacts"])

            artifacts = {
                row["artifact_id"]: row
                for row in _read_csv(archive / "artifact_checksums.csv")
            }
            for artifact_id in (
                "manifest_db",
                "manifest_db_issues",
                "manifest_db_summary",
                "manifest_blur",
                "manifest_fn",
                "manifest_challenge",
            ):
                self.assertEqual(artifacts[artifact_id]["status"], "present")

    def test_e4_short_zero_accuracy_scratch_curve_is_partial_not_invalid(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_inputs = root / "outputs" / "report_inputs"
            report_inputs.mkdir(parents=True)
            for relative in (
                "outputs/e4_scratch_joint.pt",
                "outputs/e4_warm_joint.pt",
                "outputs/e4_freeze_lprnet_then_joint.pt",
            ):
                (root / relative).write_bytes(b"test checkpoint")
            (report_inputs / "e4_history.csv").write_text(
                "step,strategy,val_accuracy\n"
                "1,scratch_joint,0.0\n2,scratch_joint,0.0\n"
                "1,warm_joint,0.8\n2,warm_joint,0.85\n"
                "1,freeze_stn,0.8\n2,freeze_stn,0.82\n",
                encoding="utf-8",
            )
            (report_inputs / "e4_freeze_lprnet_history.csv").write_text(
                "epoch,stage,val_accuracy\n1,freeze_lprnet,0.82\n2,joint,0.87\n",
                encoding="utf-8",
            )

            build_archive(root)
            archive = root / "outputs" / "acceptance"
            matrix = {
                row["experiment_id"]: row
                for row in _read_csv(archive / "experiment_matrix.csv")
            }
            self.assertEqual(matrix["E4"]["status"], "partial")
            self.assertIn("E4 strategy=scratch_joint", matrix["E4"]["missing_artifacts"])
            results = json.loads((archive / "results_index.json").read_text(encoding="utf-8"))
            self.assertIn(
                "freeze_lprnet_then_joint",
                results["experiments"]["E4"]["metrics"]["strategies"],
            )

    def test_e4_zero_accuracy_scratch_curve_is_accepted_at_full_budget(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            report_inputs = root / "outputs" / "report_inputs"
            report_inputs.mkdir(parents=True)
            for relative in (
                "outputs/e4_scratch_joint.pt",
                "outputs/e4_warm_joint.pt",
                "outputs/e4_freeze_lprnet_then_joint.pt",
            ):
                (root / relative).write_bytes(b"test checkpoint")

            historical = ["step,strategy,val_accuracy"]
            for strategy, accuracy in (
                ("scratch_joint", 0.0),
                ("warm_joint", 0.85),
                ("freeze_stn", 0.82),
            ):
                historical.extend(
                    f"{step},{strategy},{accuracy}" for step in range(1, 26)
                )
            (report_inputs / "e4_history.csv").write_text(
                "\n".join(historical) + "\n", encoding="utf-8"
            )
            staged = ["epoch,stage,val_accuracy"]
            staged.extend(
                f"{epoch},{'freeze_lprnet' if epoch <= 5 else 'joint'},0.89"
                for epoch in range(1, 26)
            )
            (report_inputs / "e4_freeze_lprnet_history.csv").write_text(
                "\n".join(staged) + "\n", encoding="utf-8"
            )

            build_archive(root)
            archive = root / "outputs" / "acceptance"
            matrix = {
                row["experiment_id"]: row
                for row in _read_csv(archive / "experiment_matrix.csv")
            }
            self.assertEqual(matrix["E4"]["status"], "complete")
            self.assertEqual(matrix["E4"]["missing_artifacts"], "")


if __name__ == "__main__":
    unittest.main()
