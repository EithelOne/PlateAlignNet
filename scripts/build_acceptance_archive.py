#!/usr/bin/env python3
"""Build a read-only acceptance index from the artifacts already on disk.

The script never trains a model or invents a metric.  It records missing
artifacts explicitly, validates the result files it can parse, and writes a
small, reproducible acceptance bundle under ``outputs/acceptance``.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import statistics
import subprocess
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence


ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = 1


@dataclass(frozen=True)
class ArtifactSpec:
    artifact_id: str
    category: str
    path: str
    notes: str = ""


@dataclass(frozen=True)
class ExperimentSpec:
    experiment_id: str
    title: str
    scope: str
    required_artifacts: tuple[str, ...]
    optional_artifacts: tuple[str, ...] = ()
    notes: str = ""


ARTIFACT_SPECS: tuple[ArtifactSpec, ...] = (
    ArtifactSpec("manifest_base", "data", "data/ccpd_manifest_base/samples.jsonl"),
    ArtifactSpec("manifest_base_summary", "data", "data/ccpd_manifest_base/summary.json"),
    ArtifactSpec("manifest_base_large", "data", "data/ccpd_manifest_base_large/samples.jsonl"),
    ArtifactSpec("manifest_rotate", "data", "data/ccpd_manifest_rotate/samples.jsonl"),
    ArtifactSpec("manifest_tilt", "data", "data/ccpd_manifest_tilt/samples.jsonl"),
    ArtifactSpec("manifest_db", "data", "data/ccpd_manifest_db/samples.jsonl"),
    ArtifactSpec("manifest_blur", "data", "data/ccpd_manifest_blur/samples.jsonl"),
    ArtifactSpec("manifest_fn", "data", "data/ccpd_manifest_fn/samples.jsonl"),
    ArtifactSpec("manifest_challenge", "data", "data/ccpd_manifest_challenge/samples.jsonl"),
    ArtifactSpec("manifest_db_issues", "data_audit", "data/ccpd_manifest_db/issues.jsonl"),
    ArtifactSpec("manifest_db_summary", "data_audit", "data/ccpd_manifest_db/summary.json"),
    ArtifactSpec("manifest_blur_issues", "data_audit", "data/ccpd_manifest_blur/issues.jsonl"),
    ArtifactSpec("manifest_blur_summary", "data_audit", "data/ccpd_manifest_blur/summary.json"),
    ArtifactSpec("manifest_fn_issues", "data_audit", "data/ccpd_manifest_fn/issues.jsonl"),
    ArtifactSpec("manifest_fn_summary", "data_audit", "data/ccpd_manifest_fn/summary.json"),
    ArtifactSpec("manifest_challenge_issues", "data_audit", "data/ccpd_manifest_challenge/issues.jsonl"),
    ArtifactSpec("manifest_challenge_summary", "data_audit", "data/ccpd_manifest_challenge/summary.json"),
    ArtifactSpec("yolo_best", "weight", "outputs/detect/yolo_plate/weights/best.pt"),
    ArtifactSpec("yolo_last", "weight", "outputs/detect/yolo_plate/weights/last.pt"),
    ArtifactSpec("yolo_args", "config", "outputs/detect/yolo_plate/args.yaml"),
    ArtifactSpec("yolo_results", "result", "outputs/detect/yolo_plate/results.csv"),
    ArtifactSpec("yolo_log", "log", "outputs/logs/train_yolo.log"),
    ArtifactSpec("weight_off", "weight", "outputs/end2end_off.pt"),
    ArtifactSpec("weight_affine", "weight", "outputs/end2end_affine.pt"),
    ArtifactSpec("weight_perspective", "weight", "outputs/end2end_perspective.pt"),
    ArtifactSpec("weight_off_large", "weight", "outputs/end2end_off_large.pt"),
    ArtifactSpec("weight_affine_large", "weight", "outputs/end2end_affine_large.pt"),
    ArtifactSpec("weight_off_rot", "weight", "outputs/end2end_off_rot.pt"),
    ArtifactSpec("weight_affine_rot", "weight", "outputs/end2end_affine_rot.pt"),
    ArtifactSpec("weight_perspective_rot", "weight", "outputs/end2end_perspective_rot.pt"),
    ArtifactSpec("e1_json", "result", "outputs/ablation_e1.json"),
    ArtifactSpec("e1_csv", "result", "outputs/ablation_e1.csv"),
    ArtifactSpec("e1_md", "result", "outputs/ablation_e1.md"),
    ArtifactSpec("e1_log", "log", "outputs/logs/ablation_e1.log"),
    ArtifactSpec("train_off_log", "log", "outputs/logs/train_off.log"),
    ArtifactSpec("train_affine_log", "log", "outputs/logs/train_affine.log"),
    ArtifactSpec("train_perspective_log", "log", "outputs/logs/train_perspective.log"),
    ArtifactSpec("train_off_large_log", "log", "outputs/logs/train_off_large.log"),
    ArtifactSpec("train_affine_large_log", "log", "outputs/logs/train_affine_large.log"),
    ArtifactSpec("train_off_rot_log", "log", "outputs/logs/train_off_rot.log"),
    ArtifactSpec("train_affine_rot_log", "log", "outputs/logs/train_affine_rot.log"),
    ArtifactSpec(
        "train_perspective_rot_log", "log", "outputs/logs/train_perspective_rot.log"
    ),
    ArtifactSpec("e2_csv", "result", "outputs/report_inputs/e2_results.csv"),
    ArtifactSpec("e2_d2_w64", "weight", "outputs/e2_d2_w64.pt"),
    ArtifactSpec("e2_d3_w64", "weight", "outputs/e2_d3_w64.pt"),
    ArtifactSpec("e2_d4_w64", "weight", "outputs/e2_d4_w64.pt"),
    ArtifactSpec("e2_d3_w128", "weight", "outputs/e2_d3_w128.pt"),
    ArtifactSpec(
        "e3_results",
        "result",
        "outputs/report_inputs/e3_results.csv",
        "E3 evidence table, including explicit missing or partial rows.",
    ),
    ArtifactSpec("e4_csv", "result", "outputs/report_inputs/e4_history.csv"),
    ArtifactSpec("e4_scratch_joint", "weight", "outputs/e4_scratch_joint.pt"),
    ArtifactSpec("e4_warm_joint", "weight", "outputs/e4_warm_joint.pt"),
    ArtifactSpec("e4_freeze_stn", "weight", "outputs/e4_freeze_stn.pt"),
    ArtifactSpec("e4_freeze_lprnet", "weight", "outputs/e4_freeze_lprnet_then_joint.pt"),
    ArtifactSpec("e4_freeze_lprnet_history", "result", "outputs/report_inputs/e4_freeze_lprnet_history.csv"),
    ArtifactSpec(
        "e5_results",
        "result",
        "outputs/report_inputs/e5_results.csv",
        "E5 evidence table, including explicit missing or partial rows.",
    ),
    ArtifactSpec("e5_aux_0_seed17", "weight", "outputs/e5_aux0_seed17.pt"),
    ArtifactSpec(
        "e6_results",
        "result",
        "outputs/report_inputs/e6_results.csv",
        "E6 evidence table, including explicit missing or partial model evaluations.",
    ),
    ArtifactSpec(
        "e6_cbam_weight",
        "weight",
        "outputs/detect/yolo_plate_cbam/weights/best.pt",
        "Expected improved detector checkpoint for E6.",
    ),
    ArtifactSpec("e3_feature_stn", "weight", "outputs/e3_feature_stn_seed17.pt"),
    ArtifactSpec("e5_aux_01_seed17", "weight", "outputs/e5_aux0.1_seed17.pt"),
    ArtifactSpec("e6_validation", "result", "outputs/e6_validation.json"),
    ArtifactSpec("e6_end2end_baseline", "result", "outputs/end2end_e6_baseline.json"),
    ArtifactSpec("e6_end2end_cbam", "result", "outputs/end2end_e6_cbam.json"),
    ArtifactSpec("seed_csv", "result", "outputs/report_inputs/seed_results.csv"),
    ArtifactSpec("seed_off_17", "weight", "outputs/seed_off_17.pt"),
    ArtifactSpec("seed_off_42", "weight", "outputs/seed_off_42.pt"),
    ArtifactSpec("seed_off_2026", "weight", "outputs/seed_off_2026.pt"),
    ArtifactSpec("seed_affine_17", "weight", "outputs/seed_affine_17.pt"),
    ArtifactSpec("seed_affine_42", "weight", "outputs/seed_affine_42.pt"),
    ArtifactSpec("seed_affine_2026", "weight", "outputs/seed_affine_2026.pt"),
    ArtifactSpec("seed_log", "log", "outputs/logs/run_seeds_v2.log"),
    ArtifactSpec("challenge_json", "result", "outputs/challenge_eval.json"),
    ArtifactSpec("challenge_md", "result", "outputs/challenge_eval.md"),
    ArtifactSpec("end2end_json", "result", "outputs/end2end_eval.json"),
    ArtifactSpec("end2end_md", "result", "outputs/end2end_eval.md"),
    ArtifactSpec("geometry_json", "result", "outputs/report_inputs/stn_geometry_check.json"),
    ArtifactSpec("perspective_stats", "result", "outputs/report_inputs/perspective_failures.json"),
    ArtifactSpec("error_categories", "result", "outputs/report_inputs/error_categories.csv"),
    ArtifactSpec("milestones", "result", "outputs/report_inputs/milestones.csv"),
    ArtifactSpec("problem_priorities", "result", "outputs/report_inputs/problem_priorities.csv"),
)


EXPERIMENT_SPECS: tuple[ExperimentSpec, ...] = (
    ExperimentSpec(
        "DATA",
        "CCPD data manifests",
        "Base, enlarged base, rotate, tilt, db, blur, fn and challenge manifests parsed for the project.",
        (
            "manifest_base",
            "manifest_base_large",
            "manifest_rotate",
            "manifest_tilt",
            "manifest_db",
            "manifest_blur",
            "manifest_fn",
            "manifest_challenge",
        ),
        (
            "manifest_base_summary",
            "manifest_db_issues",
            "manifest_db_summary",
            "manifest_blur_issues",
            "manifest_blur_summary",
            "manifest_fn_issues",
            "manifest_fn_summary",
            "manifest_challenge_issues",
            "manifest_challenge_summary",
        ),
    ),
    ExperimentSpec(
        "YOLO",
        "YOLOv8n detector baseline",
        "Single-class detector training, validation metrics and frozen checkpoints.",
        ("yolo_best", "yolo_args", "yolo_results"),
        ("yolo_last", "yolo_log"),
    ),
    ExperimentSpec(
        "E1",
        "STN transform type ablation",
        "Off, affine and perspective modes on the base test split.",
        ("e1_json", "e1_csv", "weight_off", "weight_affine", "weight_perspective"),
        (
            "e1_md",
            "e1_log",
            "train_off_log",
            "train_affine_log",
            "train_perspective_log",
        ),
    ),
    ExperimentSpec(
        "E2",
        "Localization network depth and width",
        "Two, three and four convolution layers plus the 128-wide variant.",
        ("e2_csv", "e2_d2_w64", "e2_d3_w64", "e2_d4_w64", "e2_d3_w128"),
    ),
    ExperimentSpec(
        "E3",
        "STN insertion position and feature sharing",
        "Image-domain off/affine baselines versus a shallow feature-domain STN.",
        ("e3_results",),
        notes="Status is based on measured baseline and feature-domain rows in the result table.",
    ),
    ExperimentSpec(
        "E4",
        "Training strategy and stability",
        "Scratch joint, warm joint and freeze-recognizer-then-joint strategies.",
        ("e4_csv", "e4_scratch_joint", "e4_warm_joint", "e4_freeze_lprnet", "e4_freeze_lprnet_history"),
        ("e4_freeze_stn",),
    ),
    ExperimentSpec(
        "E5",
        "Auxiliary loss and weight selection",
        "Position-classification auxiliary loss weight comparison (lambda=0 and 0.1).",
        ("e5_results", "e5_aux_0_seed17", "e5_aux_01_seed17"),
        notes="Paired runs use seed 17 and the same initialization/data split; additional weights and seeds remain future validation.",
    ),
    ExperimentSpec(
        "E6",
        "Detector improvement and downstream impact",
        "YOLOv8n versus CBAM detector validation and paired downstream recognition evaluation.",
        ("e6_results", "e6_cbam_weight"),
        notes="Single training seed and one end-to-end test manifest; CBAM latency is higher.",
    ),
    ExperimentSpec(
        "SEEDS",
        "Multi-seed repeat",
        "Seeds 17, 42 and 2026 for off and affine modes.",
        (
            "seed_csv",
            "seed_off_17",
            "seed_off_42",
            "seed_off_2026",
            "seed_affine_17",
            "seed_affine_42",
            "seed_affine_2026",
        ),
        ("seed_log",),
    ),
    ExperimentSpec(
        "CHALLENGE",
        "Rotate, tilt, db, blur, fn and challenge evaluation",
        "Off, affine and perspective metrics currently cover rotate and tilt. Parsed db, blur, fn and challenge subsets extend the target evaluation scope; their metrics remain pending.",
        (
            "challenge_json",
            "weight_off_rot",
            "weight_affine_rot",
            "weight_perspective_rot",
        ),
        (
            "challenge_md",
            "train_off_rot_log",
            "train_affine_rot_log",
            "train_perspective_rot_log",
            "manifest_db",
            "manifest_blur",
            "manifest_fn",
            "manifest_challenge",
        ),
        notes="db/blur/fn/challenge 清单已生成，但 outputs/challenge_eval.json 尚未覆盖这四个子集；数据准备不等于评估完成。",
    ),
    ExperimentSpec(
        "END2END",
        "Detector to recognizer evaluation",
        "YOLO detection, STN rectification and LPRNet recognition on full base input images.",
        ("end2end_json", "yolo_best", "weight_affine_large"),
        ("end2end_md", "weight_affine", "train_affine_large_log"),
        notes="The result JSON records detector and recognizer SHA-256, input manifest, device, thresholds and sample count.",
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_json(path: Path, payload: object) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def _git_command(root: Path, *args: str) -> tuple[bool, str]:
    try:
        result = subprocess.run(
            ["git", "-C", str(root), *args],
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
    except (FileNotFoundError, subprocess.SubprocessError):
        return False, ""
    return result.returncode == 0, result.stdout.strip()


def build_environment(root: Path, generated_at: str) -> dict[str, object]:
    ok_commit, commit = _git_command(root, "rev-parse", "HEAD")
    ok_branch, branch = _git_command(root, "rev-parse", "--abbrev-ref", "HEAD")
    ok_status, status = _git_command(root, "status", "--porcelain")
    packages: dict[str, dict[str, str]] = {}
    for distribution in (
        "numpy",
        "Pillow",
        "streamlit",
        "torch",
        "ultralytics",
        "opencv-python",
        "opencv-python-headless",
    ):
        try:
            packages[distribution] = {
                "status": "present",
                "version": importlib.metadata.version(distribution),
            }
        except importlib.metadata.PackageNotFoundError:
            packages[distribution] = {"status": "missing", "version": ""}

    requirements = root / "requirements.txt"
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": generated_at,
        "workspace_root": str(root.resolve()),
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
        },
        "python": {
            "version": platform.python_version(),
            "implementation": platform.python_implementation(),
            "executable": sys.executable,
        },
        "packages": packages,
        "git": {
            "available": ok_commit,
            "commit": commit if ok_commit else "",
            "branch": branch if ok_branch else "",
            "dirty": bool(status) if ok_status else None,
            "changed_entry_count": len(status.splitlines()) if ok_status and status else 0,
        },
        "requirements": {
            "path": "requirements.txt",
            "status": "present" if requirements.is_file() else "missing",
            "sha256": _sha256(requirements) if requirements.is_file() else "",
        },
    }


def collect_artifacts(root: Path) -> list[dict[str, object]]:
    records: list[dict[str, object]] = []
    for spec in ARTIFACT_SPECS:
        path = root / spec.path
        present = path.is_file()
        records.append(
            {
                "artifact_id": spec.artifact_id,
                "category": spec.category,
                "path": spec.path,
                "status": "present" if present else "missing",
                "size_bytes": path.stat().st_size if present else "",
                "sha256": _sha256(path) if present else "",
                "notes": spec.notes,
            }
        )
    return records


def _presence_status(required: Sequence[str], artifacts: dict[str, dict[str, object]]) -> str:
    present = sum(artifacts[item]["status"] == "present" for item in required)
    if present == len(required):
        return "complete"
    if present == 0:
        return "missing"
    return "partial"


CHALLENGE_SUBSETS = ("rotate", "tilt", "db", "blur", "fn", "challenge")


def _is_finite_number(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _finite_float(value: object) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _challenge_missing_evaluations(root: Path) -> list[str]:
    """Return evaluation slots still missing from the six-subset challenge scope."""
    path = root / "outputs/challenge_eval.json"
    if not path.is_file():
        return [f"evaluation_{subset}" for subset in CHALLENGE_SUBSETS]
    try:
        payload = _read_json(path)
    except (OSError, ValueError, json.JSONDecodeError):
        return [f"evaluation_{subset}" for subset in CHALLENGE_SUBSETS]

    missing: list[str] = []
    for subset in CHALLENGE_SUBSETS:
        subset_payload = payload.get(subset) if isinstance(payload, dict) else None
        rows = subset_payload.get("rows") if isinstance(subset_payload, dict) else None
        modes = {
            str(row.get("mode"))
            for row in rows or []
            if isinstance(row, dict)
            and all(
                _is_finite_number(row.get(key))
                for key in ("samples", "accuracy", "cer")
            )
        }
        if modes != {"off", "affine", "perspective"}:
            missing.append(f"evaluation_{subset}")
    return missing


def _experiment_result_status(root: Path, experiment_id: str) -> tuple[str, list[str]] | None:
    """Validate generated E3/E5/E6 summary CSV status cells, not mere file presence."""
    paths = {
        "E3": root / "outputs/report_inputs/e3_results.csv",
        "E5": root / "outputs/report_inputs/e5_results.csv",
        "E6": root / "outputs/report_inputs/e6_results.csv",
    }
    path = paths.get(experiment_id)
    if path is None or not path.is_file():
        return None
    try:
        rows = _read_csv(path)
        if not rows or "status" not in rows[0]:
            return "invalid", [f"{experiment_id.lower()}_status_column"]
        statuses = [row.get("status", "").strip().lower() for row in rows]
        if any(status not in {"complete", "partial", "missing", "invalid"} for status in statuses):
            return "invalid", [f"{experiment_id.lower()}_invalid_status_value"]

        if experiment_id == "E3":
            expected = {"image_off", "image_affine", "feature_affine"}
            present = {row.get("variant") for row in rows if row.get("status") == "complete"}
            missing = [f"variant_{name}" for name in sorted(expected - present)]
            if not rows or all(row.get("status") == "missing" for row in rows):
                return "missing", missing or ["e3_results"]
            if any(row.get("status") == "invalid" for row in rows):
                return "invalid", missing
            return ("complete" if expected <= present else "partial"), missing

        if experiment_id == "E5":
            valid_rows = [row for row in rows if row.get("status") == "complete"]
            weights_by_seed: dict[str, set[str]] = defaultdict(set)
            for row in valid_rows:
                seed, weight = row.get("seed", ""), row.get("aux_weight", "")
                if seed and weight:
                    weights_by_seed[seed].add(weight)
            comparable = any(len(weights) >= 2 for weights in weights_by_seed.values())
            if any(row.get("status") == "invalid" for row in rows):
                return "invalid", []
            if comparable:
                return "complete", []
            if valid_rows:
                return "partial", ["two_aux_weights_on_same_seed"]
            return "missing", ["e5_aux_checkpoint_results"]

        expected = {"baseline", "cbam"}
        complete_rows = {
            row.get("variant")
            for row in rows
            if row.get("status") == "complete"
            and row.get("detector_status") == "complete"
            and row.get("end2end_status") == "complete"
        }
        missing = [f"variant_{name}_complete_end2end" for name in sorted(expected - complete_rows)]
        if any(row.get("status") == "invalid" for row in rows):
            return "invalid", missing
        if not rows or all(row.get("status") == "missing" for row in rows):
            return "missing", missing or ["e6_results"]
        return ("complete" if expected <= complete_rows else "partial"), missing
    except (OSError, ValueError, csv.Error):
        return "invalid", [f"{experiment_id.lower()}_results_parse_error"]


def _e4_status(root: Path) -> tuple[str, list[str]]:
    """Require a complete 25-epoch curve for each stated E4 strategy.

    A complete curve whose validation accuracy is zero is a real failed run,
    not missing evidence. The archive validates that the planned budget ran;
    it does not use the outcome metric as an acceptance threshold.
    """
    expected = {"scratch_joint", "warm_joint", "freeze_lprnet_then_joint"}
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    required_paths = (
        root / "outputs/e4_scratch_joint.pt",
        root / "outputs/e4_warm_joint.pt",
        root / "outputs/e4_freeze_lprnet_then_joint.pt",
        root / "outputs/report_inputs/e4_freeze_lprnet_history.csv",
    )
    history = root / "outputs/report_inputs/e4_history.csv"
    if history.is_file():
        try:
            for row in _read_csv(history):
                strategy = row.get("strategy", "").strip()
                step = _finite_float(row.get("step"))
                value = _finite_float(row.get("val_accuracy"))
                if strategy and step is not None and step.is_integer() and value is not None:
                    grouped[strategy].append((int(step), value))
        except (OSError, ValueError, csv.Error):
            return "invalid", ["e4_history_parse_error"]

    staged_history = root / "outputs/report_inputs/e4_freeze_lprnet_history.csv"
    if staged_history.is_file():
        try:
            for row in _read_csv(staged_history):
                step = _finite_float(row.get("epoch"))
                value = _finite_float(row.get("val_accuracy"))
                if step is not None and step.is_integer() and value is not None:
                    grouped["freeze_lprnet_then_joint"].append((int(step), value))
        except (OSError, ValueError, csv.Error):
            return "invalid", ["e4_freeze_lprnet_history_parse_error"]

    valid = {
        strategy
        for strategy in expected
        if len(grouped.get(strategy, [])) == 25
        and {step for step, _value in grouped[strategy]} == set(range(1, 26))
    }
    missing = sorted(expected - valid)
    missing_artifacts = [f"E4 strategy={strategy}" for strategy in missing]
    missing_artifacts.extend(
        path.relative_to(root).as_posix() for path in required_paths if not path.is_file()
    )
    return ("complete" if not missing_artifacts else "partial"), missing_artifacts


def build_experiment_matrix(
    artifacts: dict[str, dict[str, object]], root: Path = ROOT,
) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for spec in EXPERIMENT_SPECS:
        present = [item for item in spec.required_artifacts if artifacts[item]["status"] == "present"]
        missing = [item for item in spec.required_artifacts if artifacts[item]["status"] != "present"]
        evidence = [str(artifacts[item]["path"]) for item in present]
        optional_missing = [
            item for item in spec.optional_artifacts if artifacts[item]["status"] != "present"
        ]
        notes = spec.notes
        status = _presence_status(spec.required_artifacts, artifacts)
        if spec.experiment_id in {"E3", "E5", "E6"}:
            result_state = _experiment_result_status(root, spec.experiment_id)
            if result_state is not None:
                result_status, result_missing = result_state
                status = result_status
                missing.extend(result_missing)
        if spec.experiment_id == "E4":
            status, e4_missing = _e4_status(root)
            missing.extend(e4_missing)
        if spec.experiment_id == "CHALLENGE":
            evaluation_missing = _challenge_missing_evaluations(root)
            missing.extend(evaluation_missing)
            if status == "complete" and evaluation_missing:
                status = "partial"
        if optional_missing:
            suffix = "Optional evidence missing: " + ", ".join(optional_missing) + "."
            notes = f"{notes} {suffix}".strip()
        rows.append(
            {
                "experiment_id": spec.experiment_id,
                "title": spec.title,
                "scope": spec.scope,
                "status": status,
                "required_artifact_count": str(len(spec.required_artifacts)),
                "present_artifact_count": str(len(present)),
                "missing_artifacts": ";".join(missing),
                "evidence": ";".join(evidence),
                "notes": notes,
            }
        )
    return rows


def _required_columns(rows: list[dict[str, str]], columns: Iterable[str]) -> None:
    missing = [column for column in columns if not rows or column not in rows[0]]
    if missing:
        raise ValueError("missing columns: " + ", ".join(missing))


def _index_yolo(root: Path) -> dict[str, object]:
    rows = _read_csv(root / "outputs/detect/yolo_plate/results.csv")
    _required_columns(
        rows,
        ("epoch", "metrics/precision(B)", "metrics/recall(B)", "metrics/mAP50(B)", "metrics/mAP50-95(B)"),
    )
    if not rows:
        raise ValueError("result table is empty")
    last = rows[-1]
    best = max(rows, key=lambda row: float(row["metrics/mAP50(B)"]))
    return {
        "last_epoch": int(float(last["epoch"])),
        "last_epoch_metrics": {
            "precision": float(last["metrics/precision(B)"]),
            "recall": float(last["metrics/recall(B)"]),
            "map50": float(last["metrics/mAP50(B)"]),
            "map50_95": float(last["metrics/mAP50-95(B)"]),
        },
        "best_map50": {
            "epoch": int(float(best["epoch"])),
            "value": float(best["metrics/mAP50(B)"]),
        },
    }


def _index_e1(root: Path) -> object:
    payload = _read_json(root / "outputs/ablation_e1.json")
    if not isinstance(payload, dict) or not isinstance(payload.get("rows"), list):
        raise ValueError("expected an object with a rows list")
    modes = {
        row.get("mode")
        for row in payload["rows"]
        if isinstance(row, dict)
        and all(key in row for key in ("mode", "samples", "accuracy", "cer"))
    }
    if modes != {"off", "affine", "perspective"}:
        raise ValueError("expected valid off, affine and perspective rows")
    if payload.get("missing") or payload.get("blocked"):
        raise ValueError("result declares missing or blocked modes")
    return payload


def _index_e2(root: Path) -> dict[str, object]:
    rows = _read_csv(root / "outputs/report_inputs/e2_results.csv")
    _required_columns(rows, ("name", "conv_depth", "hidden_dim", "parameters", "accuracy"))
    parsed = [
        {
            "name": row["name"],
            "conv_depth": int(row["conv_depth"]),
            "hidden_dim": int(row["hidden_dim"]),
            "parameters": int(row["parameters"]),
            "accuracy": float(row["accuracy"]),
        }
        for row in rows
    ]
    expected = {"d2_w64", "d3_w64", "d4_w64", "d3_w128"}
    actual = {str(row["name"]) for row in parsed}
    if actual != expected:
        raise ValueError("expected E2 configurations: " + ", ".join(sorted(expected)))
    manifest = root / "data/ccpd_manifest_base/samples.jsonl"
    if manifest.is_file():
        test_samples = 0
        with manifest.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip() and json.loads(line).get("split") == "test":
                    test_samples += 1
        if test_samples:
            for row in parsed:
                correct = round(float(row["accuracy"]) * test_samples)
                measured = correct / test_samples
                if abs(measured - float(row["accuracy"])) > 0.00006:
                    raise ValueError(f"E2 {row['name']} accuracy does not match its test count")
                row["test_samples"] = test_samples
                row["correct"] = correct
                row["wilson95"] = _wilson_interval(correct, test_samples)
    for row in parsed:
        checkpoint = root / "outputs" / f"e2_{row['name']}.pt"
        if checkpoint.is_file():
            row["checkpoint_sha256"] = _sha256(checkpoint)
        row["training_seed"] = None
        row["training_epochs"] = None
        row["training_provenance_note"] = (
            "checkpoint does not store seed, epoch count, or per-epoch history"
        )
    return {"rows": parsed, "best_by_accuracy": max(parsed, key=lambda row: row["accuracy"])}


def _wilson_interval(correct: int, total: int, z: float = 1.96) -> dict[str, float]:
    """Wilson 95% interval for test-sample accuracy, not training-seed variance."""
    if total <= 0 or not 0 <= correct <= total:
        raise ValueError("Wilson interval requires 0 <= correct <= total and total > 0")
    rate = correct / total
    z2 = z * z
    denominator = 1.0 + z2 / total
    center = (rate + z2 / (2.0 * total)) / denominator
    half_width = z * math.sqrt(
        (rate * (1.0 - rate) + z2 / (4.0 * total)) / total
    ) / denominator
    return {"lower": center - half_width, "upper": center + half_width}


def _index_result_status_csv(root: Path, experiment_id: str) -> dict[str, object]:
    relative_paths = {
        "E3": "outputs/report_inputs/e3_results.csv",
        "E5": "outputs/report_inputs/e5_results.csv",
        "E6": "outputs/report_inputs/e6_results.csv",
    }
    path = root / relative_paths[experiment_id]
    rows = _read_csv(path)
    if not rows or "status" not in rows[0]:
        raise ValueError(f"{experiment_id} result CSV has no status rows")
    if any(row.get("status") != "complete" for row in rows):
        raise ValueError(f"{experiment_id} result CSV contains missing/partial rows")
    return {"rows": rows, "source_file": relative_paths[experiment_id]}


def _index_e3(root: Path) -> dict[str, object]:
    result = _index_result_status_csv(root, "E3")
    rows = result["rows"]
    expected = {"image_off", "image_affine", "feature_affine"}
    if {row.get("variant") for row in rows} != expected:  # type: ignore[union-attr]
        raise ValueError("E3 result CSV must include off, affine and feature STN rows")
    return result


def _index_e5(root: Path) -> dict[str, object]:
    result = _index_result_status_csv(root, "E5")
    rows = result["rows"]
    weights_by_seed: dict[str, set[str]] = defaultdict(set)
    for row in rows:  # type: ignore[union-attr]
        if row.get("seed") and row.get("aux_weight"):
            weights_by_seed[row["seed"]].add(row["aux_weight"])
    result["comparable_seeds"] = sorted(
        seed for seed, weights in weights_by_seed.items() if len(weights) >= 2
    )
    return result


def _index_e6(root: Path) -> dict[str, object]:
    result = _index_result_status_csv(root, "E6")
    rows = result["rows"]
    expected = {"baseline", "cbam"}
    if {row.get("variant") for row in rows} != expected:  # type: ignore[union-attr]
        raise ValueError("E6 result CSV must include baseline and cbam rows")
    if any(
        row.get("detector_status") != "complete"
        or row.get("end2end_status") != "complete"
        for row in rows  # type: ignore[union-attr]
    ):
        raise ValueError("E6 requires completed detector and end2end results for both variants")
    return result


def _index_e4(root: Path) -> dict[str, object]:
    rows = _read_csv(root / "outputs/report_inputs/e4_history.csv")
    _required_columns(rows, ("step", "strategy", "val_accuracy"))
    grouped: dict[str, list[dict[str, object]]] = defaultdict(list)
    for row in rows:
        grouped[row["strategy"]].append(
            {"step": int(row["step"]), "val_accuracy": float(row["val_accuracy"])}
        )
    expected = {"scratch_joint", "warm_joint", "freeze_stn"}
    if set(grouped) != expected:
        raise ValueError("expected historical E4 strategies: " + ", ".join(sorted(expected)))
    summary: dict[str, object] = {}
    for strategy, values in grouped.items():
        values.sort(key=lambda row: int(row["step"]))
        summary[strategy] = {
            "best": max(values, key=lambda row: float(row["val_accuracy"])),
            "final": values[-1],
            "points": len(values),
        }
    staged_path = root / "outputs/report_inputs/e4_freeze_lprnet_history.csv"
    if staged_path.is_file():
        staged_rows = _read_csv(staged_path)
        staged = [
            {"step": int(row["epoch"]), "stage": row.get("stage", ""), "val_accuracy": float(row["val_accuracy"])}
            for row in staged_rows
        ]
        if staged:
            summary["freeze_lprnet_then_joint"] = {
                "points": len(staged),
                "best": max(staged, key=lambda row: float(row["val_accuracy"])),
                "final": max(staged, key=lambda row: int(row["step"])),
            }
    return {"strategies": summary}


def _index_seeds(root: Path) -> dict[str, object]:
    rows = _read_csv(root / "outputs/report_inputs/seed_results.csv")
    _required_columns(rows, ("seed", "method", "accuracy"))
    parsed = [
        {"seed": int(row["seed"]), "method": row["method"], "accuracy": float(row["accuracy"])}
        for row in rows
    ]
    grouped: dict[str, list[float]] = defaultdict(list)
    for row in parsed:
        grouped[str(row["method"])].append(float(row["accuracy"]))
    expected_pairs = {
        (method, seed) for method in ("off", "affine") for seed in (17, 42, 2026)
    }
    actual_pairs = {(str(row["method"]), int(row["seed"])) for row in parsed}
    if actual_pairs != expected_pairs:
        raise ValueError("expected off/affine results for seeds 17, 42 and 2026")
    summary = {
        method: {
            "count": len(values),
            "mean_accuracy": statistics.mean(values),
            "sample_stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
            "min_accuracy": min(values),
            "max_accuracy": max(values),
        }
        for method, values in grouped.items()
    }
    return {
        "rows": parsed,
        "derived_summary": summary,
        "warning": "This repeat uses its own recorded training budget; do not substitute its mean for the E1 main-table accuracy.",
    }


def _index_challenge(root: Path) -> object:
    payload = _read_json(root / "outputs/challenge_eval.json")
    if not isinstance(payload, dict):
        raise ValueError("expected a JSON object")
    for subset in CHALLENGE_SUBSETS:
        subset_payload = payload.get(subset)
        if not isinstance(subset_payload, dict) or not isinstance(subset_payload.get("rows"), list):
            raise ValueError(f"missing {subset} rows")
        modes = {
            row.get("mode")
            for row in subset_payload["rows"]
            if isinstance(row, dict)
            and all(key in row for key in ("mode", "samples", "accuracy", "cer"))
        }
        if modes != {"off", "affine", "perspective"}:
            raise ValueError(f"{subset} does not contain all three valid modes")
    return payload


def _index_end2end(root: Path) -> dict[str, object]:
    payload = _read_json(root / "outputs/end2end_eval.json")
    if not isinstance(payload, dict):
        raise ValueError("expected a JSON object")
    required = (
        "samples",
        "detected",
        "detection_recall",
        "correct",
        "recognition_acc_given_detected",
        "end2end_accuracy",
    )
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError("missing fields: " + ", ".join(missing))
    samples = int(payload["samples"])
    detected = int(payload["detected"])
    correct = int(payload["correct"])
    if not 0 <= correct <= detected <= samples:
        raise ValueError("expected 0 <= correct <= detected <= samples")
    if samples <= 0:
        raise ValueError("samples must be positive")
    summary = {key: value for key, value in payload.items() if key != "failures"}
    failures = payload.get("failures", [])
    summary["recorded_failure_examples"] = len(failures) if isinstance(failures, list) else None
    return summary


INDEXERS: dict[str, Callable[[Path], object]] = {
    "YOLO": _index_yolo,
    "E1": _index_e1,
    "E2": _index_e2,
    "E3": _index_e3,
    "E4": _index_e4,
    "E5": _index_e5,
    "E6": _index_e6,
    "SEEDS": _index_seeds,
    "CHALLENGE": _index_challenge,
    "END2END": _index_end2end,
}


def build_results_index(
    root: Path, matrix: list[dict[str, str]], generated_at: str
) -> dict[str, object]:
    experiments: dict[str, object] = {}
    for row in matrix:
        experiment_id = row["experiment_id"]
        entry: dict[str, object] = {
            "status": row["status"],
            "source_files": [item for item in row["evidence"].split(";") if item],
            "missing_artifacts": [item for item in row["missing_artifacts"].split(";") if item],
        }
        indexer = INDEXERS.get(experiment_id)
        if indexer is not None and (
            row["status"] == "complete" or experiment_id == "E4"
        ):
            try:
                entry["metrics"] = indexer(root)
            except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError) as exc:
                entry["status"] = "invalid"
                entry["validation_error"] = str(exc)
                row["status"] = "invalid"
        else:
            entry["metrics"] = None
        experiments[experiment_id] = entry
    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at_utc": generated_at,
        "experiments": experiments,
    }


def _write_artifact_csv(path: Path, artifacts: list[dict[str, object]]) -> None:
    fields = ["artifact_id", "category", "path", "status", "size_bytes", "sha256", "notes"]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(artifacts)


def _write_matrix_csv(path: Path, matrix: list[dict[str, str]]) -> None:
    fields = [
        "experiment_id",
        "title",
        "scope",
        "status",
        "required_artifact_count",
        "present_artifact_count",
        "missing_artifacts",
        "evidence",
        "notes",
    ]
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(matrix)


def _reproduction_markdown(matrix: list[dict[str, str]]) -> str:
    missing = [row["experiment_id"] for row in matrix if row["status"] != "complete"]
    lines = [
        "# Reproduction guide",
        "",
        "Run all commands from the repository root. Commands that train models are intentionally",
        "separated from the cheaper evaluation and indexing commands.",
        "",
        "## Environment and tests",
        "",
        "```bash",
        "python3 -m pip install -r requirements.txt",
        "python3 -m unittest discover -s tests -v",
        "```",
        "",
        "## Rebuild evaluations from frozen artifacts",
        "",
        "```bash",
        "python3 scripts/run_ablation.py --manifest data/ccpd_manifest_base/samples.jsonl --out-dir outputs",
        "python3 scripts/run_challenge_eval.py --suffix _rot --subsets rotate,tilt,db,blur,fn,challenge --out-dir outputs",
        "python3 scripts/run_end2end_eval.py --detector outputs/detect/yolo_plate/weights/best.pt --recognizer outputs/end2end_affine_large.pt",
        "```",
        "",
        "## Re-run training experiments",
        "",
        "These commands can be expensive and overwrite their named output artifacts.",
        "",
        "```bash",
        "python3 scripts/train_yolo.py --epochs 20 --imgsz 416 --batch 16 --name yolo_plate",
        "python3 scripts/run_e2.py",
        "python3 scripts/run_e4.py",
        "python3 scripts/run_e4_staged.py --freeze-epochs 5 --joint-epochs 20 --seed 17",
        "python3 scripts/run_seeds.py",
        "python3 scripts/run_e3.py --epochs 25 --seed 17",
        "python3 scripts/run_e5.py --aux-weight 0.0 --epochs 25 --seed 17",
        "python3 scripts/run_e5.py --aux-weight 0.1 --epochs 25 --seed 17",
        "python3 scripts/train_yolo_cbam.py --epochs 20 --imgsz 416 --batch 16 --name yolo_plate_cbam",
        "python3 scripts/evaluate_e6.py --device mps",
        "python3 scripts/run_end2end_eval.py --detector outputs/detect/yolo_plate_cbam/weights/best.pt --recognizer outputs/end2end_affine_large.pt --device mps --output outputs/end2end_e6_cbam.json",
        "```",
        "",
        "## Rebuild report inputs, figures and acceptance index",
        "",
        "```bash",
        "python3 scripts/make_report_inputs.py --skip-cases",
        "python3 scripts/make_all_remaining_figures.py",
        "python3 scripts/build_acceptance_archive.py",
        "```",
        "",
        "## Remaining evidence gaps",
        "",
    ]
    if missing:
        lines.append(
            "The matrix currently records the following entries as missing, partial or invalid: "
            + ", ".join(missing)
            + "."
        )
    else:
        lines.append("No matrix entry is currently missing.")
    lines.extend(
        [
            "",
            "The commands above are reproduction procedures, not evidence that an experiment is complete. "
            "E3/E4/E5/E6 and challenge-subset status must be read from the generated matrix; incomplete "
            "training or missing paired end-to-end results remain explicitly partial/missing.",
            "",
            "## Demo",
            "",
            "```bash",
            "python3 scripts/run_demo.py",
            "```",
            "",
        ]
    )
    return "\n".join(lines)


def _readme_markdown(matrix: list[dict[str, str]], artifacts: list[dict[str, object]]) -> str:
    counts: dict[str, int] = defaultdict(int)
    for row in matrix:
        counts[row["status"]] += 1
    lines = [
        "# Acceptance archive",
        "",
        "This directory is generated from artifacts already present in the repository. It does not",
        "train models, repair results, or replace missing evidence with placeholder metrics.",
        "",
        "## Contents",
        "",
        "- `environment.json`: runtime, package and Git snapshot.",
        "- `artifact_checksums.csv`: existence, size and SHA-256 for every registered artifact.",
        "- `experiment_matrix.csv`: completion state and evidence for each experiment.",
        "- `results_index.json`: parsed metrics from valid result files.",
        "- `reproduction.md`: evaluation, training and regeneration commands.",
        "",
        "## Experiment matrix",
        "",
        "| ID | Experiment | Status | Missing required evidence |",
        "| --- | --- | --- | --- |",
    ]
    for row in matrix:
        lines.append(
            f"| {row['experiment_id']} | {row['title']} | {row['status']} | "
            f"{row['missing_artifacts'] or '-'} |"
        )
    lines.extend(
        [
            "",
            "## Summary",
            "",
            f"- Complete matrix entries: {counts.get('complete', 0)}",
            f"- Partial matrix entries: {counts.get('partial', 0)}",
            f"- Missing matrix entries: {counts.get('missing', 0)}",
            f"- Invalid matrix entries: {counts.get('invalid', 0)}",
            f"- Registered artifacts: {len(artifacts)}",
            f"- Missing registered artifacts: {sum(row['status'] == 'missing' for row in artifacts)}",
            "",
            "Regenerate this directory with `python3 scripts/build_acceptance_archive.py`.",
            "",
        ]
    )
    return "\n".join(lines)


def build_archive(root: Path = ROOT, output_dir: Path | None = None) -> dict[str, object]:
    root = root.resolve()
    output_dir = (output_dir or (root / "outputs" / "acceptance")).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    generated_at = datetime.now(timezone.utc).isoformat()

    artifacts = collect_artifacts(root)
    artifact_map = {str(row["artifact_id"]): row for row in artifacts}
    matrix = build_experiment_matrix(artifact_map, root=root)
    results = build_results_index(root, matrix, generated_at)
    environment = build_environment(root, generated_at)

    _write_json(output_dir / "environment.json", environment)
    _write_artifact_csv(output_dir / "artifact_checksums.csv", artifacts)
    _write_matrix_csv(output_dir / "experiment_matrix.csv", matrix)
    _write_json(output_dir / "results_index.json", results)
    (output_dir / "reproduction.md").write_text(
        _reproduction_markdown(matrix), encoding="utf-8"
    )
    (output_dir / "README.md").write_text(
        _readme_markdown(matrix, artifacts), encoding="utf-8"
    )

    return {
        "output_dir": str(output_dir),
        "experiments": {row["experiment_id"]: row["status"] for row in matrix},
        "registered_artifacts": len(artifacts),
        "missing_artifacts": sum(row["status"] == "missing" for row in artifacts),
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build the acceptance/reproduction archive")
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args(argv)
    summary = build_archive(args.root, args.output_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
