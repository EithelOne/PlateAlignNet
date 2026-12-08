#!/usr/bin/env python
"""汇总 E1--E6、多种子、挑战集和端到端实验的正式证据。

本脚本只读取已经存在的结果文件。缺失或损坏的产物会明确标为
``missing`` / ``invalid``，不会以默认值或推测值补齐实验数字。
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parents[1]
T_95_DF2 = 4.303
EXPECTED_SEEDS = {17, 42, 2026}
CHALLENGE_SUBSETS = ("rotate", "tilt", "db", "blur", "fn", "challenge")

E3_FIELDS = [
    "status",
    "variant",
    "insertion_position",
    "feature_sharing",
    "seed",
    "checkpoint",
    "source_artifact",
    "samples",
    "train_samples",
    "parameters",
    "best_epoch",
    "best_val_accuracy",
    "test_accuracy",
    "test_cer",
    "test_fallback",
    "test_latency_ms",
    "test_num_failures",
    "elapsed_seconds",
    "missing_reason",
]

E5_FIELDS = [
    "status",
    "variant",
    "aux_weight",
    "seed",
    "checkpoint",
    "source_artifact",
    "train_samples",
    "epochs",
    "parameters",
    "best_epoch",
    "best_val_accuracy",
    "test_accuracy",
    "test_cer",
    "test_length_error_rate",
    "test_position_accuracy",
    "test_latency_ms",
    "elapsed_seconds",
    "missing_reason",
]

E6_FIELDS = [
    "status",
    "variant",
    "detector_status",
    "end2end_status",
    "detector_results_csv",
    "detector_metric_source",
    "end2end_json",
    "validation_data",
    "validation_device",
    "validation_imgsz",
    "validation_batch",
    "weights",
    "weights_sha256",
    "parameters",
    "trainable_parameters",
    "gflops",
    "layer9_type",
    "precision",
    "recall",
    "map50",
    "map50_95",
    "preprocess_ms_per_image",
    "inference_ms_per_image",
    "loss_ms_per_image",
    "postprocess_ms_per_image",
    "epochs",
    "expected_epochs",
    "training_complete",
    "best_epoch",
    "best_precision",
    "best_recall",
    "best_map50",
    "best_map50_95",
    "last_epoch",
    "last_precision",
    "last_recall",
    "last_map50",
    "last_map50_95",
    "end2end_samples",
    "end2end_detected",
    "end2end_detection_recall",
    "end2end_correct",
    "recognition_accuracy_given_detected",
    "end2end_accuracy",
    "missing_reason",
]

SEED_FIELDS = [
    "status",
    "method",
    "n",
    "seeds",
    "mean_accuracy",
    "sample_std",
    "t_critical_95",
    "ci95_half_width",
    "ci95_lower",
    "ci95_upper",
    "min_accuracy",
    "max_accuracy",
    "source_artifact",
    "missing_reason",
]


def _relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        return str(path)


def _read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("JSON 顶层必须是对象")
    return payload


def _manifest_split_count(root: Path, split: str) -> int | None:
    summary_path = root / "data/ccpd_manifest_base/summary.json"
    if summary_path.is_file():
        try:
            summary = _read_json(summary_path)
            by_split = summary.get("by_split")
            if isinstance(by_split, dict):
                return _int(by_split.get(split))
        except (OSError, ValueError):
            pass
    manifest = root / "data/ccpd_manifest_base/samples.jsonl"
    if not manifest.is_file():
        return None
    try:
        count = 0
        with manifest.open(encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    row = json.loads(line)
                    if isinstance(row, dict) and row.get("split") == split:
                        count += 1
        return count
    except (OSError, ValueError):
        return None


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        return [
            {
                str(key).strip(): (value.strip() if isinstance(value, str) else "")
                for key, value in row.items()
                if key is not None
            }
            for row in reader
        ]


def _write_csv(path: Path, fields: list[str], rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: "" if row.get(key) is None else row.get(key) for key in fields})


def _float(value: Any) -> float | None:
    if value in (None, ""):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _int(value: Any) -> int | None:
    number = _float(value)
    if number is None or not number.is_integer():
        return None
    return int(number)


def _rounded(value: float | None, digits: int = 6) -> float | None:
    return None if value is None else round(value, digits)


def _checkpoint_payload(path: Path) -> dict[str, Any]:
    try:
        import torch
    except ImportError as exc:  # pragma: no cover - 项目运行环境已包含 torch
        raise RuntimeError("读取 checkpoint 需要 PyTorch") from exc
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(payload, dict):
        raise ValueError("checkpoint 顶层不是字典")
    return payload


def _checkpoint_metrics(payload: dict[str, Any]) -> dict[str, Any]:
    metrics = payload.get("metrics")
    if not isinstance(metrics, dict):
        raise ValueError("checkpoint 缺少 metrics 字典")
    return metrics


def _nested_number(value: Any, *keys: str) -> int | float | None:
    if not isinstance(value, dict):
        return None
    for key in keys:
        number = _float(value.get(key))
        if number is not None:
            return int(number) if number.is_integer() else number
    return None


def _seed_from_payload(payload: dict[str, Any], metrics: dict[str, Any]) -> int | None:
    seed = _int(metrics.get("seed"))
    if seed is not None:
        return seed
    run_config = payload.get("run_config")
    return _int(run_config.get("seed")) if isinstance(run_config, dict) else None


def _overall_status(statuses: Iterable[str]) -> str:
    values = list(statuses)
    if values and all(value == "complete" for value in values):
        return "complete"
    if any(value in {"complete", "partial"} for value in values):
        return "partial"
    if any(value == "invalid" for value in values):
        return "invalid"
    return "missing"


def _entry(
    experiment_id: str,
    title: str,
    status: str,
    summary: str,
    *,
    source_files: Iterable[str] = (),
    missing_artifacts: Iterable[str] = (),
    metrics: Any = None,
) -> dict[str, Any]:
    return {
        "experiment_id": experiment_id,
        "title": title,
        "status": status,
        "summary": summary,
        "source_files": list(dict.fromkeys(item for item in source_files if item)),
        "missing_artifacts": list(
            dict.fromkeys(item for item in missing_artifacts if item)
        ),
        "metrics": metrics,
    }


def summarize_e3(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """合并 E1 的 off/affine 基线与 E3 特征域 STN checkpoint。"""
    e1_path = root / "outputs" / "ablation_e1.json"
    rows: list[dict[str, Any]] = []
    sources: list[str] = []
    missing: list[str] = []
    baseline_specs = {
        "off": ("image_off", "none", "none"),
        "affine": ("image_affine", "input_image", "separate_image_stn"),
    }
    e1_by_mode: dict[str, dict[str, Any]] = {}
    e1_error = ""
    if e1_path.exists():
        sources.append(_relative(root, e1_path))
        try:
            payload = _read_json(e1_path)
            raw_rows = payload.get("rows")
            if not isinstance(raw_rows, list):
                raise ValueError("缺少 rows 列表")
            e1_by_mode = {
                str(row.get("mode")): row
                for row in raw_rows
                if isinstance(row, dict) and row.get("mode") is not None
            }
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            e1_error = str(exc)
    else:
        missing.append(_relative(root, e1_path))

    for mode, (variant, insertion, sharing) in baseline_specs.items():
        source = e1_by_mode.get(mode)
        if source is None:
            rows.append(
                {
                    "status": "invalid" if e1_error else "missing",
                    "variant": variant,
                    "insertion_position": insertion,
                    "feature_sharing": sharing,
                    "source_artifact": _relative(root, e1_path),
                    "missing_reason": e1_error or f"E1 缺少 {mode} 行",
                }
            )
            continue
        accuracy = _float(source.get("accuracy"))
        cer = _float(source.get("cer"))
        valid = accuracy is not None and cer is not None
        checkpoint = str(source.get("checkpoint", ""))
        if checkpoint and "/" not in checkpoint:
            checkpoint = f"outputs/{checkpoint}"
        rows.append(
            {
                "status": "complete" if valid else "invalid",
                "variant": variant,
                "insertion_position": insertion,
                "feature_sharing": sharing,
                "checkpoint": checkpoint,
                "source_artifact": _relative(root, e1_path),
                "samples": _int(source.get("samples")),
                "parameters": _int(source.get("parameters")),
                "test_accuracy": accuracy,
                "test_cer": cer,
                "test_fallback": _float(source.get("fallback")),
                "test_latency_ms": _float(source.get("latency_ms")),
                "test_num_failures": _int(source.get("num_failures")),
                "missing_reason": "" if valid else "E1 行缺少 accuracy 或 cer",
            }
        )

    feature_paths = sorted((root / "outputs").glob("e3_feature_stn_seed*.pt"))
    if not feature_paths:
        pattern = "outputs/e3_feature_stn_seed*.pt"
        missing.append(pattern)
        rows.append(
            {
                "status": "missing",
                "variant": "feature_affine",
                "insertion_position": "shallow_feature",
                "feature_sharing": "shared_shallow_features",
                "source_artifact": pattern,
                "missing_reason": "未找到特征域 STN checkpoint",
            }
        )
    for path in feature_paths:
        relative = _relative(root, path)
        sources.append(relative)
        row: dict[str, Any] = {
            "variant": "feature_affine",
            "insertion_position": "shallow_feature",
            "feature_sharing": "shared_shallow_features",
            "checkpoint": relative,
            "source_artifact": relative,
        }
        try:
            payload = _checkpoint_payload(path)
            metrics = _checkpoint_metrics(payload)
            accuracy = _float(metrics.get("test_accuracy"))
            cer = _float(metrics.get("test_cer"))
            if accuracy is None or cer is None:
                raise ValueError("metrics 缺少 test_accuracy 或 test_cer")
            seed = _seed_from_payload(payload, metrics)
            if seed is None:
                match = re.search(r"seed(-?\d+)", path.stem)
                seed = int(match.group(1)) if match else None
            row.update(
                {
                    "status": "complete",
                    "seed": seed,
                    "train_samples": _int(metrics.get("train_samples")),
                    "parameters": _nested_number(
                        metrics.get("parameters"), "total_parameters", "parameters"
                    ),
                    "best_epoch": _int(metrics.get("best_epoch")),
                    "best_val_accuracy": _float(metrics.get("best_val_accuracy")),
                    "test_accuracy": accuracy,
                    "test_cer": cer,
                    "test_fallback": _float(metrics.get("test_fallback")),
                    "test_latency_ms": _float(metrics.get("test_latency_ms")),
                    "test_num_failures": _int(metrics.get("test_num_failures")),
                    "elapsed_seconds": _float(metrics.get("elapsed_seconds")),
                    "missing_reason": "",
                }
            )
        except Exception as exc:  # checkpoint 可能损坏或结构不兼容
            row.update({"status": "invalid", "missing_reason": str(exc)})
        rows.append(row)

    out = root / "outputs" / "report_inputs" / "e3_results.csv"
    _write_csv(out, E3_FIELDS, rows)
    statuses = [str(row["status"]) for row in rows]
    status = _overall_status(statuses)
    complete_rows = [row for row in rows if row["status"] == "complete"]
    summary = (
        f"{len(complete_rows)}/{len(rows)} 行具有正式指标"
        if complete_rows
        else "没有可用的 E3 指标"
    )
    return rows, _entry(
        "E3",
        "STN insertion position and feature sharing",
        status,
        summary,
        source_files=sources + [_relative(root, out)],
        missing_artifacts=missing,
        metrics={"rows": complete_rows},
    )


def summarize_e5(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    paths = sorted((root / "outputs").glob("e5_aux*_seed*.pt"))
    rows: list[dict[str, Any]] = []
    sources: list[str] = []
    missing: list[str] = []
    if not paths:
        pattern = "outputs/e5_aux*_seed*.pt"
        missing.append(pattern)
        rows.append(
            {
                "status": "missing",
                "variant": "auxiliary_position_head",
                "source_artifact": pattern,
                "missing_reason": "未找到 E5 checkpoint",
            }
        )
    for path in paths:
        relative = _relative(root, path)
        sources.append(relative)
        row: dict[str, Any] = {
            "variant": "auxiliary_position_head",
            "checkpoint": relative,
            "source_artifact": relative,
        }
        try:
            payload = _checkpoint_payload(path)
            metrics = _checkpoint_metrics(payload)
            accuracy = _float(metrics.get("test_accuracy"))
            cer = _float(metrics.get("test_cer"))
            if accuracy is None or cer is None:
                raise ValueError("metrics 缺少 test_accuracy 或 test_cer")
            seed = _seed_from_payload(payload, metrics)
            aux_weight = _float(metrics.get("aux_weight"))
            run_config = payload.get("run_config")
            history = payload.get("history")
            if aux_weight is None and isinstance(run_config, dict):
                aux_weight = _float(run_config.get("aux_weight"))
            if aux_weight is None or seed is None:
                match = re.search(r"aux([^_]+)_seed(-?\d+)", path.stem)
                if match:
                    aux_weight = aux_weight if aux_weight is not None else _float(match.group(1))
                    seed = seed if seed is not None else int(match.group(2))
            row.update(
                {
                    "status": "complete",
                    "aux_weight": aux_weight,
                    "seed": seed,
                    "train_samples": _int(metrics.get("train_samples")),
                    "epochs": len(history) if isinstance(history, list) else (
                        _int(run_config.get("epochs")) if isinstance(run_config, dict) else None
                    ),
                    "parameters": _nested_number(
                        metrics.get("parameters"), "total_parameters", "parameters"
                    ),
                    "best_epoch": _int(metrics.get("best_epoch")),
                    "best_val_accuracy": _float(metrics.get("best_val_accuracy")),
                    "test_accuracy": accuracy,
                    "test_cer": cer,
                    "test_length_error_rate": _float(
                        metrics.get("test_length_error_rate")
                    ),
                    "test_position_accuracy": _float(
                        metrics.get("test_position_accuracy")
                    ),
                    "test_latency_ms": _float(metrics.get("test_latency_ms")),
                    "elapsed_seconds": _float(metrics.get("elapsed_seconds")),
                    "missing_reason": "",
                }
            )
            if row["train_samples"] is None:
                row["train_samples"] = _manifest_split_count(root, "train")
        except Exception as exc:
            row.update({"status": "invalid", "missing_reason": str(exc)})
        rows.append(row)

    out = root / "outputs" / "report_inputs" / "e5_results.csv"
    _write_csv(out, E5_FIELDS, rows)
    complete_rows = [row for row in rows if row["status"] == "complete"]
    weights_by_seed: dict[Any, set[Any]] = defaultdict(set)
    for row in complete_rows:
        if row.get("seed") is not None and row.get("aux_weight") is not None:
            weights_by_seed[row["seed"]].add(row["aux_weight"])
    comparable_seeds = [
        seed for seed, weights in weights_by_seed.items() if len(weights) >= 2
    ]
    distinct_weights = {
        row.get("aux_weight")
        for row in complete_rows
        if row.get("aux_weight") is not None
    }
    if comparable_seeds:
        status = "complete"
    elif complete_rows:
        status = "partial"
        missing.append("至少另一个 aux_weight 对照 checkpoint")
    else:
        status = _overall_status(str(row["status"]) for row in rows)
    return rows, _entry(
        "E5",
        "Auxiliary loss and weight selection",
        status,
        f"{len(complete_rows)} 个有效 checkpoint，{len(distinct_weights)} 个辅助损失权重；"
        f"可比种子={','.join(str(seed) for seed in sorted(comparable_seeds)) or '无'}",
        source_files=sources + [_relative(root, out)],
        missing_artifacts=missing,
        metrics={"rows": complete_rows},
    )


def _summarize_yolo_results(path: Path) -> dict[str, Any]:
    rows = _read_csv(path)
    required = [
        "epoch",
        "metrics/precision(B)",
        "metrics/recall(B)",
        "metrics/mAP50(B)",
        "metrics/mAP50-95(B)",
    ]
    if not rows:
        raise ValueError("results.csv 没有数据行")
    missing = [key for key in required if key not in rows[0]]
    if missing:
        raise ValueError("results.csv 缺少列: " + ", ".join(missing))

    parsed: list[dict[str, float]] = []
    for row in rows:
        values = {key: _float(row.get(key)) for key in required}
        if any(value is None for value in values.values()):
            raise ValueError("results.csv 包含非数值核心指标")
        parsed.append({key: float(value) for key, value in values.items() if value is not None})
    best = max(parsed, key=lambda row: row["metrics/mAP50-95(B)"])
    last = parsed[-1]
    expected_epochs: int | None = None
    args_path = path.parent / "args.yaml"
    if args_path.exists():
        match = re.search(
            r"^\s*epochs:\s*(\d+)\s*$",
            args_path.read_text(encoding="utf-8"),
            flags=re.MULTILINE,
        )
        if match:
            expected_epochs = int(match.group(1))

    def metrics(row: dict[str, float], prefix: str) -> dict[str, Any]:
        return {
            f"{prefix}_epoch": int(row["epoch"]),
            f"{prefix}_precision": row["metrics/precision(B)"],
            f"{prefix}_recall": row["metrics/recall(B)"],
            f"{prefix}_map50": row["metrics/mAP50(B)"],
            f"{prefix}_map50_95": row["metrics/mAP50-95(B)"],
        }

    return {
        "epochs": len(parsed),
        "expected_epochs": expected_epochs,
        "training_complete": expected_epochs is None or len(parsed) >= expected_epochs,
        **metrics(best, "best"),
        **metrics(last, "last"),
    }


def _summarize_end2end(path: Path) -> dict[str, Any]:
    payload = _read_json(path)
    required = [
        "samples",
        "detected",
        "detection_recall",
        "correct",
        "recognition_acc_given_detected",
        "end2end_accuracy",
    ]
    missing = [key for key in required if _float(payload.get(key)) is None]
    if missing:
        raise ValueError("端到端 JSON 缺少数值字段: " + ", ".join(missing))
    samples = _int(payload["samples"])
    detected = _int(payload["detected"])
    correct = _int(payload["correct"])
    if samples is None or detected is None or correct is None:
        raise ValueError("samples/detected/correct 必须是整数")
    if not 0 <= correct <= detected <= samples:
        raise ValueError("必须满足 0 <= correct <= detected <= samples")
    return {
        "end2end_samples": samples,
        "end2end_detected": detected,
        "end2end_detection_recall": _float(payload["detection_recall"]),
        "end2end_correct": correct,
        "recognition_accuracy_given_detected": _float(
            payload["recognition_acc_given_detected"]
        ),
        "end2end_accuracy": _float(payload["end2end_accuracy"]),
    }


def _first_number(mapping: dict[str, Any], *keys: str) -> float | None:
    for key in keys:
        value = _float(mapping.get(key))
        if value is not None:
            return value
    return None


def _canonical_e6_variant(value: Any) -> str | None:
    name = str(value).strip().lower()
    if name in {"baseline", "yolov8n", "yolo_plate"}:
        return "baseline"
    if name in {"cbam", "yolov8n_cbam", "yolo_plate_cbam"}:
        return "cbam"
    return None


def _summarize_e6_validation(root: Path, path: Path) -> dict[str, dict[str, Any]]:
    payload = _read_json(path)
    variants = payload.get("variants")
    if not isinstance(variants, list):
        raise ValueError("e6_validation.json 缺少 variants 列表")
    common = {
        "validation_data": payload.get("data"),
        "validation_device": payload.get("device"),
        "validation_imgsz": _int(payload.get("imgsz")),
        "validation_batch": _int(payload.get("batch")),
        "detector_metric_source": _relative(root, path),
    }
    parsed: dict[str, dict[str, Any]] = {}
    for raw in variants:
        if not isinstance(raw, dict):
            raise ValueError("variants 项必须是对象")
        variant = _canonical_e6_variant(raw.get("variant"))
        if variant is None:
            raise ValueError(f"无法识别 E6 variant: {raw.get('variant')}")
        if variant in parsed:
            raise ValueError(f"E6 variant 重复: {variant}")
        metrics = raw.get("metrics")
        speed = raw.get("speed_ms_per_image")
        if not isinstance(metrics, dict) or not isinstance(speed, dict):
            raise ValueError(f"{variant} 缺少 metrics 或 speed_ms_per_image")
        precision = _first_number(metrics, "metrics/precision(B)", "precision")
        recall = _first_number(metrics, "metrics/recall(B)", "recall")
        map50 = _first_number(metrics, "metrics/mAP50(B)", "map50")
        map50_95 = _first_number(metrics, "metrics/mAP50-95(B)", "map50_95")
        parameters = _int(raw.get("parameters"))
        inference_ms = _first_number(speed, "inference")
        required = {
            "precision": precision,
            "recall": recall,
            "map50": map50,
            "map50_95": map50_95,
            "parameters": parameters,
            "inference speed": inference_ms,
        }
        missing = [name for name, value in required.items() if value is None]
        if missing:
            raise ValueError(f"{variant} 缺少数值字段: {', '.join(missing)}")
        weights_value = str(raw.get("weights", ""))
        weights_path = Path(weights_value) if weights_value else None
        if weights_path is not None and weights_path.is_absolute():
            weights_value = _relative(root, weights_path)
        parsed[variant] = {
            **common,
            "weights": weights_value,
            "weights_sha256": raw.get("weights_sha256"),
            "parameters": parameters,
            "trainable_parameters": _int(raw.get("trainable_parameters")),
            "gflops": _float(raw.get("gflops")),
            "layer9_type": raw.get("layer9_type"),
            "precision": precision,
            "recall": recall,
            "map50": map50,
            "map50_95": map50_95,
            "preprocess_ms_per_image": _first_number(speed, "preprocess"),
            "inference_ms_per_image": inference_ms,
            "loss_ms_per_image": _first_number(speed, "loss"),
            "postprocess_ms_per_image": _first_number(speed, "postprocess"),
        }
    return parsed


def summarize_e6(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    specs = {
        "baseline": (
            root / "outputs/detect/yolo_plate/results.csv",
            root / "outputs/end2end_e6_baseline.json",
        ),
        "cbam": (
            root / "outputs/detect/yolo_plate_cbam/results.csv",
            root / "outputs/end2end_e6_cbam.json",
        ),
    }
    rows: list[dict[str, Any]] = []
    sources: list[str] = []
    missing: list[str] = []
    validation_path = root / "outputs/e6_validation.json"
    validation: dict[str, dict[str, Any]] | None = None
    validation_error = ""
    if validation_path.exists():
        sources.append(_relative(root, validation_path))
        try:
            validation = _summarize_e6_validation(root, validation_path)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            validation_error = str(exc)
    for variant, (detector_path, end2end_path) in specs.items():
        row: dict[str, Any] = {
            "variant": variant,
            "detector_results_csv": _relative(root, detector_path),
            "end2end_json": _relative(root, end2end_path),
        }
        reasons: list[str] = []
        if validation_error:
            detector_status = "invalid"
            reasons.append(f"同条件验证结果无效: {validation_error}")
        elif validation is not None:
            validation_row = validation.get(variant)
            if validation_row is None:
                detector_status = "invalid"
                reasons.append(f"同条件验证结果缺少 {variant} 变体")
            else:
                row.update(validation_row)
                detector_status = "complete"
        elif detector_path.exists():
            sources.append(_relative(root, detector_path))
            args_path = detector_path.parent / "args.yaml"
            if args_path.exists():
                sources.append(_relative(root, args_path))
            try:
                row.update(_summarize_yolo_results(detector_path))
                if row["training_complete"]:
                    detector_status = "complete"
                else:
                    detector_status = "partial"
                    reasons.append(
                        f"检测训练仅有 {row['epochs']}/{row['expected_epochs']} 轮"
                    )
                row.update(
                    {
                        "detector_metric_source": _relative(root, detector_path),
                        "precision": row.get("best_precision"),
                        "recall": row.get("best_recall"),
                        "map50": row.get("best_map50"),
                        "map50_95": row.get("best_map50_95"),
                    }
                )
            except (OSError, ValueError) as exc:
                detector_status = "invalid"
                reasons.append(f"检测结果无效: {exc}")
        else:
            detector_status = "missing"
            missing.append(_relative(root, detector_path))
            reasons.append("缺少检测 results.csv")

        if end2end_path.exists():
            sources.append(_relative(root, end2end_path))
            try:
                row.update(_summarize_end2end(end2end_path))
                end2end_status = "complete"
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                end2end_status = "invalid"
                reasons.append(f"端到端结果无效: {exc}")
        else:
            end2end_status = "missing"
            missing.append(_relative(root, end2end_path))
            reasons.append("缺少端到端 JSON")

        if "invalid" in (detector_status, end2end_status):
            status = "invalid"
        elif detector_status == end2end_status == "complete":
            status = "complete"
        elif detector_status == end2end_status == "missing":
            status = "missing"
        else:
            status = "partial"
        row.update(
            {
                "status": status,
                "detector_status": detector_status,
                "end2end_status": end2end_status,
                "missing_reason": "; ".join(reasons),
            }
        )
        rows.append(row)

    out = root / "outputs" / "report_inputs" / "e6_results.csv"
    _write_csv(out, E6_FIELDS, rows)
    status = _overall_status(str(row["status"]) for row in rows)
    complete_rows = [row for row in rows if row["status"] == "complete"]
    return rows, _entry(
        "E6",
        "YOLO baseline versus CBAM detector and downstream impact",
        status,
        f"{len(complete_rows)}/2 个检测器同时具备检测与端到端证据",
        source_files=sources + [_relative(root, out)],
        missing_artifacts=missing,
        metrics={"rows": rows},
    )


def summarize_seeds(root: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    source = root / "outputs/report_inputs/seed_results.csv"
    grouped: dict[str, list[tuple[int, float]]] = defaultdict(list)
    parse_errors: list[str] = []
    sources: list[str] = []
    missing: list[str] = []
    if source.exists():
        sources.append(_relative(root, source))
        try:
            for index, raw in enumerate(_read_csv(source), start=2):
                method = raw.get("method", "")
                seed = _int(raw.get("seed"))
                accuracy = _float(raw.get("accuracy"))
                if not method or seed is None or accuracy is None:
                    parse_errors.append(f"第 {index} 行缺少 method/seed/accuracy")
                    continue
                grouped[method].append((seed, accuracy))
        except OSError as exc:
            parse_errors.append(str(exc))
    else:
        missing.append(_relative(root, source))

    methods = sorted(set(grouped) | {"off", "affine"})
    rows: list[dict[str, Any]] = []
    for method in methods:
        pairs = grouped.get(method, [])
        if not pairs:
            rows.append(
                {
                    "status": "invalid" if parse_errors else "missing",
                    "method": method,
                    "n": 0,
                    "source_artifact": _relative(root, source),
                    "missing_reason": "; ".join(parse_errors)
                    or "没有可用的种子结果",
                }
            )
            continue
        seeds = [seed for seed, _accuracy in pairs]
        accuracies = [accuracy for _seed, accuracy in pairs]
        unique_seed_set = set(seeds)
        complete = (
            len(pairs) == 3
            and len(unique_seed_set) == 3
            and unique_seed_set == EXPECTED_SEEDS
        )
        mean = statistics.mean(accuracies)
        sample_std = statistics.stdev(accuracies) if len(accuracies) >= 2 else None
        half_width = (
            T_95_DF2 * sample_std / math.sqrt(3)
            if complete and sample_std is not None
            else None
        )
        reason = ""
        if not complete:
            reason = "95% CI 仅在种子 17/42/2026 全部存在时计算"
        if parse_errors:
            reason = "; ".join(filter(None, [reason, *parse_errors]))
        rows.append(
            {
                "status": "complete" if complete and not parse_errors else "partial",
                "method": method,
                "n": len(accuracies),
                "seeds": ";".join(str(seed) for seed in sorted(unique_seed_set)),
                "mean_accuracy": _rounded(mean),
                "sample_std": _rounded(sample_std),
                "t_critical_95": T_95_DF2 if half_width is not None else None,
                "ci95_half_width": _rounded(half_width),
                "ci95_lower": _rounded(mean - half_width)
                if half_width is not None
                else None,
                "ci95_upper": _rounded(mean + half_width)
                if half_width is not None
                else None,
                "min_accuracy": _rounded(min(accuracies)),
                "max_accuracy": _rounded(max(accuracies)),
                "source_artifact": _relative(root, source),
                "missing_reason": reason,
            }
        )

    out = root / "outputs/report_inputs/seed_summary.csv"
    _write_csv(out, SEED_FIELDS, rows)
    expected_rows = [row for row in rows if row["method"] in {"off", "affine"}]
    status = _overall_status(str(row["status"]) for row in expected_rows)
    return rows, _entry(
        "SEEDS",
        "Multi-seed repeat with 95% confidence intervals",
        status,
        "三种子均值、样本标准差与 t(2)=4.303 的 95% CI",
        source_files=sources + [_relative(root, out)],
        missing_artifacts=missing,
        metrics={"t_critical_95_df2": T_95_DF2, "rows": rows},
    )


def _matrix_e1(root: Path) -> dict[str, Any]:
    path = root / "outputs/ablation_e1.json"
    if not path.exists():
        return _entry(
            "E1", "STN transform type ablation", "missing", "缺少 E1 主表",
            missing_artifacts=[_relative(root, path)],
        )
    try:
        payload = _read_json(path)
        rows = payload.get("rows")
        if not isinstance(rows, list):
            raise ValueError("缺少 rows 列表")
        valid = [row for row in rows if isinstance(row, dict)]
        modes = {str(row.get("mode")) for row in valid}
        expected = {"off", "affine", "perspective"}
        complete = expected <= modes and all(
            _float(row.get("accuracy")) is not None and _float(row.get("cer")) is not None
            for row in valid
            if row.get("mode") in expected
        )
        best = max(
            (row for row in valid if _float(row.get("accuracy")) is not None),
            key=lambda row: float(row["accuracy"]),
            default=None,
        )
        missing_modes = sorted(expected - modes)
        return _entry(
            "E1",
            "STN transform type ablation",
            "complete" if complete else "partial",
            (
                f"最佳模式 {best.get('mode')}，accuracy={float(best['accuracy']):.4f}"
                if best
                else "没有有效 accuracy"
            ),
            source_files=[_relative(root, path)],
            missing_artifacts=[f"E1 mode={mode}" for mode in missing_modes],
            metrics=payload,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _entry(
            "E1", "STN transform type ablation", "invalid", str(exc),
            source_files=[_relative(root, path)],
        )


def _matrix_e2(root: Path) -> dict[str, Any]:
    path = root / "outputs/report_inputs/e2_results.csv"
    if not path.exists():
        return _entry(
            "E2", "Localization network depth and width", "missing", "缺少 E2 结果",
            missing_artifacts=[_relative(root, path)],
        )
    try:
        rows = _read_csv(path)
        valid = [
            {
                **row,
                "accuracy": _float(row.get("accuracy")),
                "parameters": _int(row.get("parameters")),
            }
            for row in rows
            if row.get("name") and _float(row.get("accuracy")) is not None
        ]
        expected = {"d2_w64", "d3_w64", "d4_w64", "d3_w128"}
        names = {str(row["name"]) for row in valid}
        best = max(valid, key=lambda row: float(row["accuracy"]), default=None)
        return _entry(
            "E2",
            "Localization network depth and width",
            "complete" if expected <= names else "partial",
            (
                f"最佳配置 {best['name']}，accuracy={float(best['accuracy']):.4f}"
                if best
                else "没有有效 E2 行"
            ),
            source_files=[_relative(root, path)],
            missing_artifacts=[f"E2 config={name}" for name in sorted(expected - names)],
            metrics={"rows": valid, "best": best},
        )
    except OSError as exc:
        return _entry(
            "E2", "Localization network depth and width", "invalid", str(exc),
            source_files=[_relative(root, path)],
        )


def _matrix_e4(root: Path) -> dict[str, Any]:
    path = root / "outputs/report_inputs/e4_history.csv"
    if not path.exists():
        return _entry(
            "E4", "Training strategy comparison", "missing", "缺少 E4 历史",
            missing_artifacts=[_relative(root, path)],
        )
    try:
        grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for row in _read_csv(path):
            step = _int(row.get("step"))
            accuracy = _float(row.get("val_accuracy"))
            strategy = row.get("strategy", "")
            if strategy and step is not None and accuracy is not None:
                grouped[strategy].append({"step": step, "val_accuracy": accuracy})
        expected = {"scratch_joint", "warm_joint", "freeze_lprnet_then_joint"}
        summary: dict[str, Any] = {}
        for strategy, values in grouped.items():
            values.sort(key=lambda item: int(item["step"]))
            summary[strategy] = {
                "points": len(values),
                "best": max(values, key=lambda item: float(item["val_accuracy"])),
                "final": values[-1],
            }
        staged_path = root / "outputs/report_inputs/e4_freeze_lprnet_history.csv"
        if staged_path.exists():
            for row in _read_csv(staged_path):
                step = _int(row.get("epoch"))
                accuracy = _float(row.get("val_accuracy"))
                if step is not None and accuracy is not None:
                    grouped["freeze_lprnet_then_joint"].append(
                        {"step": step, "val_accuracy": accuracy}
                    )
            staged_values = grouped.get("freeze_lprnet_then_joint", [])
            if staged_values:
                staged_values.sort(key=lambda item: int(item["step"]))
                summary["freeze_lprnet_then_joint"] = {
                    "points": len(staged_values),
                    "best": max(
                        staged_values, key=lambda item: float(item["val_accuracy"])
                    ),
                    "final": staged_values[-1],
                }
        invalid = []
        valid_expected = {
            strategy
            for strategy in expected & set(grouped)
            if len(grouped[strategy]) == 25
            and {int(row["step"]) for row in grouped[strategy]} == set(range(1, 26))
        }
        missing = [f"E4 strategy={strategy}" for strategy in sorted(expected - valid_expected)]
        required_checkpoints = (
            root / "outputs/e4_scratch_joint.pt",
            root / "outputs/e4_warm_joint.pt",
            root / "outputs/e4_freeze_lprnet_then_joint.pt",
            staged_path,
        )
        missing.extend(
            _relative(root, checkpoint)
            for checkpoint in required_checkpoints
            if not checkpoint.is_file()
        )
        status = "complete" if not missing else "partial"
        sources = [_relative(root, path)]
        if staged_path.exists():
            sources.append(_relative(root, staged_path))
        sources.extend(
            _relative(root, checkpoint)
            for checkpoint in required_checkpoints
            if checkpoint.is_file()
        )
        return _entry(
            "E4",
            "Training strategy comparison",
            status,
            f"{len(valid_expected)}/3 种预期策略具有完整 25 轮验证曲线；单种子结果",
            source_files=sources,
            missing_artifacts=[
                *[f"E4 strategy={name}" for name in missing],
                *[f"E4 invalid strategy={name}" for name in invalid],
            ],
            metrics={"strategies": summary},
        )
    except OSError as exc:
        return _entry(
            "E4", "Training strategy comparison", "invalid", str(exc),
            source_files=[_relative(root, path)],
        )


def _matrix_challenge(root: Path) -> dict[str, Any]:
    path = root / "outputs/challenge_eval.json"
    if not path.exists():
        return _entry(
            "CHALLENGE", "Rotate, tilt, db, blur, fn and challenge evaluation", "missing",
            "缺少挑战集结果", missing_artifacts=[_relative(root, path)],
        )
    try:
        payload = _read_json(path)
        missing_parts: list[str] = []
        for subset in CHALLENGE_SUBSETS:
            subset_payload = payload.get(subset)
            rows = subset_payload.get("rows") if isinstance(subset_payload, dict) else None
            modes = {
                str(row.get("mode"))
                for row in rows or []
                if isinstance(row, dict) and _float(row.get("accuracy")) is not None
            }
            for mode in {"off", "affine", "perspective"} - modes:
                missing_parts.append(f"{subset}/{mode}")
        return _entry(
            "CHALLENGE",
            "Rotate, tilt, db, blur, fn and challenge evaluation",
            "complete" if not missing_parts else "partial",
            "六个挑战子集上的 off、affine、perspective 对照",
            source_files=[_relative(root, path)],
            missing_artifacts=missing_parts,
            metrics=payload,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _entry(
            "CHALLENGE", "Rotate, tilt, db, blur, fn and challenge evaluation", "invalid", str(exc),
            source_files=[_relative(root, path)],
        )


def _matrix_end2end(root: Path) -> dict[str, Any]:
    path = root / "outputs/end2end_eval.json"
    if not path.exists():
        return _entry(
            "END2END", "Detector-to-recognizer evaluation", "missing",
            "缺少端到端评估", missing_artifacts=[_relative(root, path)],
        )
    try:
        metrics = _summarize_end2end(path)
        return _entry(
            "END2END",
            "Detector-to-recognizer evaluation",
            "complete",
            f"end-to-end accuracy={float(metrics['end2end_accuracy']):.4f}",
            source_files=[_relative(root, path)],
            metrics=metrics,
        )
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return _entry(
            "END2END", "Detector-to-recognizer evaluation", "invalid", str(exc),
            source_files=[_relative(root, path)],
        )


def _markdown(payload: dict[str, Any]) -> str:
    def cell(value: Any) -> str:
        return str(value).replace("|", "\\|").replace("\n", " ")

    lines = [
        "# Experiment evidence matrix",
        "",
        f"Generated at (UTC): `{payload['generated_at_utc']}`",
        "",
        "`missing` 表示没有读取到承诺产物；`partial` 表示只具备部分证据；"
        "`invalid` 表示文件存在但结构或数值无法验证。",
        "",
        "| ID | Status | Summary | Source evidence | Missing evidence |",
        "|---|---|---|---|---|",
    ]
    for entry in payload["experiments"]:
        sources = "<br>".join(f"`{cell(item)}`" for item in entry["source_files"]) or "—"
        missing = "<br>".join(f"`{cell(item)}`" for item in entry["missing_artifacts"]) or "—"
        lines.append(
            f"| {cell(entry['experiment_id'])} | **{cell(entry['status'])}** | "
            f"{cell(entry['summary'])} | {sources} | {missing} |"
        )
    lines.extend(
        [
            "",
            "## Derived tables",
            "",
            "- `outputs/report_inputs/e3_results.csv`",
            "- `outputs/report_inputs/e5_results.csv`",
            "- `outputs/report_inputs/e6_results.csv`",
            "- `outputs/report_inputs/seed_summary.csv`",
            "",
            "## Statistical convention",
            "",
            "多随机种子 95% 置信区间采用样本标准差，且仅在种子 "
            "17、42、2026 全部存在时按 `mean ± 4.303 × s / sqrt(3)` 计算。",
            "",
        ]
    )
    return "\n".join(lines)


def build_experiment_matrix(root: Path) -> dict[str, Any]:
    root = root.resolve()
    _e3_rows, e3 = summarize_e3(root)
    _e5_rows, e5 = summarize_e5(root)
    _e6_rows, e6 = summarize_e6(root)
    _seed_rows, seeds = summarize_seeds(root)
    experiments = [
        _matrix_e1(root),
        _matrix_e2(root),
        e3,
        _matrix_e4(root),
        e5,
        e6,
        seeds,
        _matrix_challenge(root),
        _matrix_end2end(root),
    ]
    payload: dict[str, Any] = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "status_definitions": {
            "complete": "required evidence is present and parseable",
            "partial": "some, but not all, required evidence is present",
            "missing": "no usable evidence was found",
            "invalid": "an artifact exists but failed structural validation",
        },
        "experiments": experiments,
    }
    json_path = root / "outputs/experiment_matrix.json"
    md_path = root / "outputs/experiment_matrix.md"
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    md_path.write_text(_markdown(payload), encoding="utf-8")
    return payload


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT, help="项目根目录")
    args = parser.parse_args()
    payload = build_experiment_matrix(args.root)
    for entry in payload["experiments"]:
        print(f"{entry['experiment_id']:<10} {entry['status']:<8} {entry['summary']}")
    print(f"\n已写出：{args.root / 'outputs/experiment_matrix.json'}")
    print(f"        {args.root / 'outputs/experiment_matrix.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
