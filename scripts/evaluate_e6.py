#!/usr/bin/env python
"""E6 同条件检测复评：YOLOv8n 基线与固定位置 CBAM。"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# 反序列化 CBAM 权重时需要此类可导入。
from src.models.yolo_cbam import CBAMAfter  # noqa: E402,F401


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def as_number(value: object) -> object:
    if hasattr(value, "item"):
        return float(value.item())  # type: ignore[union-attr]
    if isinstance(value, (int, float, str, bool)) or value is None:
        return value
    return str(value)


def evaluate_variant(
    name: str,
    weights: Path,
    data: Path,
    device: str,
    imgsz: int,
    batch: int,
) -> dict[str, object]:
    from ultralytics import YOLO
    from ultralytics.utils.torch_utils import get_flops

    yolo = YOLO(str(weights))
    metrics = yolo.val(
        data=str(data),
        imgsz=imgsz,
        batch=batch,
        device=device,
        split="val",
        plots=False,
        verbose=False,
    )
    model = yolo.model
    return {
        "variant": name,
        "weights": str(weights),
        "weights_sha256": sha256_file(weights),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "trainable_parameters": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "gflops": round(float(get_flops(model, imgsz=imgsz)), 4),
        "layer9_type": type(model.model[9]).__name__,  # type: ignore[attr-defined]
        "metrics": {
            str(key): as_number(value)
            for key, value in getattr(metrics, "results_dict", {}).items()
        },
        "speed_ms_per_image": {
            str(key): as_number(value)
            for key, value in getattr(metrics, "speed", {}).items()
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="E6 检测器同条件复评")
    parser.add_argument(
        "--baseline",
        type=Path,
        default=ROOT / "outputs/detect/yolo_plate/weights/best.pt",
    )
    parser.add_argument(
        "--cbam",
        type=Path,
        default=ROOT / "outputs/detect/yolo_plate_cbam/weights/best.pt",
    )
    parser.add_argument(
        "--data", type=Path, default=ROOT / "data/yolo_detect/data.yaml"
    )
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "outputs/e6_validation.json"
    )
    args = parser.parse_args()

    rows = [
        evaluate_variant(
            "yolov8n", args.baseline, args.data, args.device, args.imgsz, args.batch
        ),
        evaluate_variant(
            "yolov8n_cbam", args.cbam, args.data, args.device, args.imgsz, args.batch
        ),
    ]
    payload = {
        "data": str(args.data),
        "device": args.device,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "variants": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
