#!/usr/bin/env python
"""E6：在 YOLOv8n SPPF 后插入单个 CBAM 并以与基线相同配置训练。"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models.yolo_cbam import make_cbam_trainer  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLOv8n + CBAM 车牌检测实验")
    parser.add_argument("--weights", type=Path, default=ROOT / "yolov8n.pt")
    parser.add_argument("--data", type=Path, default=ROOT / "data/yolo_detect/data.yaml")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--layer", type=int, default=9, help="默认为 backbone SPPF 层")
    parser.add_argument("--kernel-size", type=int, choices=(3, 7), default=7)
    parser.add_argument("--name", type=str, default="yolo_plate_cbam")
    parser.add_argument("--cache", action="store_true")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO(str(args.weights))
    trainer = make_cbam_trainer(args.layer, args.kernel_size)
    results = model.train(
        trainer=trainer,
        data=str(args.data),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        cache=args.cache,
        device=args.device,
        seed=args.seed,
        project=str(ROOT / "outputs/detect"),
        name=args.name,
        exist_ok=True,
        verbose=True,
    )
    save_dir = Path(results.save_dir)
    metrics = getattr(results, "results_dict", {})
    metadata = {
        "variant": "yolov8n_cbam",
        "source_weights": str(args.weights),
        "data": str(args.data),
        "cbam_layer": args.layer,
        "cbam_kernel_size": args.kernel_size,
        "seed": args.seed,
        "epochs": args.epochs,
        "imgsz": args.imgsz,
        "batch": args.batch,
        "metrics": {str(key): float(value) for key, value in metrics.items()},
        "best": str(save_dir / "weights/best.pt"),
        "last": str(save_dir / "weights/last.pt"),
    }
    (save_dir / "cbam_experiment.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

