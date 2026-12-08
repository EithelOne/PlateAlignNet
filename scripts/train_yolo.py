# YOLOv8n 车牌检测训练
"""用 Ultralytics 在 CCPD base 上训练单类车牌检测器。"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLOv8n 车牌检测训练")
    parser.add_argument("--data", type=str, default=str(ROOT / "data/yolo_detect/data.yaml"))
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cache", action="store_true", help="图片缓存到内存加速数据加载")
    parser.add_argument("--device", type=str, default="mps")
    parser.add_argument("--name", type=str, default="yolo_plate")
    args = parser.parse_args()

    from ultralytics import YOLO

    model = YOLO("yolov8n.pt")
    results = model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        cache=args.cache,
        device=args.device,
        name=args.name,
        project=str(ROOT / "outputs/detect"),
        exist_ok=True,
        verbose=True,
    )
    metrics = getattr(results, "results_dict", {})
    print("\n=== 验证指标 ===")
    print(f"mAP@0.5    : {metrics.get('metrics/mAP50(B)')}")
    print(f"mAP@0.5:0.95: {metrics.get('metrics/mAP50-95(B)')}")
    print(f"best 权重  : {Path(results.save_dir) / 'weights/best.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
