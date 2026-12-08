# 端到端评估：YOLOv8 检测 → 裁剪 → STN → LPRNet → 文本
"""用真值框作为匹配基准，统计检测成功率、检测成功条件下的识别准确率、以及端到端整牌准确率。
输出 outputs/end2end_eval.json / .md
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.inference.schemas import BoundingBox  # noqa: E402
from src.inference.yolo_detector import YoloDetector  # noqa: E402
from src.models.lprnet import decode_batch  # noqa: E402
from src.models.plate_recognizer import build_recognizer  # noqa: E402
from src.models.stn import STN_INPUT_SIZE, pil_to_tensor  # noqa: E402


def sha256_file(path: Path) -> str:
    """Return the byte-level identity used by the acceptance archive."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def iou(a: BoundingBox, b: BoundingBox) -> float:
    x1 = max(a.x1, b.x1)
    y1 = max(a.y1, b.y1)
    x2 = min(a.x2, b.x2)
    y2 = min(a.y2, b.y2)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = a.width * a.height + b.width * b.height - inter
    return inter / union if union > 0 else 0.0


def main() -> int:
    parser = argparse.ArgumentParser(description="端到端检测→识别评估")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/ccpd_manifest_base/samples.jsonl")
    parser.add_argument("--detector", type=Path, default=ROOT / "outputs/detect/yolo_plate/weights/best.pt")
    parser.add_argument("--recognizer", type=Path, default=ROOT / "outputs/end2end_affine.pt")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou-thresh", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--limit", type=int, default=0, help="0 表示评估清单中的全部样本")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/end2end_eval.json",
        help="JSON 输出路径；Markdown 摘要写到同名 .md",
    )
    args = parser.parse_args()

    detector = YoloDetector(args.detector, device=args.device, conf=args.conf)
    payload = torch.load(args.recognizer, map_location="cpu", weights_only=False)
    model = build_recognizer(str(payload.get("mode", "affine")))
    model.load_state_dict(payload["state_dict"], strict=False)
    model.eval()

    rows = []
    with args.manifest.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    if args.limit > 0:
        rows = rows[: args.limit]

    total = detected = correct = 0
    failures: list[dict[str, object]] = []
    for row in rows:
        img = Image.open(ROOT / row["image_path"]).convert("RGB")
        truth_box = BoundingBox(*row["bbox"])
        truth_text = str(row["plate_text"])
        dets = detector.detect(img, args.conf)
        total += 1
        if not dets:
            continue
        best = dets[0]
        if iou(best.bbox, truth_box) < args.iou_thresh:
            continue
        detected += 1
        crop = img.crop((best.bbox.x1, best.bbox.y1, best.bbox.x2, best.bbox.y2))
        tensor = pil_to_tensor(crop, size=STN_INPUT_SIZE)
        with torch.no_grad():
            logits = model(tensor)
        pred = decode_batch(logits)[0]
        if pred == truth_text:
            correct += 1
        else:
            failures.append({"truth": truth_text, "pred": pred, "iou": round(iou(best.bbox, truth_box), 3)})

    n = max(total, 1)
    result = {
        "manifest": str(args.manifest),
        "detector": str(args.detector),
        "detector_sha256": sha256_file(args.detector),
        "recognizer": str(args.recognizer),
        "recognizer_sha256": sha256_file(args.recognizer),
        "device": args.device,
        "confidence_threshold": args.conf,
        "iou_threshold": args.iou_thresh,
        "samples": total,
        "detected": detected,
        "detection_recall": round(detected / n, 4),
        "correct": correct,
        "recognition_acc_given_detected": round(correct / max(detected, 1), 4),
        "end2end_accuracy": round(correct / n, 4),
        "failures": failures[:20],
    }
    out = args.output
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    out.with_suffix(".md").write_text(
        "# 端到端检测→识别评估\n\n"
        f"- 样本数：{total}\n"
        f"- 检测成功率（IoU≥{args.iou_thresh}）：{detected} ({result['detection_recall']:.2%})\n"
        f"- 检测成功条件下的整牌识别准确率：{result['recognition_acc_given_detected']:.2%}\n"
        f"- **端到端整牌准确率：{result['end2end_accuracy']:.2%}**\n",
        encoding="utf-8",
    )
    print(json.dumps({k: v for k, v in result.items() if k != "failures"}, ensure_ascii=False, indent=2))
    print(f"\n已写出：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
