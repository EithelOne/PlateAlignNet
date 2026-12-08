# 生成"不需要重新训练"的报告配图输入文件：
#   milestones.csv / problem_priorities.csv / error_categories.csv /
#   case_quads.json + 案例图 / outputs/experiments/ 归档结构
"""运行后即可解锁图 4.1 / 5.2 / 3.7 / 3.8 / 3.9 与归档目录树。"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path

import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
RI = ROOT / "outputs" / "report_inputs"
CASES = ROOT / "outputs" / "cases"
EXPERIMENTS = ROOT / "outputs" / "experiments"


# --------------------------------------------------------------------------- #
# 里程碑 / 优先级（手填数据，这里固化为真实进度）
# --------------------------------------------------------------------------- #
MILESTONES = [
    ("界面设计与功能入口预留", "2026-11-08", "2026-11-08", 1.0),
    ("数据解析与数据清单", "2026-11-13", "2026-11-13", 1.0),
    ("YOLOv8 车牌检测基线", "2026-11-13", "2026-11-25", 1.0),
    ("LPRNet 识别基线", "2026-11-13", "2026-11-14", 1.0),
    ("仿射 STN 矫正模块", "2026-11-14", "2026-11-16", 1.0),
    ("透视 STN 与稳定性保护", "2026-11-16", "2026-11-16", 1.0),
    ("检测-矫正-识别系统集成", "2026-11-16", "2026-11-16", 1.0),
    ("核心消融实验与统一评估", "2026-11-16", "2026-11-19", 1.0),
    ("演示增强功能", "2026-11-19", "2026-11-25", 0.3),
    # 复现归档基础设施已建立；报告同步和答辩电脑复验仍待完成。
    ("最终验收与材料归档", "2026-11-25", "2026-12-02", 0.5),
]

PRIORITIES = [
    ("最终报告与进展材料尚未同步最新实验状态", 5, 5, "P0"),
    ("最终验收归档与答辩电脑复验尚未完成", 5, 4, "P0"),
    ("端到端准确率93.51%未达到97%预期目标", 4, 2, "P1"),
    ("Rotate/Tilt挑战子集绝对准确率仍偏低", 4, 2, "P1"),
    ("E3插入位置、E5辅助损失、E6检测改进未开展", 2, 1, "P2"),
    ("多种子off基线波动较大，需明确独立实验口径", 3, 3, "P1"),
    ("E1 三种模式差异未达统计显著(仅246样本)", 3, 2, "P2"),
]


def make_milestones() -> None:
    RI.mkdir(parents=True, exist_ok=True)
    with (RI / "milestones.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["task", "start", "end", "completion"])
        for task, start, end, comp in MILESTONES:
            writer.writerow([task, start, end, comp])
    print(f"[生成] {RI / 'milestones.csv'}（{len(MILESTONES)} 条）")


def make_priorities() -> None:
    RI.mkdir(parents=True, exist_ok=True)
    with (RI / "problem_priorities.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["issue", "impact", "urgency", "priority"])
        for row in PRIORITIES:
            writer.writerow(row)
    print(f"[生成] {RI / 'problem_priorities.csv'}（{len(PRIORITIES)} 条）")


# --------------------------------------------------------------------------- #
# 错误分类（基于 off 模型在 test 划分上的失败样本）
# --------------------------------------------------------------------------- #
def categorize_failure(truth: str, pred: str) -> str:
    if pred == "":
        return "空输出"
    if len(pred) == len(truth):
        return "字符替换"
    if len(pred) < len(truth):
        return "字符删除"
    return "字符插入"


def make_error_categories() -> None:
    from src.data.plate_dataset import PlateDataset
    from src.eval.evaluate import evaluate_dataset, load_checkpoint
    from src.models.stn import STN_INPUT_SIZE
    from src.train.train_recognizer import get_device

    dev = get_device()
    model, _ = load_checkpoint(ROOT / "outputs" / "end2end_off.pt", dev)
    ds = PlateDataset.from_manifest(
        ROOT / "data" / "ccpd_manifest_base" / "samples.jsonl", split="test", size=STN_INPUT_SIZE
    )
    metrics = evaluate_dataset(model, ds, dev, batch_size=32)
    counts: Counter[str] = Counter()
    for truth, pred in zip(metrics["texts"], metrics["predictions"]):
        if truth != pred:
            counts[categorize_failure(str(truth), str(pred))] += 1

    RI.mkdir(parents=True, exist_ok=True)
    with (RI / "error_categories.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["category", "count"])
        for category, count in counts.most_common():
            writer.writerow([category, count])
    print(f"[生成] {RI / 'error_categories.csv'}（{dict(counts)}）")


# --------------------------------------------------------------------------- #
# 典型案例四连图（原图 / 裁剪 / 矫正 / 结果）
# --------------------------------------------------------------------------- #
def _load_font(size: int) -> ImageFont.ImageFont:
    for candidate in (
        "/System/Library/Fonts/PingFang.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
    ):
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def render_result(rectified: Image.Image, pred: str, truth: str) -> Image.Image:
    """把矫正图放大并在底部加上预测/真值文字，作为"识别结果"图。"""
    big = rectified.resize((rectified.width * 4, rectified.height * 4), Image.Resampling.NEAREST)
    canvas = Image.new("RGB", (big.width, big.height + 36), "#17212B")
    canvas.paste(big, (0, 0))
    draw = ImageDraw.Draw(canvas)
    font = _load_font(15)
    draw.text((6, big.height + 4), f"预测 {pred}   真值 {truth}", fill="#6ff0a8", font=font)
    return canvas


def make_case_quads() -> None:
    import json as _json

    from src.data.ccpd_parser import parse_sample, PlateSample
    from src.data.plate_dataset import crop_with_margin
    from src.inference.schemas import BoundingBox
    from src.models.lprnet import decode_batch
    from src.models.stn import STN_INPUT_SIZE, pil_to_tensor, tensor_to_pil
    from src.models.plate_recognizer import build_recognizer
    from src.train.train_recognizer import get_device

    dev = get_device()
    model = build_recognizer("affine", dev)
    loaded = torch.load(ROOT / "outputs" / "end2end_affine.pt", map_location=dev, weights_only=False)
    model.load_state_dict(loaded["state_dict"], strict=False)
    model.eval()

    # 读取 test 划分的样本（含 bbox / 图片路径 / 文本）
    samples = []
    with (ROOT / "data" / "ccpd_manifest_base" / "samples.jsonl").open(encoding="utf-8") as f:
        for line in f:
            row = _json.loads(line)
            if row.get("split") == "test":
                samples.append(row)

    CASES.mkdir(parents=True, exist_ok=True)
    RI.mkdir(parents=True, exist_ok=True)
    cases_out = []
    picked_success = picked_fail = 0
    for index, row in enumerate(samples):
        image_path = ROOT / row["image_path"]
        if not image_path.exists():
            continue
        with Image.open(image_path) as handle:
            full = handle.convert("RGB")
        bbox = BoundingBox(*row["bbox"])
        detected = crop_with_margin(full, bbox)
        tensor = pil_to_tensor(detected, size=STN_INPUT_SIZE).to(dev)
        with torch.no_grad():
            out = model(tensor, return_details=True)
        pred = decode_batch(out.logits)[0]
        truth = str(row["plate_text"])
        is_success = pred == truth
        if is_success and picked_success >= 2:
            continue
        if not is_success and picked_fail >= 2:
            continue
        if is_success:
            picked_success += 1
            tag = f"success_{picked_success}"
        else:
            picked_fail += 1
            tag = f"failure_{picked_fail}"

        rectified = tensor_to_pil(out.rectified)
        original = CASES / f"{tag}_original.png"
        detected_png = CASES / f"{tag}_detected.png"
        rectified_png = CASES / f"{tag}_rectified.png"
        result_png = CASES / f"{tag}_result.png"
        full.save(original)
        detected.save(detected_png)
        rectified.save(rectified_png)
        render_result(rectified, pred, truth).save(result_png)

        cases_out.append({
            "title": ("成功案例" if is_success else "失败案例") + f" {pred}",
            # 相对 case_quads.json（位于 outputs/report_inputs/）的路径
            "original": f"../cases/{tag}_original.png",
            "detected": f"../cases/{tag}_detected.png",
            "rectified": f"../cases/{tag}_rectified.png",
            "result": f"../cases/{tag}_result.png",
        })
        if picked_success >= 2 and picked_fail >= 2:
            break

    RI.mkdir(parents=True, exist_ok=True)
    (RI / "case_quads.json").write_text(
        _json.dumps({"cases": cases_out}, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[生成] {RI / 'case_quads.json'}（{len(cases_out)} 案例）")


# --------------------------------------------------------------------------- #
# 实验归档目录树（图 3.9）
# --------------------------------------------------------------------------- #
def make_archive() -> None:
    configs = {
        "off": dict(mode="off", epochs=100, lr=5e-4, batch_size=32, seed=17, init=None),
        "affine": dict(mode="affine", epochs=60, lr=3e-4, batch_size=32, seed=17,
                       init="outputs/end2end_off.pt"),
        "perspective": dict(mode="perspective", epochs=60, lr=3e-4, batch_size=32, seed=17,
                            init="outputs/end2end_off.pt"),
    }
    ablation = json.loads((ROOT / "outputs" / "ablation_e1.json").read_text(encoding="utf-8"))
    by_mode = {row["mode"]: row for row in ablation["rows"]}

    for mode, cfg in configs.items():
        d = EXPERIMENTS / f"E1_{mode}"
        d.mkdir(parents=True, exist_ok=True)
        (d / "config.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        row = by_mode.get(mode, {})
        (d / "metrics.json").write_text(json.dumps({
            "accuracy": row.get("accuracy"),
            "cer": row.get("cer"),
            "latency_ms": row.get("latency_ms"),
            "fallback": row.get("fallback"),
            "num_failures": row.get("num_failures"),
        }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[生成] {EXPERIMENTS}（3 个实验目录）")


def main() -> int:
    parser = argparse.ArgumentParser(description="生成无需训练的 report_inputs 文件")
    parser.add_argument("--skip-cases", action="store_true", help="跳过案例四连图（需要加载模型，较慢）")
    args = parser.parse_args()

    make_milestones()
    make_priorities()
    make_error_categories()
    if not args.skip_cases:
        make_case_quads()
    make_archive()
    print("\n完成。可运行：python scripts/make_chapter3_figures.py")
    print("           python scripts/make_chapter4_figures.py")
    print("           python scripts/make_chapter5_figures.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
