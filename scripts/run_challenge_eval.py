# 挑战子集评估：在 rotate/tilt 上对比 off / affine / perspective 的整牌准确率
"""用训练好的三种权重在挑战子集上评估，并做 McNemar 配对检验，
回答核心研究问题：STN 在倾斜/旋转场景是否有显著收益。
输出 outputs/challenge_eval.json / .md
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.plate_dataset import PlateDataset  # noqa: E402
from src.eval.evaluate import evaluate_dataset, format_table, load_checkpoint  # noqa: E402
from src.models.stn import STN_INPUT_SIZE  # noqa: E402
from src.train.train_recognizer import get_device  # noqa: E402
from scripts.run_ablation import MODES, mcnemar_exact  # noqa: E402

SUBSETS = ("rotate", "tilt")


def find_checkpoint(directory: Path, mode: str, suffix: str = "") -> Path | None:
    """找一个模式的权重，支持后缀（如 '_rot'）。"""
    full = directory / f"end2end_{mode}{suffix}.pt"
    if full.exists():
        return full
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="挑战子集评估（rotate/tilt）")
    parser.add_argument("--checkpoint-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--suffix", type=str, default="", help="权重文件名后缀，如 '_rot'")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--subsets", type=str, default="rotate,tilt", help="逗号分隔")
    args = parser.parse_args()

    subsets = [s.strip() for s in args.subsets.split(",") if s.strip()]
    device = get_device()

    all_results: dict[str, object] = {}
    for subset in subsets:
        manifest = ROOT / f"data/ccpd_manifest_{subset}/samples.jsonl"
        if not manifest.exists():
            print(f"[跳过] {subset}：找不到 {manifest}")
            continue
        # 挑战子集对训练模型而言都是"未见过的测试数据"，全部用于评估
        dataset = PlateDataset.from_manifest(manifest, split=None, size=STN_INPUT_SIZE)
        print(f"\n=== {subset}：{len(dataset)} 样本，设备={device} ===")

        rows: list[dict[str, object]] = []
        predictions: dict[str, list[str]] = {}
        truths: list[str] = []
        for mode in MODES:
            checkpoint = find_checkpoint(args.checkpoint_dir, mode, args.suffix)
            if checkpoint is None:
                print(f"[跳过] {mode:<12} 找不到权重")
                continue
            model, _ = load_checkpoint(checkpoint, device)
            metrics = evaluate_dataset(model, dataset, device, batch_size=args.batch_size)
            predictions[mode] = list(metrics["predictions"])  # type: ignore[arg-type]
            truths = list(metrics["texts"])  # type: ignore[arg-type]
            rows.append({
                "mode": mode,
                "parameters": model.describe()["total_parameters"],
                "samples": metrics["samples"],
                "accuracy": metrics["accuracy"],
                "cer": metrics["cer"],
                "latency_ms": metrics["latency_ms"],
                "fallback": metrics["fallback"],
                "num_failures": metrics["num_failures"],
            })
            print(f"[完成] {mode:<12} 准确率={float(metrics['accuracy']):6.2%}  "
                  f"CER={float(metrics['cer']):.4f}  失败={metrics['num_failures']}")

        # McNemar 配对（基线 off）
        paired: list[dict[str, object]] = []
        if "off" in predictions and truths:
            base = predictions["off"]
            for mode, preds in predictions.items():
                if mode == "off":
                    continue
                base_only = sum(1 for p, m, t in zip(base, preds, truths) if p == t and m != t)
                mode_only = sum(1 for p, m, t in zip(base, preds, truths) if p != t and m == t)
                p_value = mcnemar_exact(base_only, mode_only)
                paired.append({
                    "baseline": "off", "mode": mode,
                    "baseline_only_correct": base_only, "mode_only_correct": mode_only,
                    "p_value": round(p_value, 4),
                    "significant_at_0.05": p_value < 0.05,
                })
                print(f"[配对] off vs {mode:<12} 只有off对={base_only}  只有{mode}对={mode_only}  "
                      f"p={p_value:.4f}  " + ("显著 ✅" if p_value < 0.05 else "不显著"))

        all_results[subset] = {"rows": rows, "paired_comparisons": paired}

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "challenge_eval.json").write_text(
        json.dumps(all_results, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Markdown 汇总
    md_lines = ["# 挑战子集 STN 消融（off / affine / perspective）\n"]
    for subset, payload in all_results.items():
        md_lines.append(f"\n## {subset}（{payload['rows'][0]['samples'] if payload['rows'] else '-'} 样本）\n")
        md_lines.append(format_table(payload["rows"]))
        if payload["paired_comparisons"]:
            md_lines.append("\n配对比较（McNemar 精确检验，基线=off）：\n")
            md_lines.append("| 对比 | 只有基线对 | 只有该模式对 | p 值 | 结论 |")
            md_lines.append("| --- | ---: | ---: | ---: | --- |")
            for item in payload["paired_comparisons"]:
                verdict = "显著" if item["significant_at_0.05"] else "不显著"
                md_lines.append(
                    f"| {item['baseline']} vs {item['mode']} | {item['baseline_only_correct']} "
                    f"| {item['mode_only_correct']} | {item['p_value']} | {verdict} |"
                )
    (out_dir / "challenge_eval.md").write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    print(f"\n已写出：{out_dir / 'challenge_eval.json'}")
    print(f"        {out_dir / 'challenge_eval.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
