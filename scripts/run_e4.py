# E4 训练策略对比 → e4_history.csv
"""比较三种训练策略的验证准确率曲线：
  scratch_joint：从头联合训练 STN+LPRNet
  warm_joint   ：LPRNet 从 off warm-start，STN 恒等，联合微调
  freeze_stn   ：LPRNet 从 off warm-start，冻结 STN（恒等），只训 LPRNet
输出 outputs/report_inputs/e4_history.csv（step, strategy, val_accuracy）。
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.train.train_end2end import run_training  # noqa: E402
from src.train.train_recognizer import get_device  # noqa: E402

STRATEGIES = [
    ("scratch_joint", None, False),
    ("warm_joint", "outputs/end2end_off.pt", False),
    ("freeze_stn", "outputs/end2end_off.pt", True),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="E4 训练策略对比")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/ccpd_manifest_base/samples.jsonl")
    args = parser.parse_args()

    device = get_device()
    rows: list[tuple[int, str, float]] = []
    for strategy, init, freeze in STRATEGIES:
        ns = SimpleNamespace(
            manifest=args.manifest,
            image_root=ROOT,
            mode="affine",
            epochs=args.epochs,
            batch_size=32,
            lr=args.lr,
            grad_clip=5.0,
            print_every=args.epochs,
            limit=0,
            overfit=0,
            no_augment=False,
            init=Path(init) if init else None,
            seed=17,
            output=ROOT / "outputs" / f"e4_{strategy}.pt",
            stn_hidden_dim=64,
            stn_depth=3,
            freeze_stn=freeze,
        )
        result = run_training(ns, device)
        for item in result["history"]:
            rows.append((int(item["epoch"]), strategy, round(float(item["val_accuracy"]), 4)))
        final = result["history"][-1]["val_accuracy"] if result["history"] else 0.0
        print(f"[E4] {strategy:<14} test_acc={result['test_accuracy']:.2%} "
              f"final_val={final:.2%}")

    out = ROOT / "outputs" / "report_inputs" / "e4_history.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "strategy", "val_accuracy"])
        writer.writerows(rows)
    print(f"\n已写出：{out}（{len(rows)} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
