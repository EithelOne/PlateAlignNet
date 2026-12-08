# 多种子重复 → seed_results.csv
"""对 off（从头训练）与 affine（warm from off）各跑多个种子，记录测试集整牌准确率。
输出 outputs/report_inputs/seed_results.csv（seed, method, accuracy）。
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

SEEDS = (17, 42, 2026)


def main() -> int:
    parser = argparse.ArgumentParser(description="多种子重复实验")
    parser.add_argument("--epochs", type=int, default=25, help="affine 的轮数（warm from off）")
    parser.add_argument("--off-epochs", type=int, default=100, help="off 的轮数（从头训练，与正式基线一致）")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/ccpd_manifest_base/samples.jsonl")
    parser.add_argument(
        "--init",
        type=Path,
        default=None,
        help="可选：所有 affine 组共用的 off 权重。默认使用同 seed 的本次 off 权重。",
    )
    args = parser.parse_args()

    device = get_device()
    rows: list[tuple[int, str, float]] = []
    # off：从头训练（与正式 end2end_off.pt 同配置：100 轮、lr 5e-4）
    off_checkpoints: dict[int, Path] = {}
    for seed in SEEDS:
        checkpoint = ROOT / "outputs" / f"seed_off_{seed}.pt"
        ns = SimpleNamespace(
            manifest=args.manifest, image_root=ROOT, mode="off", epochs=args.off_epochs,
            batch_size=32, lr=5e-4, grad_clip=5.0, print_every=args.off_epochs, limit=0,
            overfit=0, no_augment=False, init=None, seed=seed,
            output=checkpoint,
            stn_hidden_dim=64, stn_depth=3, freeze_stn=False,
        )
        result = run_training(ns, device)
        off_checkpoints[seed] = checkpoint
        rows.append((seed, "off", round(float(result["test_accuracy"]), 4)))
        print(f"[seeds] off   seed={seed:<4} test_acc={result['test_accuracy']:.2%}")

    # affine：默认从同一个随机种子对应的 off 权重继续训练，形成配对比较。
    for seed in SEEDS:
        init_checkpoint = args.init if args.init is not None else off_checkpoints[seed]
        ns = SimpleNamespace(
            manifest=args.manifest, image_root=ROOT, mode="affine", epochs=args.epochs,
            batch_size=32, lr=3e-4, grad_clip=5.0, print_every=args.epochs, limit=0,
            overfit=0, no_augment=False, init=init_checkpoint, seed=seed,
            output=ROOT / "outputs" / f"seed_affine_{seed}.pt",
            stn_hidden_dim=64, stn_depth=3, freeze_stn=False,
        )
        result = run_training(ns, device)
        rows.append((seed, "affine", round(float(result["test_accuracy"]), 4)))
        print(f"[seeds] affine seed={seed:<4} test_acc={result['test_accuracy']:.2%}")

    out = ROOT / "outputs" / "report_inputs" / "seed_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["seed", "method", "accuracy"])
        writer.writerows(rows)
    print(f"\n已写出：{out}（{len(rows)} 行）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
