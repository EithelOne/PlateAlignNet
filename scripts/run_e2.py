# E2 消融：定位网络深度/宽度 → e2_results.csv
"""对定位网络做单变量对照：卷积层数 2/3/4（宽度固定 64），宽度 64/128（深度固定 3）。
每个配置从 off 权重 warm-start LPRNet，STN 恒等初始化，联合训练相同轮数后评估测试集。
输出 outputs/report_inputs/e2_results.csv（name, conv_depth, hidden_dim, parameters, accuracy）。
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
from src.data.plate_dataset import PlateDataset  # noqa: E402
from src.eval.evaluate import evaluate_dataset, load_checkpoint  # noqa: E402
from src.models.stn import STN_INPUT_SIZE  # noqa: E402

CONFIGS = [
    ("d2_w64", 2, 64),
    ("d3_w64", 3, 64),
    ("d4_w64", 4, 64),
    ("d3_w128", 3, 128),
]


def main() -> int:
    parser = argparse.ArgumentParser(description="E2 定位网络深度/宽度消融")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/ccpd_manifest_base/samples.jsonl")
    parser.add_argument("--init", type=Path, default=ROOT / "outputs/end2end_off.pt")
    args = parser.parse_args()

    device = get_device()
    test_set = PlateDataset.from_manifest(
        args.manifest,
        image_root=ROOT,
        split="test",
        size=STN_INPUT_SIZE,
        augment=False,
        seed=args.seed + 2,
    )
    rows = []
    for name, depth, hidden in CONFIGS:
        ns = SimpleNamespace(
            manifest=args.manifest,
            image_root=ROOT,
            mode="affine",
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            grad_clip=5.0,
            print_every=args.epochs,
            limit=0,
            overfit=0,
            no_augment=False,
            init=args.init,
            seed=args.seed,
            output=ROOT / "outputs" / f"e2_{name}.pt",
            stn_hidden_dim=hidden,
            stn_depth=depth,
            freeze_stn=False,
        )
        result = run_training(ns, device)
        trained_model, _payload = load_checkpoint(ns.output, device)
        measured = evaluate_dataset(
            trained_model, test_set, device, batch_size=args.batch_size
        )
        rows.append({
            "name": name,
            "conv_depth": depth,
            "hidden_dim": hidden,
            "parameters": int(result["parameters"]["total_parameters"]),
            "accuracy": float(result["test_accuracy"]),
            "seed": args.seed,
            "epochs": args.epochs,
            "best_epoch": int(result["best_epoch"]),
            "best_val_accuracy": float(result["best_val_accuracy"]),
            "test_cer": float(result["test_cer"]),
            "latency_ms": float(measured["latency_ms"]),
            "elapsed_seconds": float(result["elapsed_seconds"]),
        })
        print(f"[E2] {name:<10} depth={depth} hidden={hidden:>3} "
              f"params={rows[-1]['parameters']:>7,} test_acc={rows[-1]['accuracy']:.2%}")

    out = ROOT / "outputs" / "report_inputs" / "e2_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "name", "conv_depth", "hidden_dim", "parameters", "accuracy",
                "seed", "epochs", "best_epoch", "best_val_accuracy", "test_cer",
                "latency_ms", "elapsed_seconds",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)
    print(f"\n已写出：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
