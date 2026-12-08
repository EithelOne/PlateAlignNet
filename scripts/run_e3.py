#!/usr/bin/env python
"""E3 插入位置实验：图像域 affine STN 与浅层特征域 STN。"""

from __future__ import annotations

import argparse
import json
import sys
import time
from copy import deepcopy
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data.plate_dataset import PlateDataset  # noqa: E402
from src.eval.evaluate import evaluate_dataset as evaluate_report_dataset  # noqa: E402
from src.models.feature_stn_recognizer import build_feature_stn_recognizer  # noqa: E402
from src.train.train_end2end import (  # noqa: E402
    evaluate_dataset,
    namespace_config,
    save_checkpoint,
    seed_everything,
    train_one_epoch,
)
from src.train.train_recognizer import get_device  # noqa: E402
from src.models.stn import STN_INPUT_SIZE  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description="E3 浅层特征域 STN 正式实验")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/ccpd_manifest_base/samples.jsonl")
    parser.add_argument("--image-root", type=Path, default=ROOT)
    parser.add_argument("--init", type=Path, default=ROOT / "outputs/end2end_off.pt")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--stn-hidden-dim", type=int, default=192,
        help="192 使特征域 STN 参数量与图像域 STN 接近",
    )
    parser.add_argument("--stn-depth", type=int, default=2)
    parser.add_argument("--limit", type=int, default=0, help="仅限训练集，用于快速冒烟")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device()
    train = PlateDataset.from_manifest(
        args.manifest, image_root=args.image_root, split="train", size=STN_INPUT_SIZE,
        augment=True, seed=args.seed,
    )
    if 0 < args.limit < len(train):
        train = PlateDataset(
            train.samples[: args.limit], image_root=train.image_root, size=STN_INPUT_SIZE,
            augment=True, seed=args.seed,
        )
    val = PlateDataset.from_manifest(
        args.manifest, image_root=args.image_root, split="val", size=STN_INPUT_SIZE,
        augment=False, seed=args.seed + 1,
    )
    test = PlateDataset.from_manifest(
        args.manifest, image_root=args.image_root, split="test", size=STN_INPUT_SIZE,
        augment=False, seed=args.seed + 2,
    )

    model = build_feature_stn_recognizer(
        device, stn_hidden_dim=args.stn_hidden_dim, stn_depth=args.stn_depth
    )
    if args.init:
        payload = torch.load(args.init, map_location=device, weights_only=False)
        model.initialize_lprnet(payload["state_dict"])

    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    best_accuracy = -1.0
    best_epoch = 0
    best_state = None
    history: list[dict[str, object]] = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        train_info = train_one_epoch(model, train, device, args.batch_size, optimizer)
        val_info = evaluate_dataset(model, val, device, args.batch_size)
        scheduler.step()
        row = {
            "epoch": epoch,
            "loss": round(train_info["loss"], 4),
            "val_accuracy": round(float(val_info["accuracy"]), 4),
            "val_cer": round(float(val_info["cer"]), 4),
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if float(val_info["accuracy"]) > best_accuracy:
            best_accuracy = float(val_info["accuracy"])
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    test_info = evaluate_report_dataset(model, test, device, args.batch_size)
    elapsed = time.perf_counter() - started
    output = args.output or ROOT / "outputs" / f"e3_feature_stn_seed{args.seed}.pt"
    metrics = {
        "best_val_accuracy": round(best_accuracy, 4),
        "best_epoch": best_epoch,
        "test_accuracy": round(float(test_info["accuracy"]), 4),
        "test_cer": round(float(test_info["cer"]), 4),
        "test_fallback": round(float(test_info["fallback"]), 4),
        "test_latency_ms": round(float(test_info["latency_ms"]), 3),
        "test_num_failures": int(test_info["num_failures"]),
        "seed": args.seed,
        "elapsed_seconds": round(elapsed, 2),
        "train_samples": len(train),
        "parameters": model.describe(),
    }
    save_checkpoint(
        model, output, "feature_affine", metrics,
        model_config=model.model_config(), run_config=namespace_config(args),
        history=history, best_epoch=best_epoch,
    )
    print(json.dumps({**metrics, "checkpoint": str(output), "parameters": model.describe()}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

