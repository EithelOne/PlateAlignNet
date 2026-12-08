#!/usr/bin/env python
"""E4 补正组：冻结识别器训练 STN，再解冻联合微调。"""

from __future__ import annotations

import argparse
import csv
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
from src.models.lprnet import compute_ctc_loss  # noqa: E402
from src.models.plate_recognizer import build_recognizer  # noqa: E402
from src.models.stn import STN_INPUT_SIZE  # noqa: E402
from src.train.train_end2end import (  # noqa: E402
    batch_to_tensors,
    evaluate_dataset,
    namespace_config,
    save_checkpoint,
    seed_everything,
)
from src.train.train_recognizer import get_device  # noqa: E402


def train_epoch(
    model: torch.nn.Module,
    dataset: PlateDataset,
    device: torch.device,
    batch_size: int,
    optimizer: torch.optim.Optimizer,
    *,
    recognizer_frozen: bool,
) -> float:
    model.train()
    if recognizer_frozen:
        model.lprnet.eval()  # type: ignore[attr-defined]
    total = 0.0
    steps = 0
    for batch in dataset.iter_batches(batch_size=batch_size, shuffle=True):
        images, targets, lengths = batch_to_tensors(batch, device)
        output = model(images, return_details=True)
        loss = compute_ctc_loss(output.logits, targets, lengths)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [p for p in model.parameters() if p.requires_grad], 5.0
        )
        optimizer.step()
        total += float(loss.item())
        steps += 1
    return total / max(steps, 1)


def main() -> int:
    parser = argparse.ArgumentParser(description="E4 冻结识别器再联合微调")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=ROOT / "data/ccpd_manifest_base/samples.jsonl",
    )
    parser.add_argument("--image-root", type=Path, default=ROOT)
    parser.add_argument("--init", type=Path, default=ROOT / "outputs/end2end_off.pt")
    parser.add_argument("--freeze-epochs", type=int, default=5)
    parser.add_argument("--joint-epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "outputs/e4_freeze_lprnet_then_joint.pt",
    )
    parser.add_argument(
        "--history-output",
        type=Path,
        default=ROOT / "outputs/report_inputs/e4_freeze_lprnet_history.csv",
    )
    args = parser.parse_args()

    if args.freeze_epochs < 1 or args.joint_epochs < 1:
        raise SystemExit("两个阶段都至少需要 1 个 epoch")
    seed_everything(args.seed)
    device = get_device()
    common = dict(image_root=args.image_root, size=STN_INPUT_SIZE)
    train = PlateDataset.from_manifest(
        args.manifest,
        split="train",
        augment=True,
        seed=args.seed,
        **common,
    )
    if 0 < args.limit < len(train):
        train = PlateDataset(
            train.samples[: args.limit],
            image_root=train.image_root,
            size=STN_INPUT_SIZE,
            augment=True,
            seed=args.seed,
        )
    val = PlateDataset.from_manifest(
        args.manifest, split="val", augment=False, seed=args.seed + 1, **common
    )
    test = PlateDataset.from_manifest(
        args.manifest, split="test", augment=False, seed=args.seed + 2, **common
    )

    model = build_recognizer("affine", device=device)
    payload = torch.load(args.init, map_location=device, weights_only=False)
    missing, unexpected = model.load_state_dict(payload["state_dict"], strict=False)
    if unexpected:
        raise RuntimeError(f"初始化权重包含无法解释的键：{unexpected}")
    print(f"warm start={args.init}; 未加载的 STN 键={len(missing)}")

    history: list[dict[str, object]] = []
    best_accuracy = -1.0
    best_epoch = 0
    best_state = None
    started = time.perf_counter()
    total_epochs = args.freeze_epochs + args.joint_epochs

    for parameter in model.lprnet.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=args.lr
    )

    for epoch in range(1, total_epochs + 1):
        if epoch == args.freeze_epochs + 1:
            for parameter in model.lprnet.parameters():
                parameter.requires_grad_(True)
            optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
        frozen = epoch <= args.freeze_epochs
        loss = train_epoch(
            model,
            train,
            device,
            args.batch_size,
            optimizer,
            recognizer_frozen=frozen,
        )
        metrics = evaluate_dataset(model, val, device, args.batch_size)
        row = {
            "epoch": epoch,
            "stage": "freeze_lprnet" if frozen else "joint",
            "loss": round(loss, 4),
            "val_accuracy": round(float(metrics["accuracy"]), 4),
            "val_cer": round(float(metrics["cer"]), 4),
        }
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if float(metrics["accuracy"]) > best_accuracy:
            best_accuracy = float(metrics["accuracy"])
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())

    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate_dataset(model, test, device, args.batch_size)
    elapsed = time.perf_counter() - started
    result = {
        "strategy": "freeze_lprnet_then_joint",
        "freeze_epochs": args.freeze_epochs,
        "joint_epochs": args.joint_epochs,
        "best_epoch": best_epoch,
        "best_val_accuracy": round(best_accuracy, 4),
        "test_accuracy": round(float(test_metrics["accuracy"]), 4),
        "test_cer": round(float(test_metrics["cer"]), 4),
        "test_fallback": round(float(test_metrics["fallback"]), 4),
        "elapsed_seconds": round(elapsed, 2),
        "seed": args.seed,
        "train_samples": len(train),
    }
    save_checkpoint(
        model,
        args.output,
        "affine",
        result,
        run_config=namespace_config(args),
        history=history,
        best_epoch=best_epoch,
    )
    args.history_output.parent.mkdir(parents=True, exist_ok=True)
    with args.history_output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["epoch", "stage", "loss", "val_accuracy", "val_cer"],
        )
        writer.writeheader()
        writer.writerows(history)
    print(json.dumps({**result, "checkpoint": str(args.output)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
