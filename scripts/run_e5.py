#!/usr/bin/env python
"""E5 独立位置字符辅助头与损失权重实验。"""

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
from src.models.auxiliary_recognizer import (  # noqa: E402
    build_auxiliary_recognizer,
    masked_position_counts,
    masked_position_cross_entropy,
)
from src.models.lprnet import compute_ctc_loss, decode_batch, to_ctc_targets  # noqa: E402
from src.models.plate_recognizer import character_error_rate  # noqa: E402
from src.models.stn import STN_INPUT_SIZE  # noqa: E402
from src.train.train_end2end import namespace_config, save_checkpoint, seed_everything  # noqa: E402
from src.train.train_recognizer import get_device  # noqa: E402


def batch_tensors(batch: object, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    images = torch.from_numpy(batch.images).to(device)  # type: ignore[attr-defined]
    labels = torch.from_numpy(batch.labels).to(device)  # type: ignore[attr-defined]
    targets, lengths = to_ctc_targets(batch.labels, batch.lengths)  # type: ignore[attr-defined]
    return images, labels, targets.to(device), lengths.to(device)


@torch.no_grad()
def evaluate(model: torch.nn.Module, dataset: PlateDataset, device: torch.device, batch_size: int) -> dict[str, float]:
    model.eval()
    truths: list[str] = []
    predictions: list[str] = []
    position_correct = 0.0
    position_total = 0
    length_errors = 0
    elapsed = 0.0
    for batch in dataset.iter_batches(batch_size=batch_size, shuffle=False):
        images, labels, _targets, lengths = batch_tensors(batch, device)
        started = time.perf_counter()
        output = model(images, return_details=True)
        elapsed += time.perf_counter() - started
        decoded = decode_batch(output.logits)
        truths.extend(batch.texts)
        predictions.extend(decoded)
        length_errors += sum(len(p) != len(t) for p, t in zip(decoded, batch.texts))
        correct, total = masked_position_counts(output.position_logits, labels, lengths)
        position_correct += correct
        position_total += total
    return {
        "accuracy": sum(p == t for p, t in zip(predictions, truths)) / max(len(truths), 1),
        "cer": character_error_rate(predictions, truths),
        "length_error_rate": length_errors / max(len(truths), 1),
        "position_accuracy": position_correct / max(position_total, 1),
        "latency_ms": elapsed * 1000.0 / max(len(truths), 1),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="E5 位置辅助头")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/ccpd_manifest_base/samples.jsonl")
    parser.add_argument("--image-root", type=Path, default=ROOT)
    parser.add_argument("--init", type=Path, default=ROOT / "outputs/end2end_affine.pt")
    parser.add_argument("--aux-weight", type=float, choices=(0.0, 0.1, 0.3, 1.0), default=0.1)
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = get_device()
    common = dict(image_root=args.image_root, size=STN_INPUT_SIZE)
    train = PlateDataset.from_manifest(args.manifest, split="train", augment=True, seed=args.seed, **common)
    if 0 < args.limit < len(train):
        train = PlateDataset(train.samples[:args.limit], image_root=train.image_root, size=STN_INPUT_SIZE, augment=True, seed=args.seed)
    val = PlateDataset.from_manifest(args.manifest, split="val", augment=False, seed=args.seed + 1, **common)
    test = PlateDataset.from_manifest(args.manifest, split="test", augment=False, seed=args.seed + 2, **common)

    model = build_auxiliary_recognizer(device=device)
    if args.init:
        payload = torch.load(args.init, map_location=device, weights_only=False)
        model.load_state_dict(payload["state_dict"], strict=False)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1))
    best = -1.0
    best_epoch = 0
    best_state = None
    history: list[dict[str, object]] = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        ctc_total = aux_total = 0.0
        steps = 0
        for batch in train.iter_batches(batch_size=args.batch_size, shuffle=True):
            images, labels, targets, lengths = batch_tensors(batch, device)
            output = model(images, return_details=True)
            ctc = compute_ctc_loss(output.logits, targets, lengths)
            aux = masked_position_cross_entropy(output.position_logits, labels, lengths)
            loss = ctc + args.aux_weight * aux
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            ctc_total += float(ctc.item())
            aux_total += float(aux.item())
            steps += 1
        scheduler.step()
        val_metrics = evaluate(model, val, device, args.batch_size)
        row = {"epoch": epoch, "ctc_loss": round(ctc_total/max(steps,1),4), "aux_loss": round(aux_total/max(steps,1),4), **{f"val_{k}": round(v,4) for k,v in val_metrics.items()}}
        history.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if val_metrics["accuracy"] > best:
            best = val_metrics["accuracy"]
            best_epoch = epoch
            best_state = deepcopy(model.state_dict())
    if best_state is not None:
        model.load_state_dict(best_state)
    test_metrics = evaluate(model, test, device, args.batch_size)
    elapsed = time.perf_counter() - started
    output = args.output or ROOT / "outputs" / f"e5_aux{args.aux_weight:g}_seed{args.seed}.pt"
    metrics = {
        "best_val_accuracy": round(best,4), "best_epoch": best_epoch,
        "aux_weight": args.aux_weight, "seed": args.seed,
        "elapsed_seconds": round(elapsed,2), "parameters": model.describe(),
        **{f"test_{k}": round(v,4) for k,v in test_metrics.items()},
    }
    save_checkpoint(model, output, "affine", metrics, model_config=model.model_config(), run_config=namespace_config(args), history=history, best_epoch=best_epoch)
    print(json.dumps({**metrics, "checkpoint": str(output)}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

