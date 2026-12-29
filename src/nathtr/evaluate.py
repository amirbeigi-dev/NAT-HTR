"""Accuracy on IAM and inference speed."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from . import checkpoint
from .data import Collator, LineDataset, load_iam
from .metrics import error_rates, line_cer
from .model import EXITS
from .text import CharVocab, greedy_decode


@torch.inference_mode()
def evaluate(model, loader, vocab: CharVocab, device, patch_alpha: float = 0.0) -> dict:
    """Error rates for every exit.

    ``oracle`` picks the best exit per line using the reference text. It is an
    upper bound for exit selection and not a result the model can achieve.
    """
    model.eval()
    refs, preds = [], {name: [] for name in EXITS}
    for batch in loader:
        batch = batch.to(device)
        out = model(batch.pixel_values, batch.image_widths, patch_alpha)
        refs += batch.texts
        for name, key in EXITS.items():
            preds[name] += greedy_decode(out[key], out["input_lengths"], vocab)
    result = {name: error_rates(refs, p) for name, p in preds.items()}
    oracle = [
        min(candidates, key=lambda p: line_cer(ref, p))
        for ref, candidates in zip(refs, zip(*(preds[n] for n in ("base", "final", "q1", "q2", "q3"))))
    ]
    result["oracle"] = error_rates(refs, oracle)
    result["lines"] = len(refs)
    return result


def _sync(device) -> None:
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize()


@torch.inference_mode()
def measure_speed(run, batches, device, warmup: int = 5, measured: int = 50) -> dict:
    """Time ``run(batch)`` in milliseconds per image, after warm-up batches."""
    seconds, images, count = 0.0, 0, 0
    for i, batch in enumerate(batches):
        if count == measured:
            break
        _sync(device)
        start = time.perf_counter()
        run(batch)
        _sync(device)
        if i >= warmup:
            seconds += time.perf_counter() - start
            images += len(batch.texts)
            count += 1
    if not images:
        raise ValueError("not enough batches to measure speed")
    return {"ms_per_image": 1000.0 * seconds / images, "images": images}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate a checkpoint on IAM lines.")
    parser.add_argument("checkpoint")
    parser.add_argument("--split", choices=("validation", "test"), default="test")
    parser.add_argument("--output", help="write the results to this JSON file")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab, cfg = checkpoint.load(args.checkpoint)
    model.to(device)
    collate = Collator(cfg, vocab, patch_size=model.cfg.patch_size, row_bands=model.cfg.row_bands)
    loader = DataLoader(
        LineDataset(load_iam(cfg.dataset_name)[args.split]), cfg.eval_batch_size, collate_fn=collate
    )
    result = {"split": args.split, **evaluate(model, loader, vocab, device)}

    def run(batch):
        batch = batch.to(device)
        out = model(batch.pixel_values, batch.image_widths)
        greedy_decode(out["ctc_logits"], out["input_lengths"], vocab)

    result["speed"] = {**measure_speed(run, loader, device), "device": device, "batch_size": cfg.eval_batch_size}
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
