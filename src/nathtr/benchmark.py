"""Time NAT-HTR against TrOCR with its decoder cache off and on.

TrOCR's published generation settings turn the cache off, so every new token
recomputes the whole line. Switching it on gives the same text sooner and makes
the fairer comparison.
"""

from __future__ import annotations

import argparse
import json

import torch
from torch.utils.data import DataLoader

from . import checkpoint
from .config import DataConfig, ModelConfig
from .data import Collator, LineDataset, load_iam
from .evaluate import measure_speed
from .model import NatHtr
from .text import CharVocab, greedy_decode


def compare(model, vocab, trocr, processor, rows, cfg: DataConfig, device, batches=50, warmup=5) -> dict:
    """Milliseconds per image for each system, on the same lines. Image preparation is not timed."""
    model.to(device).eval()
    trocr.to(device).eval()
    rows = [rows[i] for i in range(min(len(rows), (batches + warmup) * cfg.eval_batch_size))]
    collate = Collator(cfg, vocab, patch_size=model.cfg.patch_size, row_bands=model.cfg.row_bands)

    def nat(batch):
        out = model(batch.pixel_values.to(device), batch.image_widths.to(device))
        greedy_decode(out["ctc_logits"], out["input_lengths"], vocab)

    def with_trocr_pixels(items):
        batch = collate(items)
        batch.pixel_values = processor(images=[it["image"] for it in items], return_tensors="pt").pixel_values
        return batch

    def trocr_run(use_cache):
        def run(batch):
            ids = trocr.generate(
                batch.pixel_values.to(device), max_new_tokens=cfg.max_char_len, num_beams=1, use_cache=use_cache
            )
            processor.batch_decode(ids, skip_special_tokens=True)

        return run

    def time_it(run, collate_fn):
        loader = DataLoader(LineDataset(rows), cfg.eval_batch_size, collate_fn=collate_fn)
        return measure_speed(run, loader, device, warmup, batches)["ms_per_image"]

    result = {
        "nat_htr": time_it(nat, collate),
        "trocr_cache_off": time_it(trocr_run(False), with_trocr_pixels),
        "trocr_cache_on": time_it(trocr_run(True), with_trocr_pixels),
    }
    result["speedup_cache_off"] = result["trocr_cache_off"] / result["nat_htr"]
    result["speedup_cache_on"] = result["trocr_cache_on"] / result["nat_htr"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", help="without one, an untrained NAT-HTR of the same size is timed")
    parser.add_argument("--batches", type=int, default=50)
    parser.add_argument("--output", help="write the results to this JSON file")
    args = parser.parse_args()

    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    if args.checkpoint:
        model, vocab, cfg = checkpoint.load(args.checkpoint)
    else:
        cfg = DataConfig()
        vocab = CharVocab.from_texts(["abcdefghijklmnopqrstuvwxyz ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789.,;:!?'\"()-&#*+/"])
        model = NatHtr(ModelConfig(), len(vocab), cfg.bpe_vocab_size)
    trocr = VisionEncoderDecoderModel.from_pretrained(model.cfg.trocr_name)
    processor = TrOCRProcessor.from_pretrained(model.cfg.trocr_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    result = compare(
        model, vocab, trocr, processor, load_iam(cfg.dataset_name)["test"], cfg, device, args.batches
    )
    result |= {
        "trained": bool(args.checkpoint),
        "batch_size": cfg.eval_batch_size,
        "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
    }
    text = json.dumps(result, indent=2)
    print(text)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")


if __name__ == "__main__":
    main()
