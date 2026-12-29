"""Read the text in images of single handwritten lines."""

from __future__ import annotations

import argparse

import torch
from PIL import Image

from . import checkpoint
from .data import Collator
from .text import greedy_decode


@torch.inference_mode()
def predict(model, vocab, cfg, images: list[Image.Image], device="cpu") -> list[str]:
    collate = Collator(cfg, vocab, patch_size=model.cfg.patch_size, row_bands=model.cfg.row_bands)
    batch = collate([{"image": im.convert("RGB"), "text": ""} for im in images]).to(device)
    out = model(batch.pixel_values, batch.image_widths)
    return greedy_decode(out["ctc_logits"], out["input_lengths"], vocab)


def main() -> None:
    parser = argparse.ArgumentParser(description="Recognise handwritten line images.")
    parser.add_argument("checkpoint")
    parser.add_argument("images", nargs="+")
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab, cfg = checkpoint.load(args.checkpoint)
    model.to(device)
    for path in args.images:
        print(f"{path}\t{predict(model, vocab, cfg, [Image.open(path)], device)[0]}")


if __name__ == "__main__":
    main()
