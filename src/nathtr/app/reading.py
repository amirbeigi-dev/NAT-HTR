"""Read one line and keep what the page shows: letters, positions, certainty and time."""

from __future__ import annotations

import time

import numpy as np
import torch
from PIL import Image, ImageFilter, ImageOps

from ..data import Collator
from ..text import BLANK, CharVocab


def ink_box(grey: Image.Image) -> tuple[int, int, int, int]:
    """Left, top, right and bottom of the writing, or of the whole image when no writing stands out."""
    whole = (0, 0, *grey.size)
    scale = max(8, grey.height // 32)
    small = grey.resize([max(1, side // scale) for side in grey.size])
    paper = small.filter(ImageFilter.MaxFilter(5)).filter(ImageFilter.GaussianBlur(6)).resize(grey.size)
    # Dividing by the paper around each pixel keeps shadows in a photo from counting as ink.
    shade = np.clip(np.asarray(grey, float) / np.maximum(np.asarray(paper, float), 1), 0, 1)
    ink = shade < min(0.8, (shade.min() + 1) / 2 + 0.05)
    rows, columns = (np.flatnonzero(ink.sum(axis) >= 2) for axis in (1, 0))
    if len(rows) < 3 or len(columns) < 3:
        return whole
    pad = max(4, round(0.12 * (rows[-1] - rows[0])))
    return (
        max(0, int(columns[0]) - pad), max(0, int(rows[0]) - pad),
        min(grey.width, int(columns[-1]) + pad + 1), min(grey.height, int(rows[-1]) + pad + 1),
    )


def prepare(image: Image.Image) -> tuple[Image.Image, tuple[float, float]]:
    """Turn a photo upright, cut the empty margins and stretch the contrast, closer to the training scans.

    Also returns where the cut starts and ends, as fractions of the original width.
    """
    image = ImageOps.exif_transpose(image)
    if image.mode in ("RGBA", "LA", "PA") or "transparency" in image.info:
        image = image.convert("RGBA")
        image = Image.alpha_composite(Image.new("RGBA", image.size, "white"), image)
    grey = image.convert("L")
    box = ink_box(grey)
    ready = ImageOps.autocontrast(grey.crop(box), cutoff=1).convert("RGB")
    return ready, (box[0] / grey.width, box[2] / grey.width)


def place(reading: dict, span: tuple[float, float]) -> dict:
    """Move positions found in the cut image back to the original one."""
    left, right = span
    per_width = len(reading["trace"]) / (right - left)
    before, after = round(left * per_width), round((1 - right) * per_width)
    return {
        **reading,
        "chars": [{**c, "x": left + c["x"] * (right - left)} for c in reading["chars"]],
        "trace": [0.0] * before + reading["trace"] + [0.0] * after,
    }


def align(logits: torch.Tensor, vocab: CharVocab, others: int = 3) -> dict:
    """Greedy CTC decoding of a (steps, vocab) tensor that also says where each letter was found.

    Positions are fractions of the image width. A letter's probability is the highest one in its run of steps.
    They come from the CTC output, so they are close to the ink but not an exact segmentation of it.
    """
    probs = logits.float().softmax(-1).cpu()
    steps = len(probs)
    best = probs.argmax(-1).tolist()
    runs: list[list[int]] = []
    for step, token in enumerate(best):
        if token == BLANK:
            continue
        if step and best[step - 1] == token:
            runs[-1].append(step)
        else:
            runs.append([step])

    chars = []
    for run in runs:
        peak = max(run, key=lambda s: probs[s, best[s]].item())
        char = vocab.id_to_char[best[peak]]
        if char == " " and (not chars or chars[-1]["c"] == " "):
            continue  # the text has no leading or repeated spaces
        values, ids = probs[peak].topk(min(others + 1, probs.size(1)))
        chars.append({
            "c": char,
            "x": (peak + 0.5) / steps,
            "p": round(probs[peak, best[peak]].item(), 4),
            # An empty string stands for "no letter here".
            "others": [
                [vocab.id_to_char.get(i, ""), round(p, 4)]
                for p, i in zip(values.tolist(), ids.tolist())
                if i != best[peak]
            ][:others],
        })
    if chars and chars[-1]["c"] == " ":
        chars.pop()
    letters = probs.clone()
    letters[:, BLANK] = 0
    return {
        "text": "".join(c["c"] for c in chars),
        "chars": chars,
        "trace": [round(p, 3) for p in letters.amax(-1).tolist()],
    }


class NatReader:
    def __init__(self, model, vocab: CharVocab, cfg, device="cpu"):
        self.model, self.vocab, self.device = model.to(device).eval(), vocab, device
        self.collate = Collator(cfg, vocab, patch_size=model.cfg.patch_size, row_bands=model.cfg.row_bands)

    @torch.inference_mode()
    def __call__(self, image: Image.Image) -> dict:
        start = time.perf_counter()
        batch = self.collate([{"image": image, "text": ""}]).to(self.device)
        out = self.model(batch.pixel_values, batch.image_widths)
        logits = out["ctc_logits"][0, : int(out["input_lengths"][0])].cpu()  # copying waits for the GPU
        ms = 1000 * (time.perf_counter() - start)
        return {**align(logits, self.vocab), "ms": round(ms, 1)}


class TrocrReader:
    """TrOCR with its decoder cache on. Notes when each piece of text was ready."""

    def __init__(self, trocr, processor, device="cpu"):
        self.trocr, self.processor, self.device = trocr.to(device).eval(), processor, device

    @classmethod
    def from_pretrained(cls, name: str, device="cpu") -> TrocrReader:
        from transformers import TrOCRProcessor, VisionEncoderDecoderModel

        return cls(VisionEncoderDecoderModel.from_pretrained(name), TrOCRProcessor.from_pretrained(name), device)

    @torch.inference_mode()
    def __call__(self, image: Image.Image) -> dict:
        clock = _Clock()
        pixels = self.processor(images=image, return_tensors="pt").pixel_values.to(self.device)
        # The published settings switch the cache off, which would make TrOCR look slower than it is.
        self.trocr.generate(pixels, max_new_tokens=128, num_beams=1, use_cache=True, streamer=clock)
        ms = 1000 * (time.perf_counter() - clock.start)
        text, pieces = "", []
        for n, at in enumerate(clock.times, 1):
            now = self.processor.batch_decode([clock.ids[:n]], skip_special_tokens=True)[0]
            if now.startswith(text) and len(now) > len(text):
                pieces.append([now[len(text):], round(at, 1)])
                text = now
        return {"text": text, "pieces": pieces, "ms": round(ms, 1)}


class _Clock:
    """A transformers streamer that keeps every token with the time it arrived."""

    def __init__(self):
        self.start, self.ids, self.times, self.prompt = time.perf_counter(), [], [], True

    def put(self, value: torch.Tensor) -> None:
        if self.prompt:  # the first call carries the start token, not output
            self.prompt = False
            return
        self.ids += value.flatten().tolist()
        self.times.append(1000 * (time.perf_counter() - self.start))

    def end(self) -> None:
        pass
