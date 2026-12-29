"""IAM line images, resizing and batching."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np
import torch
from PIL import Image, ImageEnhance, ImageFilter
from torch.utils.data import Dataset

from .config import DataConfig
from .text import BpeVocab, CharVocab, normalize_text


@dataclass
class Batch:
    pixel_values: torch.Tensor
    image_widths: torch.Tensor
    char_targets: torch.Tensor
    char_lengths: torch.Tensor
    bpe_targets: torch.Tensor
    bpe_lengths: torch.Tensor
    boundary_targets: torch.Tensor
    boundary_masks: torch.Tensor
    texts: list[str]

    def to(self, device) -> Batch:
        moved = {
            k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v
            for k, v in self.__dict__.items()
        }
        return Batch(**moved)


class LineDataset(Dataset):
    """Wraps any indexable collection of ``{"image": PIL.Image, "text": str}``."""

    def __init__(self, rows, augment: bool = False):
        self.rows = rows
        self.augment = augment

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> dict:
        row = self.rows[int(index)]
        image = row["image"].convert("RGB")
        return {
            "image": augment_line(image) if self.augment else image,
            "text": normalize_text(row["text"]),
        }


def load_iam(name: str = DataConfig.dataset_name) -> dict:
    from datasets import load_dataset

    data = load_dataset(name)
    return {split: data[split] for split in ("train", "validation", "test")}


def augment_line(image: Image.Image) -> Image.Image:
    if random.random() < 0.35:
        image = ImageEnhance.Contrast(image).enhance(random.uniform(0.75, 1.25))
    if random.random() < 0.25:
        image = ImageEnhance.Brightness(image).enhance(random.uniform(0.85, 1.15))
    if random.random() < 0.15:
        image = image.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.0, 0.55)))
    if random.random() < 0.30:
        w, h = image.size
        image = image.resize((max(8, round(w * random.uniform(0.92, 1.08))), h), Image.BICUBIC)
    if random.random() < 0.20:
        shear = random.uniform(-0.08, 0.08)
        image = image.transform(
            image.size, Image.AFFINE, (1, shear, 0, 0, 1, 0),
            resample=Image.BICUBIC, fillcolor=(255, 255, 255),
        )
    return image


def boundary_target(text: str, valid_t: int, total_t: int) -> tuple[np.ndarray, np.ndarray]:
    """Approximate word boundaries, assuming characters are evenly spaced."""
    target = np.zeros(total_t, dtype=np.float32)
    mask = np.zeros(total_t, dtype=np.float32)
    for i, char in enumerate(text):
        pos = min(total_t - 1, max(0, round((i + 0.5) / len(text) * valid_t)))
        if char == " ":
            target[max(0, pos - 1) : pos + 2] = 1.0
        mask[pos] = 1.0
    return target, mask


class Collator:
    def __init__(
        self,
        cfg: DataConfig,
        vocab: CharVocab,
        bpe: BpeVocab | None = None,
        patch_size: int = 16,
        row_bands: int = 3,
        mean: tuple[float, ...] = (0.5, 0.5, 0.5),
        std: tuple[float, ...] = (0.5, 0.5, 0.5),
    ):
        self.cfg, self.vocab, self.bpe = cfg, vocab, bpe
        self.patch_size, self.row_bands = patch_size, row_bands
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)

    def scaled_width(self, image: Image.Image) -> int:
        w, h = image.size
        return max(self.patch_size, round(w * self.cfg.width_reference_h / max(h, 1)))

    def bucket(self, images: list[Image.Image]) -> int:
        widest = max(self.scaled_width(im) for im in images)
        return next((w for w in self.cfg.width_buckets if widest <= w), self.cfg.width_buckets[-1])

    def render(self, image: Image.Image, target_w: int) -> tuple[torch.Tensor, int]:
        width = min(target_w, self.scaled_width(image))
        width = min(target_w, math.ceil(width / self.patch_size) * self.patch_size)
        canvas = Image.new("RGB", (target_w, self.cfg.img_h), (255, 255, 255))
        canvas.paste(image.resize((width, self.cfg.img_h), Image.BICUBIC), (0, 0))
        pixels = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return (pixels - self.mean) / self.std, width

    def __call__(self, items: list[dict]) -> Batch:
        target_w = self.bucket([it["image"] for it in items])
        total_t = target_w // self.patch_size * self.row_bands
        rendered = [self.render(it["image"], target_w) for it in items]
        texts = [it["text"] for it in items]
        chars = [self.vocab.encode(t, self.cfg.max_char_len) for t in texts]
        units = [self.bpe.encode(t, self.cfg.max_bpe_len) if self.bpe else [] for t in texts]
        bounds = [
            boundary_target(t, w // self.patch_size * self.row_bands, total_t)
            for t, (_, w) in zip(texts, rendered)
        ]
        return Batch(
            pixel_values=torch.stack([p for p, _ in rendered]),
            image_widths=torch.tensor([w for _, w in rendered]),
            char_targets=torch.tensor([i for ids in chars for i in ids], dtype=torch.long),
            char_lengths=torch.tensor([len(ids) for ids in chars]),
            bpe_targets=torch.tensor([i for ids in units for i in ids], dtype=torch.long),
            bpe_lengths=torch.tensor([len(ids) for ids in units]),
            boundary_targets=torch.from_numpy(np.stack([t for t, _ in bounds])),
            boundary_masks=torch.from_numpy(np.stack([m for _, m in bounds])),
            texts=texts,
        )
