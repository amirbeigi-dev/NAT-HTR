"""Settings for the model and the training run.

The defaults are the values used for the reported V3.1 run.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass


@dataclass
class ModelConfig:
    trocr_name: str = "microsoft/trocr-base-handwritten"
    patch_size: int = 16
    row_bands: int = 3
    row_band_strength: float = 2.0
    d_model: int = 256
    width_blocks: int = 3
    temporal_layers: int = 2
    nhead: int = 8
    d_ff: int = 1024
    dropout: float = 0.10
    local_stem_channels: int = 160
    feature_span_mask_p: float = 0.28
    feature_span_mask_max_frac: float = 0.08
    correction_layers: int = 1
    correction_gate_floor: float = 0.02
    correction_gate_bias: float = -2.5


@dataclass
class DataConfig:
    dataset_name: str = "Teklia/IAM-line"
    img_h: int = 192
    # Widths are computed as if the line were 128 pixels high, so the image is
    # stretched vertically by 1.5 before it reaches the encoder.
    width_reference_h: int = 128
    width_buckets: tuple[int, ...] = (768, 1024, 1280)
    max_char_len: int = 240
    max_bpe_len: int = 140
    bpe_vocab_size: int = 200
    batch_size: int = 2
    eval_batch_size: int = 4
    num_workers: int = 2


@dataclass
class TrainConfig:
    seed: int = 42
    weight_decay: float = 0.03
    grad_clip: float = 1.0
    grad_accum_steps: int = 2
    use_amp: bool = True
    ema_decay: float = 0.9995
    gradient_checkpointing: bool = True
    freeze_encoder_epochs: int = 3
    hard_loss_start_epoch: int = 36
    hard_loss_scale: float = 0.75
    hard_loss_max_weight: float = 3.0
    patch_start_epoch: int = 113
    patch_alpha: float = 0.30
    # A stage checkpoint is accepted only if its final CER stays within this
    # margin of the checkpoint it started from.
    guard_margin: float = 0.0003
    q1_distill_weight: float = 0.15
    q1_distill_temperature: float = 2.0
    lambda_final: float = 1.0
    lambda_bpe: float = 0.02
    lambda_base_stability: float = 0.35
    lambda_gate_l1: float = 0.015
    lambda_delta_l2: float = 0.0002


def from_dict(cls, values: dict):
    """Build a config from a dictionary, ignoring keys the class does not have."""
    names = {f.name for f in dataclasses.fields(cls)}
    kept = {k: v for k, v in values.items() if k in names}
    if "width_buckets" in kept:
        kept["width_buckets"] = tuple(kept["width_buckets"])
    return cls(**kept)
