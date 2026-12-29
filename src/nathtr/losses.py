"""Training losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .config import TrainConfig
from .data import Batch
from .text import BLANK


def ctc_loss(logits, targets, input_lengths, target_lengths, reduction: str = "mean"):
    log_probs = F.log_softmax(logits.float(), dim=-1).transpose(0, 1)
    return F.ctc_loss(
        log_probs, targets, input_lengths, target_lengths,
        blank=BLANK, reduction=reduction, zero_infinity=True,
    )


def weighted_final_loss(out: dict, batch: Batch, cfg: TrainConfig, weight_hard_lines: bool):
    """Length-normalised CTC loss that can give more weight to difficult lines."""
    per_line = ctc_loss(
        out["ctc_logits"], batch.char_targets, out["input_lengths"], batch.char_lengths, "none"
    ) / batch.char_lengths.clamp_min(1)
    if not weight_hard_lines:
        return per_line.mean()
    with torch.no_grad():
        relative = per_line / per_line.mean().clamp_min(1e-6)
        weight = 1.0 + cfg.hard_loss_scale * (relative - 1.0).clamp_min(0.0)
        weight = weight.clamp(1.0, cfg.hard_loss_max_weight)
    return (per_line * weight).mean()


def boundary_loss(out: dict, batch: Batch):
    weight = batch.boundary_masks + 0.1
    total = F.binary_cross_entropy_with_logits(
        out["boundary_logits"].float(), batch.boundary_targets, weight=weight, reduction="sum"
    )
    return total / weight.sum().clamp_min(1.0)


def distillation_loss(student, teacher, lengths, temperature: float):
    """KL divergence from teacher to student, ignoring padded time steps."""
    target = F.softmax(teacher.detach().float() / temperature, dim=-1)
    log_student = F.log_softmax(student.float() / temperature, dim=-1)
    kl = F.kl_div(log_student, target, reduction="none").sum(dim=-1) * temperature**2
    mask = torch.arange(student.size(1), device=student.device)[None] < lengths[:, None]
    return (kl * mask).sum() / mask.sum().clamp_min(1)
