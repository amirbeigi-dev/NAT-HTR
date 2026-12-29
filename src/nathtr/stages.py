"""The six training stages of the V3.1 run.

``q1`` and ``aux`` stages train only private heads, so the recognition path that
the final exit uses cannot change while they run.
"""

from __future__ import annotations

from dataclasses import dataclass

from torch import nn

PRIVATE_HEADS = {
    "q1": ("q1_head.",),
    "aux": ("bpe_q3_head.", "bpe_final_head.", "boundary_head."),
}


@dataclass(frozen=True)
class Stage:
    name: str
    mode: str  # "full", "q1" or "aux"
    max_epochs: int
    min_epochs: int
    patience: int
    lr_encoder: float
    lr_heads: float
    w_q2: float = 0.0
    w_q3: float = 0.0
    w_q1: float = 0.0
    w_aux: float = 0.0
    w_boundary: float = 0.0
    patch: bool = False


STAGES = (
    Stage("foundation", "full", 24, 12, 6, 1e-5, 2e-4, w_q2=0.05, w_q3=0.35),
    Stage("local", "q1", 16, 3, 4, 0.0, 1.2e-4, w_q1=0.04),
    Stage("aux", "aux", 12, 4, 5, 0.0, 3e-4, w_aux=1.0, w_boundary=0.02),
    Stage("highres", "full", 52, 4, 5, 4e-6, 1.2e-4, 0.10, 0.35, w_aux=1.0, w_boundary=0.02),
    Stage("polish", "full", 8, 4, 5, 7e-7, 5e-5, 0.10, 0.35, w_aux=1.0, w_boundary=0.02),
    Stage("late_patch", "full", 8, 4, 5, 3e-7, 2e-5, 0.10, 0.35, w_aux=1.0, w_boundary=0.02, patch=True),
)


def prepare(model: nn.Module, stage: Stage, train_encoder: bool) -> None:
    """Set which parameters train, and train/eval mode, for one epoch."""
    if stage.mode == "full":
        model.train()
        for name, p in model.named_parameters():
            p.requires_grad = train_encoder or not name.startswith("encoder.")
        return
    # Eval mode keeps batch-norm statistics and dropout fixed in the frozen parts.
    model.eval()
    prefixes = PRIVATE_HEADS[stage.mode]
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith(prefixes)
