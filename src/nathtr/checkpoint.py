"""Weight averaging, saving and loading."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import torch
from torch import nn

from .config import DataConfig, ModelConfig, from_dict
from .model import NatHtr
from .text import CharVocab


class Ema:
    """Exponential moving average of the floating-point weights and buffers."""

    def __init__(self, model: nn.Module, decay: float):
        self.decay = decay
        self.reset(model)

    def reset(self, model: nn.Module) -> None:
        self.shadow = {
            k: v.detach().clone() for k, v in model.state_dict().items() if v.is_floating_point()
        }

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        state = model.state_dict()
        for k, v in self.shadow.items():
            v.mul_(self.decay).add_(state[k], alpha=1.0 - self.decay)

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        state = model.state_dict()
        for k, v in self.shadow.items():
            state[k].copy_(v)

    @contextmanager
    def applied(self, model: nn.Module):
        """Use the averaged weights inside the block, then restore the live ones."""
        live = {k: v.detach().clone() for k, v in model.state_dict().items() if k in self.shadow}
        self.copy_to(model)
        try:
            yield
        finally:
            with torch.no_grad():
                state = model.state_dict()
                for k, v in live.items():
                    state[k].copy_(v)


def save(path: str | Path, model: NatHtr, ema: Ema, vocab: CharVocab, data_cfg: DataConfig, **extra) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model": model.state_dict(),
            "ema": ema.shadow,
            "char_to_id": vocab.char_to_id,
            "config": {**asdict(model.cfg), **asdict(data_cfg)},
            **extra,
        },
        path,
    )


def load(path: str | Path, encoder: nn.Module | None = None) -> tuple[NatHtr, CharVocab, DataConfig]:
    """Load a model with its averaged weights.

    Reads checkpoints written by this package and by the original notebooks.
    """
    data = torch.load(path, map_location="cpu", weights_only=True)
    state = dict(data["model"])
    state.update(data.get("ema") or {})
    vocab = CharVocab(data["char_to_id"])
    if state["final_head.weight"].size(0) != len(vocab):
        raise ValueError("checkpoint vocabulary does not match its output layer")
    model = NatHtr(
        from_dict(ModelConfig, data["config"]), len(vocab), state["bpe_final_head.weight"].size(0), encoder
    )
    model.load_state_dict(state)
    return model.eval(), vocab, from_dict(DataConfig, data["config"])
