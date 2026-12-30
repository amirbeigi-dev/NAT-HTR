"""Weight averaging, saving and loading."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .config import DataConfig, ModelConfig, from_dict
from .model import NatHtr, empty_trocr_encoder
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


# Names that the transformers library changed inside its image encoder.
ENCODER_RENAMES = (
    ("encoder.encoder.layer.", "encoder.layers."),
    (".attention.attention.query.", ".attention.q_proj."),
    (".attention.attention.key.", ".attention.k_proj."),
    (".attention.attention.value.", ".attention.v_proj."),
    (".attention.output.dense.", ".attention.o_proj."),
    (".intermediate.dense.", ".mlp.fc1."),
    (".output.dense.", ".mlp.fc2."),
)


def _current_name(name: str) -> str:
    if name.startswith("encoder."):
        for old, new in ENCODER_RENAMES:
            name = name.replace(old, new)
    return name


def _match_names(state: dict, model: nn.Module) -> dict:
    """Give the weights the names used by the installed transformers version, older or newer."""
    installed = {_current_name(name): name for name in model.state_dict()}
    return {installed.get(_current_name(name), name): value for name, value in state.items()}


def _numpy_scalars() -> list:
    """What the training history in the original notebooks may contain besides plain numbers."""
    scalar = np.float64(0).__reduce__()[0]
    names = ("numpy._core.multiarray.scalar", "numpy.core.multiarray.scalar")
    kinds = (np.float64, np.float32, np.int64)
    return [(scalar, name) for name in names] + [np.dtype] + [type(np.dtype(kind)) for kind in kinds]


def load(path: str | Path, encoder: nn.Module | None = None) -> tuple[NatHtr, CharVocab, DataConfig]:
    """Load a model with its averaged weights.

    Reads checkpoints written by this package, by the original notebooks and by ``export``.
    """
    with torch.serialization.safe_globals(_numpy_scalars()):
        data = torch.load(path, map_location="cpu", weights_only=True)
    state = dict(data["model"])
    state.update(data.get("ema") or {})
    vocab = CharVocab(data["char_to_id"])
    if state["final_head.weight"].size(0) != len(vocab):
        raise ValueError("checkpoint vocabulary does not match its output layer")
    model_cfg = from_dict(ModelConfig, data["config"])
    if encoder is None:
        encoder = empty_trocr_encoder(model_cfg.trocr_name)
    model = NatHtr(model_cfg, len(vocab), state["bpe_final_head.weight"].size(0), encoder)
    model.load_state_dict(_match_names(state, model))
    return model.eval(), vocab, from_dict(DataConfig, data["config"])


def export(model: NatHtr, vocab: CharVocab, data_cfg: DataConfig, path: str | Path) -> None:
    """Write only what is needed to read text, in half precision. Much smaller than a training checkpoint."""
    state = {k: v.half() if v.is_floating_point() else v for k, v in model.state_dict().items()}
    config = {**asdict(model.cfg), **asdict(data_cfg)}
    torch.save({"model": state, "char_to_id": vocab.char_to_id, "config": config}, path)
