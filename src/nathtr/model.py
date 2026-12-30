"""The NAT-HTR V3.1 network and the simple ViT+CTC baseline.

Parameter names match the original training notebooks, so their checkpoints load.
"""

from __future__ import annotations

import math
import random

import torch
import torch.nn.functional as F
from torch import nn

from .config import ModelConfig

# Recognition exits, from shallowest to deepest, and their output keys.
EXITS = {
    "q1": "q1_logits",
    "q2": "q2_logits",
    "q3": "q3_logits",
    "base": "base_logits",
    "final": "ctc_logits",
}


def load_trocr_encoder(name: str) -> nn.Module:
    from transformers import VisionEncoderDecoderModel

    return VisionEncoderDecoderModel.from_pretrained(name).encoder


def empty_trocr_encoder(name: str) -> nn.Module:
    """The same encoder without its weights, for loading a trained NAT-HTR over it."""
    from transformers import AutoConfig, AutoModel, ViTConfig

    if name == "microsoft/trocr-base-handwritten":  # known, so reading a line needs no download
        config = ViTConfig(image_size=384, qkv_bias=False)
    else:
        config = AutoConfig.from_pretrained(name).encoder
    return AutoModel.from_config(config)


class TemporalConvBlock(nn.Module):
    def __init__(self, channels: int, kernel: int = 5, dropout: float = 0.1):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(channels),
            nn.Conv1d(channels, channels, kernel, padding=kernel // 2, groups=channels),
            nn.GELU(),
            nn.Conv1d(channels, channels, 1),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        return x + self.net[1:](self.net[0](x).transpose(1, 2)).transpose(1, 2)


class WidthSelfAttentionBlock(nn.Module):
    def __init__(self, channels: int, nhead: int, d_ff: int, dropout: float):
        super().__init__()
        self.conv = TemporalConvBlock(channels, dropout=dropout)
        self.attn = nn.MultiheadAttention(channels, nhead, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)
        self.ff = nn.Sequential(
            nn.Linear(channels, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, channels), nn.Dropout(dropout),
        )

    def forward(self, x, key_padding_mask=None):
        x = self.conv(x)
        y = self.norm1(x)
        x = x + self.attn(y, y, y, key_padding_mask=key_padding_mask, need_weights=False)[0]
        return x + self.ff(self.norm2(x))


class SeparableConv2d(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, in_ch, 3, stride=stride, padding=1, groups=in_ch, bias=False),
            nn.BatchNorm2d(in_ch), nn.GELU(),
            nn.Conv2d(in_ch, out_ch, 1, bias=False),
            nn.BatchNorm2d(out_ch), nn.GELU(),
        )

    def forward(self, x):
        return self.net(x)


class LocalDetailStem(nn.Module):
    """Small convolutional branch for stroke detail that 16-pixel patches can lose."""

    def __init__(self, out_ch: int):
        super().__init__()
        self.net = nn.Sequential(
            SeparableConv2d(3, out_ch // 2, stride=2),
            SeparableConv2d(out_ch // 2, out_ch, stride=2),
            SeparableConv2d(out_ch, out_ch, stride=2),
            SeparableConv2d(out_ch, out_ch, stride=2),
        )

    def forward(self, x):
        return self.net(x)


class RowAwareWidthPool(nn.Module):
    """Pools patch rows into a few vertical bands and interleaves them by column."""

    def __init__(self, channels: int, bands: int, strength: float):
        super().__init__()
        self.bands, self.strength = bands, strength
        self.score = nn.Linear(channels, bands)

    def forward(self, grid):
        b, rows, w, c = grid.shape
        centers = torch.linspace(0, rows - 1, self.bands, device=grid.device)
        row_ids = torch.arange(rows, device=grid.device).float()
        prior = -((row_ids[None] - centers[:, None]) ** 2) / max((rows / self.bands) ** 2, 1.0)
        scores = self.score(grid).permute(0, 3, 1, 2)
        weights = (scores + self.strength * prior[None, :, :, None]).softmax(dim=2)
        banded = torch.einsum("bkrw,brwc->bkwc", weights, grid)
        return banded.permute(0, 2, 1, 3).reshape(b, w * self.bands, c)


class NatHtr(nn.Module):
    def __init__(self, cfg: ModelConfig, vocab_size: int, bpe_size: int, encoder: nn.Module | None = None):
        super().__init__()
        self.cfg, self.vocab_size = cfg, vocab_size
        d = cfg.d_model
        self.encoder = encoder if encoder is not None else load_trocr_encoder(cfg.trocr_name)
        hidden = self.encoder.config.hidden_size
        self.patch_proj = nn.Sequential(
            nn.LayerNorm(hidden), nn.Linear(hidden, d), nn.GELU(), nn.Dropout(cfg.dropout)
        )
        self.local_stem = LocalDetailStem(cfg.local_stem_channels)
        self.local_proj = nn.Sequential(nn.Conv2d(cfg.local_stem_channels, d, 1), nn.GELU())
        self.local_gate = nn.Parameter(torch.tensor(-2.0))
        self.row_pool = RowAwareWidthPool(d, cfg.row_bands, cfg.row_band_strength)
        self.width_blocks = nn.ModuleList(
            WidthSelfAttentionBlock(d, cfg.nhead, cfg.d_ff, cfg.dropout) for _ in range(cfg.width_blocks)
        )
        self.temporal = self._transformer(cfg.temporal_layers)
        self.q1_head = nn.Linear(d, vocab_size)
        self.q2_head = nn.Linear(d, vocab_size)
        self.q3_head = nn.Linear(d, vocab_size)
        self.final_head = nn.Linear(d, vocab_size)
        self.bpe_q3_head = nn.Linear(d, bpe_size)
        self.bpe_final_head = nn.Linear(d, bpe_size)
        self.boundary_head = nn.Linear(d, 1)
        context = 2 * d + 2
        self.conf_patch_in = nn.Sequential(
            nn.Linear(context, d), nn.LayerNorm(d), nn.GELU(), nn.Dropout(cfg.dropout)
        )
        self.conf_patch_refiner = self._transformer(cfg.correction_layers)
        self.conf_patch_gate = nn.Sequential(nn.Linear(context, d // 2), nn.GELU(), nn.Linear(d // 2, 1))
        nn.init.constant_(self.conf_patch_gate[-1].bias, cfg.correction_gate_bias)
        self.conf_patch_delta = nn.Linear(d, vocab_size)
        self.delta_scale = nn.Parameter(torch.tensor(0.08))

    def _transformer(self, layers: int) -> nn.TransformerEncoder:
        cfg = self.cfg
        layer = nn.TransformerEncoderLayer(
            cfg.d_model, cfg.nhead, cfg.d_ff, cfg.dropout, "gelu", batch_first=True, norm_first=True
        )
        return nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)

    def encode_grid(self, pixels):
        rows = pixels.shape[-2] // self.cfg.patch_size
        cols = pixels.shape[-1] // self.cfg.patch_size
        tokens = self.encoder(pixel_values=pixels, interpolate_pos_encoding=True).last_hidden_state
        # Drop the leading CLS token, and any other prefix token, before reshaping.
        extra = tokens.size(1) - rows * cols
        if extra not in (0, 1):
            raise RuntimeError(f"expected {rows * cols} patch tokens, got {tokens.size(1)}")
        grid = self.patch_proj(tokens[:, extra:].reshape(pixels.size(0), rows, cols, -1))
        local = F.adaptive_avg_pool2d(self.local_stem(pixels), (rows, cols))
        return grid + torch.sigmoid(self.local_gate) * self.local_proj(local).permute(0, 2, 3, 1)

    def _mask_span(self, seq, lengths):
        if not self.training or random.random() > self.cfg.feature_span_mask_p:
            return seq
        seq = seq.clone()
        for i, n in enumerate(lengths.tolist()):
            if n > 4:
                span = random.randint(1, max(1, int(n * self.cfg.feature_span_mask_max_frac)))
                start = random.randint(0, n - span)
                seq[i, start : start + span] = 0
        return seq

    def forward(self, pixel_values, image_widths, patch_alpha: float = 0.0) -> dict:
        cfg = self.cfg
        seq = self.row_pool(self.encode_grid(pixel_values))
        steps = seq.size(1)
        lengths = torch.ceil(image_widths.float() / cfg.patch_size).long() * cfg.row_bands
        lengths = lengths.clamp(1, steps)
        padding = torch.arange(steps, device=seq.device)[None] >= lengths[:, None]
        seq = self._mask_span(seq, lengths)
        states = []
        for block in self.width_blocks:
            seq = block(seq, key_padding_mask=padding)
            states.append(seq)
        final = self.temporal(seq, src_key_padding_mask=padding)
        base = self.final_head(final)

        with torch.no_grad():
            probs = base.softmax(dim=-1)
            top = probs.amax(dim=-1, keepdim=True).to(final.dtype)
            entropy = -(probs * probs.clamp_min(1e-8).log()).sum(dim=-1, keepdim=True)
            entropy = (entropy / math.log(max(self.vocab_size, 2))).to(final.dtype)
        context = torch.cat([final, seq, top, entropy], dim=-1)
        refined = self.conf_patch_refiner(self.conf_patch_in(context), src_key_padding_mask=padding)
        boost = (0.35 + 0.65 * entropy).clamp(0.25, 1.0)
        raw_gate = torch.sigmoid(self.conf_patch_gate(context))
        gate = cfg.correction_gate_floor + (1.0 - cfg.correction_gate_floor) * raw_gate * boost
        delta = self.conf_patch_delta(refined)
        corrected = base + float(patch_alpha) * self.delta_scale.clamp(0.0, 1.0) * gate * delta

        return {
            "q1_logits": self.q1_head(states[0]),
            "q2_logits": self.q2_head(states[min(1, len(states) - 1)]),
            "q3_logits": self.q3_head(seq),
            "base_logits": base,
            "ctc_logits": corrected,
            "bpe_q3_logits": self.bpe_q3_head(seq),
            "bpe_logits": self.bpe_final_head(final),
            "boundary_logits": self.boundary_head(final).squeeze(-1),
            "correction_gate": gate,
            "delta_logits": delta,
            "input_lengths": lengths,
        }


class ViTCtcBaseline(nn.Module):
    """TrOCR encoder with one CTC head over the raster-ordered patch tokens."""

    def __init__(self, vocab_size: int, trocr_name: str = ModelConfig.trocr_name,
                 dropout: float = 0.1, encoder: nn.Module | None = None):
        super().__init__()
        self.encoder = encoder if encoder is not None else load_trocr_encoder(trocr_name)
        self.dropout = nn.Dropout(dropout)
        self.ctc_head = nn.Linear(self.encoder.config.hidden_size, vocab_size)

    def forward(self, pixel_values) -> dict:
        tokens = self.encoder(pixel_values=pixel_values).last_hidden_state[:, 1:]
        logits = self.ctc_head(self.dropout(tokens))
        lengths = torch.full((logits.size(0),), logits.size(1), device=logits.device)
        return {"logits": logits, "input_lengths": lengths}
