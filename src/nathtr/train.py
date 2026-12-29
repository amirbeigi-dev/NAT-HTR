"""Stage-wise training."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from . import checkpoint, losses
from .config import DataConfig, ModelConfig, TrainConfig
from .data import Batch, Collator, LineDataset, load_iam
from .evaluate import evaluate
from .model import NatHtr
from .stages import STAGES, Stage, prepare
from .text import BpeVocab, CharVocab


def stage_loss(out: dict, batch: Batch, stage: Stage, cfg: TrainConfig, epoch: int) -> torch.Tensor:
    lengths = out["input_lengths"]

    def char_ctc(key):
        return losses.ctc_loss(out[key], batch.char_targets, lengths, batch.char_lengths)

    if stage.mode == "q1":
        distill = losses.distillation_loss(
            out["q1_logits"], out["q3_logits"], lengths, cfg.q1_distill_temperature
        )
        return stage.w_q1 * char_ctc("q1_logits") + cfg.q1_distill_weight * distill

    loss = out["ctc_logits"].new_zeros(())
    if stage.w_aux:
        bpe = losses.ctc_loss(out["bpe_logits"], batch.bpe_targets, lengths, batch.bpe_lengths)
        loss = loss + cfg.lambda_bpe * stage.w_aux * bpe
        loss = loss + stage.w_boundary * losses.boundary_loss(out, batch)
    if stage.mode == "aux":
        return loss

    hard = epoch >= cfg.hard_loss_start_epoch
    loss = loss + cfg.lambda_final * losses.weighted_final_loss(out, batch, cfg, hard)
    loss = loss + stage.w_q3 * char_ctc("q3_logits") + stage.w_q2 * char_ctc("q2_logits")
    if patch_active(stage, cfg, epoch):
        gate = out["correction_gate"].squeeze(-1)
        valid = torch.arange(gate.size(1), device=gate.device)[None] < lengths[:, None]
        loss = loss + cfg.lambda_base_stability * char_ctc("base_logits")
        loss = loss + cfg.lambda_gate_l1 * (gate * valid).sum() / valid.sum().clamp_min(1)
        loss = loss + cfg.lambda_delta_l2 * out["delta_logits"].float().pow(2).mean()
    return loss


def patch_active(stage: Stage, cfg: TrainConfig, epoch: int) -> bool:
    return stage.patch or epoch >= cfg.patch_start_epoch


def make_optimizer(model: NatHtr, stage: Stage, cfg: TrainConfig) -> torch.optim.Optimizer:
    encoder, heads = [], []
    for name, p in model.named_parameters():
        (encoder if name.startswith("encoder.") else heads).append(p)
    return torch.optim.AdamW(
        [{"params": encoder, "lr": stage.lr_encoder}, {"params": heads, "lr": stage.lr_heads}],
        weight_decay=cfg.weight_decay,
    )


def train_epoch(model, loader, optimizer, scaler, ema, stage, cfg, epoch, device) -> float:
    alpha = cfg.patch_alpha if patch_active(stage, cfg, epoch) else 0.0
    use_amp = scaler.is_enabled()
    total = 0.0
    optimizer.zero_grad(set_to_none=True)
    for step, batch in enumerate(loader, 1):
        batch = batch.to(device)
        with torch.autocast(torch.device(device).type, enabled=use_amp):
            out = model(batch.pixel_values, batch.image_widths, alpha)
            loss = stage_loss(out, batch, stage, cfg, epoch)
        scaler.scale(loss / cfg.grad_accum_steps).backward()
        if step % cfg.grad_accum_steps == 0 or step == len(loader):
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)
            if stage.mode == "full":
                ema.update(model)
        total += loss.item()
    return total / max(len(loader), 1)


def stage_score(stage: Stage, train_loss: float, metrics: dict) -> float:
    """What a stage tries to lower: its own objective, or the final CER."""
    if stage.mode == "q1":
        return metrics["q1"]["cer"]
    return train_loss if stage.mode == "aux" else metrics["final"]["cer"]


def train(model, train_loader, val_loader, vocab, data_cfg, cfg: TrainConfig, out_dir, device, stages=STAGES):
    """Run every stage and return the path of the last accepted checkpoint."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model.to(device)
    ema = checkpoint.Ema(model, cfg.ema_decay)
    scaler = torch.amp.GradScaler(
        torch.device(device).type, enabled=cfg.use_amp and torch.device(device).type == "cuda"
    )
    history, epoch = [], 0
    accepted, accepted_cer = None, float("inf")

    for stage in stages:
        optimizer = make_optimizer(model, stage, cfg)
        best, best_cer, stale = float("inf"), None, 0
        path = out_dir / f"{stage.name}.pt"
        # Weights to return to if this stage gives no acceptable checkpoint.
        start = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        chosen = None
        for stage_epoch in range(1, stage.max_epochs + 1):
            epoch += 1
            prepare(model, stage, stage.lr_encoder > 0 and epoch > cfg.freeze_encoder_epochs)
            loss = train_epoch(model, train_loader, optimizer, scaler, ema, stage, cfg, epoch, device)
            if stage.mode != "full":
                ema.reset(model)
            alpha = cfg.patch_alpha if patch_active(stage, cfg, epoch) else 0.0
            with ema.applied(model):
                metrics = evaluate(model, val_loader, vocab, device, alpha)
            cer = metrics["final"]["cer"]
            safe = cer <= accepted_cer + cfg.guard_margin
            score = stage_score(stage, loss, metrics)
            history.append(
                {"epoch": epoch, "stage": stage.name, "loss": loss, "accepted": False, "safe": safe, **metrics}
            )
            if safe and score < best:
                best, best_cer, stale = score, cer, 0
                chosen = {k: v.cpu().clone() for k, v in ema.shadow.items()}
                history[-1]["accepted"] = True
                checkpoint.save(path, model, ema, vocab, data_cfg, epoch=epoch, val_cer=cer)
            else:
                stale += 1
            (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
            print(f"{stage.name} {stage_epoch}/{stage.max_epochs} loss={loss:.4f} val_cer={cer:.4f} safe={safe}")
            if stage_epoch >= stage.min_epochs and stale >= stage.patience:
                break
        # The next stage starts from the averaged weights of the best safe epoch.
        model.load_state_dict({**start, **(chosen or {})})
        ema.reset(model)
        if chosen is not None:
            accepted, accepted_cer = path, best_cer
    return accepted


def main() -> None:
    parser = argparse.ArgumentParser(description="Train NAT-HTR on IAM lines.")
    parser.add_argument("--output", default="runs/nat_htr")
    args = parser.parse_args()
    model_cfg, data_cfg, cfg = ModelConfig(), DataConfig(), TrainConfig()
    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)

    splits = load_iam(data_cfg.dataset_name)
    texts = splits["train"]["text"]
    vocab = CharVocab.from_texts(texts)
    bpe = BpeVocab.train(texts, args.output, data_cfg.bpe_vocab_size)
    collate = Collator(data_cfg, vocab, bpe, model_cfg.patch_size, model_cfg.row_bands)
    workers = {"num_workers": data_cfg.num_workers, "collate_fn": collate, "pin_memory": True}
    train_loader = DataLoader(
        LineDataset(splits["train"], augment=True), data_cfg.batch_size, shuffle=True, **workers
    )
    val_loader = DataLoader(LineDataset(splits["validation"]), data_cfg.eval_batch_size, **workers)

    model = NatHtr(model_cfg, len(vocab), len(bpe))
    if cfg.gradient_checkpointing:
        model.encoder.gradient_checkpointing_enable()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    best = train(model, train_loader, val_loader, vocab, data_cfg, cfg, args.output, device)
    print(f"best checkpoint: {best}")


if __name__ == "__main__":
    main()
