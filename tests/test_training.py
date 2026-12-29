import dataclasses
import json

import pytest
import torch
from torch.utils.data import DataLoader

from nathtr.config import TrainConfig
from nathtr.data import LineDataset
from nathtr.stages import PRIVATE_HEADS, STAGES, prepare
from nathtr.train import make_optimizer, stage_loss, train


@pytest.fixture
def loader(rows, collate):
    return DataLoader(LineDataset(rows), batch_size=2, collate_fn=collate)


@pytest.mark.parametrize("name", ["local", "aux"])
def test_private_stages_change_only_their_heads(name, model, loader):
    stage = next(s for s in STAGES if s.name == name)
    prepare(model, stage, train_encoder=False)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    optimizer = make_optimizer(model, stage, TrainConfig())
    for batch in loader:
        out = model(batch.pixel_values, batch.image_widths)
        stage_loss(out, batch, stage, TrainConfig(), epoch=1).backward()
        optimizer.step()
    changed = {k for k, v in model.state_dict().items() if not torch.equal(v, before[k])}
    assert changed
    assert all(k.startswith(PRIVATE_HEADS[stage.mode]) for k in changed)


def test_full_stage_can_freeze_the_encoder(model):
    prepare(model, STAGES[0], train_encoder=False)
    assert not any(p.requires_grad for p in model.encoder.parameters())
    assert all(p.requires_grad for p in model.width_blocks.parameters())


def test_foundation_training_lowers_the_loss(model, loader):
    stage = dataclasses.replace(STAGES[0], lr_heads=3e-3)
    model.cfg.feature_span_mask_p = 0.0
    prepare(model, stage, train_encoder=False)
    optimizer = make_optimizer(model, stage, TrainConfig())
    losses = []
    for _ in range(150):
        for batch in loader:
            loss = stage_loss(model(batch.pixel_values, batch.image_widths), batch, stage, TrainConfig(), 1)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    assert sum(losses[-4:]) < 0.5 * sum(losses[:4])


def test_all_stages_run_and_respect_the_guard(model, loader, vocab, data_cfg, tmp_path):
    stages = [dataclasses.replace(s, max_epochs=2, min_epochs=1) for s in STAGES]
    path = train(model, loader, loader, vocab, data_cfg, TrainConfig(freeze_encoder_epochs=1), tmp_path,
                 "cpu", stages)
    history = json.loads((tmp_path / "history.json").read_text())
    assert {h["stage"] for h in history} == {s.name for s in STAGES}
    assert not any(h["accepted"] and not h["safe"] for h in history)
    assert path is not None and path.exists()


def test_rejected_stage_restores_the_previous_weights(model, loader, vocab, data_cfg, tmp_path, monkeypatch):
    cers = iter([0.10, 0.90])

    def fake_evaluate(*args, **kwargs):
        cer = next(cers)
        return {k: {"cer": cer, "wer": cer} for k in ("q1", "final")}

    monkeypatch.setattr("nathtr.train.evaluate", fake_evaluate)
    stages = [dataclasses.replace(s, max_epochs=1) for s in (STAGES[0], STAGES[3])]
    path = train(model, loader, loader, vocab, data_cfg, TrainConfig(), tmp_path, "cpu", stages)
    assert path.name == "foundation.pt"
    saved = torch.load(path, weights_only=True)["ema"]
    assert all(torch.equal(model.state_dict()[k], v) for k, v in saved.items())
