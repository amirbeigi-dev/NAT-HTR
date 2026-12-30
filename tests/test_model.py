from dataclasses import asdict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from conftest import tiny_encoder

from nathtr import checkpoint
from nathtr.benchmark import compare
from nathtr.data import LineDataset
from nathtr.demo import app
from nathtr.evaluate import evaluate, measure_speed
from nathtr.model import EXITS, ViTCtcBaseline
from nathtr.predict import predict


@pytest.fixture
def batch(rows, collate):
    data = LineDataset(rows)
    return collate([data[i] for i in range(4)])


def test_every_exit_has_the_expected_shape(model, batch, vocab):
    out = model.eval()(batch.pixel_values, batch.image_widths)
    for key in EXITS.values():
        assert out[key].shape == (4, 48, len(vocab))
    assert out["input_lengths"].tolist() == [18, 24, 30, 36]


def test_correction_branch_is_off_at_alpha_zero(model, batch):
    model.eval()
    off = model(batch.pixel_values, batch.image_widths, 0.0)
    on = model(batch.pixel_values, batch.image_widths, 1.0)
    assert torch.equal(off["ctc_logits"], off["base_logits"])
    assert not torch.equal(on["ctc_logits"], on["base_logits"])


def test_oracle_is_never_worse_than_an_exit(model, batch, vocab):
    result = evaluate(model, [batch], vocab, "cpu")
    assert result["lines"] == 4
    assert all(result["oracle"]["cer"] <= result[name]["cer"] for name in EXITS)


def test_checkpoint_loads_averaged_weights(model, vocab, data_cfg, tmp_path):
    ema = checkpoint.Ema(model, 0.9)
    ema.shadow["q1_head.bias"].fill_(7.0)
    checkpoint.save(tmp_path / "m.pt", model, ema, vocab, data_cfg)
    loaded, loaded_vocab, loaded_cfg = checkpoint.load(tmp_path / "m.pt", encoder=tiny_encoder())
    assert torch.all(loaded.q1_head.bias == 7.0)
    assert torch.equal(loaded.q2_head.weight, model.q2_head.weight)
    assert loaded_vocab.char_to_id == vocab.char_to_id
    assert loaded_cfg == data_cfg


def test_original_notebook_checkpoint_loads(model, vocab, data_cfg, tmp_path):
    """Older encoder names, and NumPy numbers in the training history."""
    old_names = {}
    for name, value in model.state_dict().items():
        if name.startswith("encoder."):
            for old, new in reversed(checkpoint.ENCODER_RENAMES):
                name = name.replace(new, old)
        old_names[name] = value
    path = tmp_path / "notebook.pt"
    history = [{"cer": np.float64(0.5), "loss": np.float32(1)}]
    torch.save(
        {"model": old_names, "ema": {}, "history": history, "char_to_id": vocab.char_to_id,
         "config": {**asdict(model.cfg), **asdict(data_cfg), "epochs": 120}},
        path,
    )
    loaded, _, _ = checkpoint.load(path, encoder=tiny_encoder())
    for name, value in model.state_dict().items():
        assert torch.equal(loaded.state_dict()[name], value), name


def test_exported_weights_give_nearly_the_same_output(model, batch, vocab, data_cfg, tmp_path):
    checkpoint.export(model, vocab, data_cfg, tmp_path / "small.pt")
    loaded, loaded_vocab, cfg = checkpoint.load(tmp_path / "small.pt", encoder=tiny_encoder())
    assert next(loaded.parameters()).dtype == torch.float32
    assert loaded_vocab.char_to_id == vocab.char_to_id and cfg == data_cfg
    expected = model.eval()(batch.pixel_values, batch.image_widths)["ctc_logits"]
    actual = loaded(batch.pixel_values, batch.image_widths)["ctc_logits"]
    assert torch.allclose(actual, expected, atol=0.01)


def test_demo_reads_an_image_and_accepts_none(model, vocab, data_cfg, rows):
    read = app(model.eval(), vocab, data_cfg)
    assert read(None) == ("", "")
    text, note = read(rows[0]["image"].convert("RGBA"))
    assert isinstance(text, str) and note.endswith("ms")


def test_demo_compares_two_readers(model, vocab, data_cfg, rows):
    read = app(model.eval(), vocab, data_cfg, other=lambda image: "the cat")
    assert read(None) == ("", "", "", "")
    assert read(rows[0]["image"])[2] == "the cat"


def test_ema_context_restores_live_weights(model):
    ema = checkpoint.Ema(model, 0.9)
    ema.shadow["q1_head.bias"].fill_(7.0)
    before = model.q1_head.bias.detach().clone()
    with ema.applied(model):
        assert torch.all(model.q1_head.bias == 7.0)
    assert torch.equal(model.q1_head.bias, before)


def test_predict_returns_one_string_per_image(model, vocab, data_cfg, rows):
    texts = predict(model.eval(), vocab, data_cfg, [r["image"] for r in rows])
    assert len(texts) == 4 and all(isinstance(t, str) for t in texts)


def test_speed_needs_measured_batches(batch):
    assert measure_speed(lambda b: None, [batch] * 3, "cpu", warmup=1)["images"] == 8
    with pytest.raises(ValueError):
        measure_speed(lambda b: None, [batch], "cpu", warmup=1)


def test_baseline_shape():
    out = ViTCtcBaseline(9, encoder=tiny_encoder())(torch.zeros(2, 3, 32, 32))
    assert out["logits"].shape == (2, 4, 9)


def test_benchmark_times_the_same_lines_with_cache_off_and_on(model, vocab, rows, data_cfg):
    calls = []

    class FakeTrocr(torch.nn.Module):
        def generate(self, pixels, use_cache, **_):
            calls.append((tuple(pixels.shape), use_cache))
            return torch.zeros(len(pixels), 3, dtype=torch.long)

    class FakeProcessor:
        def __call__(self, images, return_tensors):
            return SimpleNamespace(pixel_values=torch.zeros(len(images), 3, 8, 8))

        def batch_decode(self, ids, skip_special_tokens):
            return [""] * len(ids)

    result = compare(model, vocab, FakeTrocr(), FakeProcessor(), rows, data_cfg, "cpu", batches=1, warmup=1)
    assert calls == [((2, 3, 8, 8), False)] * 2 + [((2, 3, 8, 8), True)] * 2
    assert result["speedup_cache_on"] == pytest.approx(result["trocr_cache_on"] / result["nat_htr"])
