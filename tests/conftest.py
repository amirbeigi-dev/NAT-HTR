import pytest
import torch
from PIL import Image, ImageDraw
from transformers import ViTConfig, ViTModel

from nathtr.config import DataConfig, ModelConfig
from nathtr.data import Collator
from nathtr.model import NatHtr
from nathtr.text import BpeVocab, CharVocab

TEXTS = ["the cat sat", "a small dog ran", "red hat", "ten men met"]


def tiny_encoder():
    return ViTModel(
        ViTConfig(hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32,
                  image_size=32, patch_size=16)
    )


@pytest.fixture
def rows():
    out = []
    for i, text in enumerate(TEXTS):
        image = Image.new("RGB", (90 + 30 * i, 32), "white")
        ImageDraw.Draw(image).text((4, 8), text, fill="black")
        out.append({"image": image, "text": text})
    return out


@pytest.fixture
def model_cfg():
    return ModelConfig(d_model=16, width_blocks=3, temporal_layers=1, nhead=2, d_ff=32, local_stem_channels=8)


@pytest.fixture
def data_cfg():
    return DataConfig(img_h=32, width_reference_h=32, width_buckets=(128, 256), batch_size=2, eval_batch_size=2)


@pytest.fixture
def vocab():
    return CharVocab.from_texts(TEXTS)


@pytest.fixture
def bpe(tmp_path):
    return BpeVocab.train(TEXTS * 5, tmp_path / "bpe", 30)


@pytest.fixture
def collate(data_cfg, vocab, bpe):
    return Collator(data_cfg, vocab, bpe)


@pytest.fixture
def model(model_cfg, vocab, bpe):
    torch.manual_seed(0)
    return NatHtr(model_cfg, len(vocab), len(bpe), encoder=tiny_encoder())
