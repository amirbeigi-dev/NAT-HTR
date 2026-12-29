"""Text normalisation, vocabularies and CTC decoding."""

from __future__ import annotations

import re
from collections.abc import Iterable
from pathlib import Path

import torch

BLANK = 0


def normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text)).strip()


class CharVocab:
    """Characters mapped to 1..N. Index 0 is the CTC blank."""

    def __init__(self, char_to_id: dict[str, int]):
        self.char_to_id = {c: int(i) for c, i in char_to_id.items()}
        self.id_to_char = {i: c for c, i in self.char_to_id.items()}
        if BLANK in self.id_to_char:
            raise ValueError("index 0 is reserved for the CTC blank")

    @classmethod
    def from_texts(cls, texts: Iterable[str]) -> CharVocab:
        chars = sorted(set("".join(normalize_text(t) for t in texts)))
        return cls({c: i + 1 for i, c in enumerate(chars)})

    def __len__(self) -> int:
        return len(self.char_to_id) + 1

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        """Encode text. Characters missing from the vocabulary are dropped."""
        return [self.char_to_id[c] for c in normalize_text(text) if c in self.char_to_id][:max_len]

    def decode(self, ids: Iterable[int]) -> str:
        return "".join(self.id_to_char.get(int(i), "") for i in ids)


class BpeVocab:
    """SentencePiece units shifted by one so index 0 can be the CTC blank."""

    def __init__(self, model_path: str | Path):
        import sentencepiece as spm

        self.model_path = str(model_path)
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(self.model_path)

    @classmethod
    def train(cls, texts: Iterable[str], directory: str | Path, vocab_size: int) -> BpeVocab:
        import sentencepiece as spm

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        corpus = directory / "bpe_corpus.txt"
        corpus.write_text("".join(normalize_text(t) + "\n" for t in texts), encoding="utf-8")
        prefix = directory / "bpe"
        spm.SentencePieceTrainer.Train(
            input=str(corpus),
            model_prefix=str(prefix),
            vocab_size=vocab_size,
            model_type="bpe",
            character_coverage=1.0,
            bos_id=-1,
            eos_id=-1,
            pad_id=-1,
            unk_id=0,
            hard_vocab_limit=False,
        )
        return cls(f"{prefix}.model")

    def __len__(self) -> int:
        return self.sp.get_piece_size() + 1

    def encode(self, text: str, max_len: int | None = None) -> list[int]:
        return [int(i) + 1 for i in self.sp.encode(normalize_text(text), out_type=int)][:max_len]


def ctc_collapse(ids: Iterable[int], blank: int = BLANK) -> list[int]:
    out, previous = [], None
    for i in ids:
        i = int(i)
        if i != blank and i != previous:
            out.append(i)
        previous = i
    return out


def greedy_decode(logits: torch.Tensor, lengths: torch.Tensor, vocab: CharVocab) -> list[str]:
    """Decode a (batch, time, vocab) tensor in one pass."""
    ids = logits.argmax(dim=-1).cpu()
    return [
        normalize_text(vocab.decode(ctc_collapse(row[: int(n)].tolist())))
        for row, n in zip(ids, lengths.cpu())
    ]
