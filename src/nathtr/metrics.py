"""Character and word error rates."""

from __future__ import annotations

from collections.abc import Sequence


def edit_distance(a: Sequence, b: Sequence) -> int:
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        diagonal, row[0] = row[0], i
        for j, y in enumerate(b, 1):
            diagonal, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, diagonal + (x != y))
    return row[-1]


def line_cer(ref: str, pred: str) -> float:
    return edit_distance(ref, pred) / max(len(ref), 1)


def error_rates(refs: Sequence[str], preds: Sequence[str]) -> dict[str, float]:
    """Corpus-level rates: total edits divided by total reference length."""
    if len(refs) != len(preds):
        raise ValueError("refs and preds must have the same length")
    char_edits = sum(edit_distance(r, p) for r, p in zip(refs, preds))
    word_edits = sum(edit_distance(r.split(), p.split()) for r, p in zip(refs, preds))
    return {
        "cer": char_edits / max(sum(len(r) for r in refs), 1),
        "wer": word_edits / max(sum(len(r.split()) for r in refs), 1),
    }
