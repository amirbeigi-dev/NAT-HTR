import pytest
import torch

from nathtr.metrics import edit_distance, error_rates
from nathtr.text import CharVocab, ctc_collapse, greedy_decode, normalize_text


def test_collapse_keeps_repeats_separated_by_blank():
    assert ctc_collapse([0, 1, 1, 0, 1, 2, 2, 0]) == [1, 1, 2]


def test_vocab_round_trip_and_unknown_characters(vocab):
    assert vocab.decode(vocab.encode("the cat")) == "the cat"
    assert vocab.decode(vocab.encode("the @cat")) == "the cat"


def test_vocab_reserves_blank():
    with pytest.raises(ValueError):
        CharVocab({"a": 0})


def test_greedy_decode_ignores_padding():
    vocab = CharVocab({"a": 1, "b": 2})
    logits = torch.nn.functional.one_hot(torch.tensor([[1, 0, 1, 2, 2]]), 3).float()
    assert greedy_decode(logits, torch.tensor([3]), vocab) == ["aa"]
    assert greedy_decode(logits, torch.tensor([5]), vocab) == ["aab"]


def test_normalize_text():
    assert normalize_text("  a\t b\n") == "a b"


@pytest.mark.parametrize("a,b,expected", [("", "", 0), ("abc", "", 3), ("kitten", "sitting", 3), ("ab", "ba", 2)])
def test_edit_distance(a, b, expected):
    assert edit_distance(a, b) == expected


def test_error_rates_are_weighted_by_length():
    rates = error_rates(["abcd efgh", "x"], ["abcd efgh", "y"])
    assert rates["cer"] == pytest.approx(1 / 10)
    assert rates["wer"] == pytest.approx(1 / 3)
    with pytest.raises(ValueError):
        error_rates(["a"], [])
