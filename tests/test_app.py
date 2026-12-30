import io

import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from nathtr.app.reading import NatReader, TrocrReader, align, place, prepare
from nathtr.app.server import create_app
from nathtr.predict import predict
from nathtr.text import CharVocab, greedy_decode


def steps(vocab, *best):
    """Logits whose highest value at each step is the given character. None is the blank."""
    logits = torch.zeros(len(best), len(vocab))
    for step, char in enumerate(best):
        logits[step, vocab.char_to_id[char] if char else 0] = 4.0
    return logits


def png(image):
    out = io.BytesIO()
    image.save(out, "PNG")
    return out.getvalue()


def test_align_finds_letters_and_their_places():
    vocab = CharVocab.from_texts(["to l"])
    out = align(steps(vocab, None, "t", "t", "o", None, "o", None, "l"), vocab)
    assert out["text"] == "tool"
    assert [round(c["x"] * 8 - 0.5) for c in out["chars"]] == [1, 3, 5, 7]
    assert len(out["trace"]) == 8 and out["trace"][1] > 0.8 > out["trace"][0]


def test_align_lists_other_candidates_and_blank_as_empty():
    vocab = CharVocab.from_texts(["ao"])
    logits = torch.tensor([[1.0, 2.0, 1.5]])
    char = align(logits, vocab)["chars"][0]
    assert char["c"] == "a" and [c for c, _ in char["others"]] == ["o", ""]
    assert char["p"] + sum(p for _, p in char["others"]) == pytest.approx(1, abs=1e-3)


def test_align_agrees_with_greedy_decode():
    vocab = CharVocab.from_texts(["ab c"])
    logits = 5 * torch.randn(200, 30, len(vocab), generator=torch.Generator().manual_seed(0))
    texts = greedy_decode(logits, torch.full((200,), 30), vocab)
    assert [align(row, vocab)["text"] for row in logits] == texts


def test_reader_gives_the_same_text_as_predict(model, vocab, data_cfg, rows):
    image = rows[2]["image"]
    out = NatReader(model, vocab, data_cfg)(image)
    assert out["text"] == predict(model, vocab, data_cfg, [image])[0]
    assert out["ms"] > 0


def test_prepare_puts_transparent_images_on_white():
    image = Image.new("RGBA", (400, 200), (0, 0, 0, 0))
    image.paste((0, 0, 0, 255), (180, 90, 220, 110))
    out, _ = prepare(image)
    assert out.getpixel((0, 0)) == (255, 255, 255)
    assert out.getpixel((out.width // 2, out.height // 2)) == (0, 0, 0)


def test_prepare_cuts_empty_margins_from_an_uneven_photo():
    image = Image.linear_gradient("L").resize((800, 300)).point(lambda v: 150 + v // 3)  # a shaded page
    for x in range(200, 600, 40):
        image.paste(40, (x, 130, x + 8, 170))
    out, (left, right) = prepare(image)
    assert 190 <= left * 800 <= 200 and 568 <= right * 800 <= 580
    assert out.height < 60


def test_prepare_keeps_a_blank_page_whole():
    out, span = prepare(Image.new("L", (300, 60), "white"))
    assert out.size == (300, 60) and span == (0, 1)


def test_place_moves_letters_back_to_the_full_image():
    out = place({"text": "a", "chars": [{"c": "a", "x": 0.5}], "trace": [1.0] * 50}, (0.2, 0.7))
    assert out["chars"][0]["x"] == pytest.approx(0.45)
    assert len(out["trace"]) == 100 and out["trace"].index(1.0) == 20


def test_trocr_reader_times_each_piece():
    class Processor:
        def __call__(self, images, return_tensors):
            return type("Inputs", (), {"pixel_values": torch.zeros(1)})

        def batch_decode(self, ids, skip_special_tokens):
            return ["".join({7: "the", 8: " cat"}.get(i, "") for i in ids[0])]

    class Trocr:
        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, pixels, streamer, use_cache, **_):
            assert use_cache
            for token in ([2], [7], [8], [2]):
                streamer.put(torch.tensor(token))
            streamer.end()

    out = TrocrReader(Trocr(), Processor())(None)
    assert out["text"] == "the cat" and [p for p, _ in out["pieces"]] == ["the", " cat"]
    assert out["pieces"][0][1] <= out["pieces"][1][1] <= out["ms"] + 0.1


@pytest.fixture
def client(model, vocab, data_cfg):
    other = lambda image: {"text": "the cat", "pieces": [["the cat", 1.0]], "ms": 2.0}
    return TestClient(create_app(NatReader(model, vocab, data_cfg), other))


def test_server_reads_an_image(client, rows):
    assert client.get("/api/info").json() == {"device": "cpu", "compare": True}
    out = client.post("/api/read", content=png(rows[0]["image"])).json()
    assert set(out) == {"text", "chars", "trace", "ms", "trocr"}
    assert client.get("/").status_code == 200


@pytest.mark.parametrize(
    ("data", "status"),
    [(b"", 415), (b"not an image", 415), (png(Image.new("L", (300, 40)))[:60], 415),
     (png(Image.new("L", (300, 4))), 422), (png(Image.new("1", (10_000, 6_000))), 413), (b"x" * 15_000_001, 413)],
)
def test_server_explains_bad_files(client, data, status):
    response = client.post("/api/read", content=data)
    assert response.status_code == status and response.json()["detail"].endswith(".")
