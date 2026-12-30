"""A web page that reads a photo or scan of one handwritten line.

Usage: python -m nathtr.demo weights.pt [--compare]
"""

from __future__ import annotations

import argparse
import time

import torch
from PIL import Image, ImageOps

from . import checkpoint
from .predict import predict

NOTE = (
    "Upload or photograph **one line** of English handwriting, cropped close to the text, dark ink on light paper. "
    "The model learned from scanned lines in the IAM database, so photos and other styles may work less well."
)


def prepare(image: Image.Image) -> Image.Image:
    """Turn a phone photo upright and stretch its contrast, closer to the scans used in training."""
    return ImageOps.autocontrast(ImageOps.exif_transpose(image).convert("L"), cutoff=1).convert("RGB")


def trocr_reader(name: str, device):
    from transformers import TrOCRProcessor, VisionEncoderDecoderModel

    processor = TrOCRProcessor.from_pretrained(name)
    trocr = VisionEncoderDecoderModel.from_pretrained(name).to(device).eval()

    @torch.inference_mode()
    def read(image: Image.Image) -> str:
        pixels = processor(images=image, return_tensors="pt").pixel_values.to(device)
        # The published settings switch the cache off, which would make TrOCR look slower than it is.
        ids = trocr.generate(pixels, max_new_tokens=128, num_beams=1, use_cache=True)
        return processor.batch_decode(ids, skip_special_tokens=True)[0]

    return read


def app(model, vocab, cfg, device="cpu", other=None):
    """The function behind the page: text and time for each model."""
    readers = [lambda image: predict(model, vocab, cfg, [image], device)[0]] + ([other] if other else [])

    def read(image: Image.Image | None) -> tuple[str, ...]:
        if image is None:
            return ("", "") * len(readers)
        image, results = prepare(image), []
        for reader in readers:
            start = time.perf_counter()
            text = reader(image)  # returns a string, so the GPU has finished
            results += [text, f"{1000 * (time.perf_counter() - start):.0f} ms"]
        return tuple(results)

    return read


def main() -> None:
    parser = argparse.ArgumentParser(description="Try NAT-HTR in the browser.")
    parser.add_argument("checkpoint")
    parser.add_argument("--compare", action="store_true", help="show TrOCR next to NAT-HTR")
    parser.add_argument("--share", action="store_true", help="also open a temporary public link")
    args = parser.parse_args()

    import gradio as gr

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, vocab, cfg = checkpoint.load(args.checkpoint)
    model.to(device)
    other = trocr_reader(model.cfg.trocr_name, device) if args.compare else None
    read = app(model, vocab, cfg, device, other)
    read(Image.new("RGB", (400, 50), "white"))  # the first call is slow, so make it before anyone waits

    with gr.Blocks(title="NAT-HTR") as page:
        gr.Markdown(f"# NAT-HTR\n{NOTE}")
        image = gr.Image(type="pil", label="Handwritten line", height=220)
        button = gr.Button("Read", variant="primary")
        outputs = []
        for name in ["NAT-HTR"] + (["TrOCR"] if args.compare else []):
            with gr.Row():
                outputs += [gr.Textbox(label=name, scale=5), gr.Textbox(label="Time", scale=1)]
        button.click(read, image, outputs)
    page.launch(share=args.share)


if __name__ == "__main__":
    main()
