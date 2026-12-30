"""Usage: python -m nathtr.app weights.pt [--compare]"""

from __future__ import annotations

import argparse

import torch
from PIL import Image

from .. import checkpoint
from .reading import NatReader, TrocrReader
from .server import create_app


def main() -> None:
    parser = argparse.ArgumentParser(prog="python -m nathtr.app", description="Read handwriting in the browser.")
    parser.add_argument("checkpoint")
    parser.add_argument("--compare", action="store_true", help="also run TrOCR (downloads about 1.3 GB once)")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    import uvicorn

    cuda = torch.cuda.is_available()
    device = "cuda" if cuda else "cpu"
    model, vocab, cfg = checkpoint.load(args.checkpoint)
    reader = NatReader(model, vocab, cfg, device)
    other = TrocrReader.from_pretrained(model.cfg.trocr_name, device) if args.compare else None
    for warm in filter(None, (reader, other)):  # the first call is slow, so make it before anyone waits
        warm(Image.new("RGB", (800, 100), "white"))
    app = create_app(reader, other, torch.cuda.get_device_name() if cuda else "CPU")
    print(f"Open http://{args.host}:{args.port}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
