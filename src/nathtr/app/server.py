"""The web server behind the page. Images are read in memory and never saved."""

from __future__ import annotations

import io
import threading
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from PIL import Image, UnidentifiedImageError
from starlette.concurrency import run_in_threadpool

from .reading import place, prepare

STATIC = Path(__file__).parent / "static"
MAX_BYTES = 15_000_000
MAX_PIXELS = 50_000_000


def open_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        if image.width * image.height > MAX_PIXELS:
            raise HTTPException(413, "This image has too many pixels. Crop it to one line and try again.")
        image.load()
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise HTTPException(415, "This file could not be opened as an image. Try a JPG or PNG.") from None
    if min(image.size) < 8:
        raise HTTPException(422, "This image is too small to read.")
    return image


def create_app(reader, compare=None, device: str = "cpu") -> FastAPI:
    app = FastAPI(title="NAT-HTR", docs_url=None, redoc_url=None, openapi_url=None)
    lock = threading.Lock()  # one line at a time, so the times stay honest

    def read(data: bytes) -> dict:
        image, span = prepare(open_image(data))
        with lock:
            result = place(reader(image), span)
            if compare:
                result["trocr"] = compare(image)
        return result

    @app.get("/api/info")
    def info() -> dict:
        return {"device": device, "compare": compare is not None}

    @app.post("/api/read")
    async def read_line(request: Request) -> dict:
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > MAX_BYTES:
                raise HTTPException(413, "This file is over 15 MB. Crop it to one line and try again.")
        return await run_in_threadpool(read, bytes(data))

    app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app
