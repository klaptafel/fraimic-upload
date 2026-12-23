"""Fraimic Upload: a single-page app to upload a photo straight from your
own phone/device to a Fraimic e-ink frame, no Home Assistant media-source
detour needed.

Talks to the frame directly over the local network (its own discovery,
not Home Assistant's) -- see ../../../ha-fraimic's own README for the
integration this is a companion to, not a replacement of.
"""
from __future__ import annotations

import asyncio
import base64
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import aiohttp
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from . import config_store, discovery, frame_api
from .const import DEFAULT_DEVICE_ORIENTATION, DEFAULT_DITHER, DEFAULT_FIT
from .frame_types import frame_type_for_size
from .image_converter import convert_image

_LOGGER = logging.getLogger(__name__)
_STATIC_DIR = Path(__file__).parent / "static"


@asynccontextmanager
async def _lifespan(app: FastAPI):
    app.state.session = aiohttp.ClientSession()
    try:
        yield
    finally:
        await app.state.session.close()


app = FastAPI(lifespan=_lifespan)


@app.get("/")
async def index() -> FileResponse:
    return FileResponse(_STATIC_DIR / "index.html")


@app.get("/icon.png")
async def icon() -> FileResponse:
    return FileResponse(_STATIC_DIR / "icon.png")


@app.get("/manifest.json")
async def manifest() -> FileResponse:
    return FileResponse(_STATIC_DIR / "manifest.json", media_type="application/manifest+json")


@app.get("/api/status")
async def status() -> dict[str, Any]:
    config = config_store.load_config()
    if config is None:
        return {"configured": False}
    return {"configured": True, "host": config["host"], "panel_size": config["panel_size"]}


@app.post("/api/discover")
async def discover() -> dict[str, Any]:
    session: aiohttp.ClientSession = app.state.session
    found = await discovery.scan_subnet(session)
    return {
        "candidates": [
            {
                "host": item["ip"],
                "panel_size": (item["info"].get("info_page") or {}).get("panel_size"),
            }
            for item in found
        ]
    }


@app.post("/api/configure")
async def configure(host: str = Form(...)) -> JSONResponse:
    session: aiohttp.ClientSession = app.state.session
    normalized = frame_api.normalize_host(host)
    info = await discovery.probe_frame(session, normalized)
    if info is None:
        return JSONResponse(
            {"ok": False, "message": "Could not reach a Fraimic frame at that address."},
            status_code=400,
        )
    panel_size = (info.get("info_page") or {}).get("panel_size")
    config_store.save_config({"host": normalized, "panel_size": panel_size})
    return JSONResponse({"ok": True, "host": normalized, "panel_size": panel_size})


@app.post("/api/upload")
async def upload(
    file: UploadFile = File(...),
    fit: str = Form(DEFAULT_FIT),
    dither: str = Form(DEFAULT_DITHER),
    orientation: str = Form(DEFAULT_DEVICE_ORIENTATION),
) -> JSONResponse:
    config = config_store.load_config()
    if config is None:
        return JSONResponse(
            {"ok": False, "message": "No frame configured yet -- scan the network first."},
            status_code=400,
        )

    raw_bytes = await file.read()
    frame_type = frame_type_for_size(config["panel_size"])

    loop = asyncio.get_running_loop()
    try:
        bin_data, preview_png = await loop.run_in_executor(
            None,
            lambda: convert_image(
                raw_bytes,
                fit=fit,
                device_orientation=orientation,
                dither=dither,
                width=frame_type.width,
                height=frame_type.height,
                byte_layout=frame_type.byte_layout,
            ),
        )
    except Exception:  # noqa: BLE001
        _LOGGER.exception("Could not convert uploaded image")
        return JSONResponse(
            {"ok": False, "message": "Could not read this as an image."}, status_code=400
        )

    session: aiohttp.ClientSession = app.state.session
    try:
        await frame_api.upload_image(session, config["host"], bin_data)
    except frame_api.FrameError as err:
        return JSONResponse({"ok": False, "message": str(err)}, status_code=502)
    except (aiohttp.ClientError, TimeoutError):
        return JSONResponse(
            {"ok": False, "message": "Could not reach the frame. Is it asleep or disconnected?"},
            status_code=502,
        )

    return JSONResponse(
        {
            "ok": True,
            "preview_png_base64": base64.b64encode(preview_png).decode("ascii"),
        }
    )
