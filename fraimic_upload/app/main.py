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
from .frame_types import FrameType, frame_type_for_size
from .image_converter import convert_image

_LOGGER = logging.getLogger(__name__)
_STATIC_DIR = Path(__file__).parent / "static"

_UNREACHABLE_MESSAGE = (
    "Could not reach the frame. If it's asleep, tap it to wake it up, then try again."
)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    app.state.session = aiohttp.ClientSession()
    # The one photo currently staged for preview/send, kept in memory only
    # (not written to /data -- re-upload after a restart is an acceptable
    # tradeoff for not persisting someone's photo indefinitely). Single
    # slot, no session/multi-user handling: this app assumes one person,
    # one frame, one photo at a time, matching its own "eenvoud is key" brief.
    app.state.staged_photo = None
    try:
        yield
    finally:
        await app.state.session.close()


async def _convert_staged(
    staged_photo: bytes, frame_type: FrameType, fit: str, dither: str, orientation: str
) -> tuple[bytes, bytes]:
    """Runs convert_image on the already-staged source bytes -- shared by
    /api/preview (which only needs the resulting PNG) and /api/send (which
    also needs the .bin to actually upload), so changing fit/dither/
    orientation never requires re-sending the original photo."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None,
        lambda: convert_image(
            staged_photo,
            fit=fit,
            device_orientation=orientation,
            dither=dither,
            width=frame_type.width,
            height=frame_type.height,
            byte_layout=frame_type.byte_layout,
        ),
    )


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
    return {
        "configured": True,
        "host": config["host"],
        "panel_size": config["panel_size"],
        # The staged photo is server-side, shared by whoever opens this
        # page (no per-browser/session state) -- lets a fresh page load
        # (a different browser, a reload, re-opening the ingress panel)
        # re-show the preview of whatever's already staged, instead of
        # looking empty until a new photo is chosen.
        "has_staged_photo": app.state.staged_photo is not None,
    }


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


@app.post("/api/preview")
async def preview(
    file: UploadFile | None = File(None),
    fit: str = Form(DEFAULT_FIT),
    dither: str = Form(DEFAULT_DITHER),
    orientation: str = Form(DEFAULT_DEVICE_ORIENTATION),
) -> JSONResponse:
    """Converts and returns a preview PNG, without sending anything to the
    frame. `file` is only given the first time (or when choosing a new
    photo); every later call (just switching dither/fit/orientation)
    omits it and reuses the already-staged photo from app.state."""
    if file is not None:
        app.state.staged_photo = await file.read()
    if app.state.staged_photo is None:
        return JSONResponse({"ok": False, "message": "Choose a photo first."}, status_code=400)

    config = config_store.load_config()
    if config is None:
        return JSONResponse(
            {"ok": False, "message": "No frame configured yet -- scan the network first."},
            status_code=400,
        )
    frame_type = frame_type_for_size(config["panel_size"])

    try:
        _, preview_png = await _convert_staged(app.state.staged_photo, frame_type, fit, dither, orientation)
    except Exception:  # noqa: BLE001
        _LOGGER.exception("Could not convert staged photo")
        return JSONResponse(
            {"ok": False, "message": "Could not read this as an image."}, status_code=400
        )

    return JSONResponse(
        {"ok": True, "preview_png_base64": base64.b64encode(preview_png).decode("ascii")}
    )


@app.post("/api/send")
async def send(
    fit: str = Form(DEFAULT_FIT),
    dither: str = Form(DEFAULT_DITHER),
    orientation: str = Form(DEFAULT_DEVICE_ORIENTATION),
) -> JSONResponse:
    """Re-converts the already-staged photo with the current fit/dither/
    orientation and sends it to the frame -- no file upload needed here,
    /api/preview already staged it."""
    if app.state.staged_photo is None:
        return JSONResponse({"ok": False, "message": "Choose a photo first."}, status_code=400)

    config = config_store.load_config()
    if config is None:
        return JSONResponse(
            {"ok": False, "message": "No frame configured yet -- scan the network first."},
            status_code=400,
        )
    frame_type = frame_type_for_size(config["panel_size"])

    try:
        bin_data, preview_png = await _convert_staged(
            app.state.staged_photo, frame_type, fit, dither, orientation
        )
    except Exception:  # noqa: BLE001
        _LOGGER.exception("Could not convert staged photo")
        return JSONResponse(
            {"ok": False, "message": "Could not read this as an image."}, status_code=400
        )

    session: aiohttp.ClientSession = app.state.session
    try:
        await frame_api.upload_image(session, config["host"], bin_data)
    except frame_api.FrameError as err:
        return JSONResponse({"ok": False, "message": str(err)}, status_code=502)
    except (aiohttp.ClientError, TimeoutError):
        return JSONResponse({"ok": False, "message": _UNREACHABLE_MESSAGE}, status_code=502)

    return JSONResponse(
        {
            "ok": True,
            "preview_png_base64": base64.b64encode(preview_png).decode("ascii"),
        }
    )
