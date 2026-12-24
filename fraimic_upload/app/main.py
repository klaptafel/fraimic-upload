"""Fraimic Upload: a single-page app to upload a photo straight from your
own phone/device to a Fraimic e-ink frame, no Home Assistant media-source
detour needed.

Talks to the frame directly over the local network (its own discovery,
not Home Assistant's) -- see ../../../ha-fraimic's own README for the
integration this is a companion to, not a replacement of.

Supports more than one frame: each has its own name, settings, and staged
photo (see config_store.py), with exactly one "active" at a time -- the
one the photo picker/preview/send below operate on.
"""
from __future__ import annotations

import asyncio
import base64
import contextlib
import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import aiohttp
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import FileResponse, JSONResponse

from . import activity_log, config_store, discovery, frame_api
from .const import (
    ACTIVITY_LOG_DISPLAY_LIMIT,
    DEFAULT_BRIGHTNESS,
    DEFAULT_CONTRAST,
    DEFAULT_DEVICE_ORIENTATION,
    DEFAULT_DITHER,
    DEFAULT_FIT,
    DEFAULT_SATURATION,
    RESEND_GUARD_POLL_INTERVAL,
)
from .frame_types import FrameType, device_key_from_info, frame_type_for_size
from .image_converter import convert_image

_LOGGER = logging.getLogger(__name__)
_STATIC_DIR = Path(__file__).parent / "static"

_UNREACHABLE_MESSAGE = (
    "The frame never woke up after several minutes of trying. "
    "Tap its bottom-right corner to wake it up, then try again."
)


@asynccontextmanager
async def _lifespan(app: FastAPI):
    app.state.session = aiohttp.ClientSession()
    # The photo currently staged for preview/send, per frame id -- kept in
    # memory for speed, but backed by config_store's own persisted copy
    # (see /api/send's own success path, the only place that writes it),
    # so a restart (e.g. installing an update) doesn't silently discard
    # the last photo actually on the frame and force a re-upload just to
    # see it again. A newly chosen photo that was never successfully
    # sent is NOT in that persisted copy, on purpose -- after a restart
    # this always reflects what the frame actually shows, never an
    # abandoned draft. No session/multi-user handling beyond that: this
    # app assumes one person driving it at a time, matching its own
    # "eenvoud is key" brief -- just possibly several frames.
    app.state.staged_photos = {
        f["id"]: photo
        for f in config_store.list_frames()
        if (photo := config_store.load_staged_photo(f["id"])) is not None
    }
    # In-memory only, per frame id -- whether /api/send is currently
    # waiting on an unreachable (likely sleeping) frame, for the
    # frontend's own send-overlay to poll via /api/send_progress. Cleared
    # the moment that send call ends (success or failure), so a frame
    # with nothing in flight simply has no entry.
    app.state.send_progress = {}
    # The task currently running /api/send's own upload_waiting_for_frame
    # call, per frame id -- /api/send_cancel cancels it directly. Also
    # in-memory only; a cancel only makes sense against a send that's
    # still running in this same process.
    app.state.send_tasks = {}
    app.state.resend_guard_task = asyncio.create_task(_resend_guard_loop(app))
    try:
        yield
    finally:
        app.state.resend_guard_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await app.state.resend_guard_task
        await app.state.session.close()


async def _convert_staged(
    staged_photo: bytes,
    frame_type: FrameType,
    fit: str,
    dither: str,
    orientation: str,
    brightness: float,
    contrast: float,
    saturation: float,
) -> tuple[bytes, bytes]:
    """Runs convert_image on the already-staged source bytes -- shared by
    /api/preview (which only needs the resulting PNG) and /api/send (which
    also needs the .bin to actually upload), so changing fit/dither/
    orientation/brightness/contrast/saturation never requires re-sending
    the original photo."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(
        None,
        lambda: convert_image(
            staged_photo,
            fit=fit,
            device_orientation=orientation,
            dither=dither,
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
            width=frame_type.width,
            height=frame_type.height,
            byte_layout=frame_type.byte_layout,
        ),
    )


async def _resend_guard_tick(app: FastAPI) -> None:
    """For every known frame: if reachable right now and its own
    next_refresh has moved on since this app last confirmed the display
    shows what was sent, re-sends the staged photo once to correct it.

    The frame wakes and redraws on its own internal schedule
    (display.next_refresh), completely independent of whatever this app
    last pushed to it -- with no active cloud album of its own, it goes
    black at that point even though the last real send is still perfectly
    valid. Ported from ha-fraimic's own resend_guard.py, which found
    (direct user feedback, 2026-08-07) that trying to predict and time
    this exactly doesn't work: the frame sleeps too often to reliably
    catch, and a fixed timer fires regardless of whether anything needs
    correcting. Reactive instead: piggybacks on this same periodic check,
    only acts when a poll happens to succeed and something actually
    changed.

    Unlike ha-fraimic, no separate copy of the last-sent bytes is kept --
    this app already persists the raw staged photo and the exact settings
    used, so reconverting reproduces the same bytes deterministically.
    """
    session: aiohttp.ClientSession = app.state.session
    for frame in config_store.list_frames():
        staged_photo = app.state.staged_photos.get(frame["id"])
        if staged_photo is None:
            continue  # nothing has ever been sent to this frame -- nothing to resend

        try:
            info = await frame_api.get_info(session, frame["host"])
        except (aiohttp.ClientError, TimeoutError, frame_api.FrameError):
            activity_log.record_reachability(frame["id"], online=False)
            continue  # asleep/unreachable, as normal -- this tick just skips it
        activity_log.record_reachability(frame["id"], online=True)

        next_refresh = (info.get("display") or {}).get("next_refresh")
        if not next_refresh or next_refresh == frame.get("synced_as_of_next_refresh"):
            continue

        _LOGGER.debug(
            "Resend guard: %s's next_refresh changed (%s -> %s) -- resending",
            frame["host"], frame.get("synced_as_of_next_refresh"), next_refresh,
        )
        frame_type = frame_type_for_size(frame["panel_size"])
        try:
            bin_data, _ = await _convert_staged(
                staged_photo,
                frame_type,
                frame["fit"],
                frame["dither"],
                frame["orientation"],
                frame.get("brightness", DEFAULT_BRIGHTNESS),
                frame.get("contrast", DEFAULT_CONTRAST),
                frame.get("saturation", DEFAULT_SATURATION),
            )
            await frame_api.upload_waiting_for_frame(session, frame["host"], bin_data)
        except Exception:  # noqa: BLE001
            _LOGGER.debug("Resend guard: resend to %s failed", frame["host"], exc_info=True)
            activity_log.add(frame["id"], "auto_resend_failed", "Automatic resend failed.")
            continue
        config_store.mark_synced(frame["id"], next_refresh)
        activity_log.add(frame["id"], "auto_resend", "Automatically resent after the frame's own scheduled refresh.")


async def _resend_guard_loop(app: FastAPI) -> None:
    while True:
        await asyncio.sleep(RESEND_GUARD_POLL_INTERVAL)
        try:
            await _resend_guard_tick(app)
        except Exception:  # noqa: BLE001
            _LOGGER.exception("Resend guard tick failed")


def _build_snapshot(info: dict[str, Any], battery: dict[str, Any]) -> config_store.DeviceSnapshot:
    wifi = info.get("wifi") or {}
    display = info.get("display") or {}
    return {
        "battery_percent": battery.get("percent"),
        "battery_voltage_mv": battery.get("voltage_mv"),
        "charging": battery.get("charging"),
        "wifi_rssi": wifi.get("rssi"),
        "wifi_ip": wifi.get("ip"),
        "next_refresh": display.get("next_refresh"),
        "fetched_at": datetime.now(UTC).isoformat(),
    }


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
    frames = config_store.list_frames()
    if not frames:
        return {"configured": False}

    active = config_store.get_active_frame()
    if active is None:
        # Shouldn't normally happen (every add_frame call sets an active
        # id if none existed), but fall back to an arbitrary frame rather
        # than erroring if storage ever ends up in that state.
        active = frames[0]
        config_store.set_active_frame_id(active["id"])

    frame_type = frame_type_for_size(active["panel_size"])
    return {
        "configured": True,
        # Every known frame, for the tab bar -- just enough to render it
        # and let the person pick one, not its full detail.
        "frames": [{"id": f["id"], "name": f["name"], "panel_size": f["panel_size"]} for f in frames],
        "active_frame_id": active["id"],
        "host": active["host"],
        "panel_size": active["panel_size"],
        # The panel's native buffer shape -- lets the page draw a
        # correctly-proportioned frame mockup (even before any photo is
        # staged) instead of a generic rectangle.
        "width": frame_type.width,
        "height": frame_type.height,
        # The staged photo is server-side, shared by whoever opens this
        # page (no per-browser/session state) -- lets a fresh page load
        # (a different browser, a reload, re-opening the ingress panel)
        # re-show the preview of whatever's already staged for this
        # frame, instead of looking empty until a new photo is chosen.
        "has_staged_photo": active["id"] in app.state.staged_photos,
        "fit": active["fit"],
        "dither": active["dither"],
        "orientation": active["orientation"],
        # .get(), not bare indexing: a frame added before these sliders
        # existed won't have them in its stored record yet.
        "brightness": active.get("brightness", DEFAULT_BRIGHTNESS),
        "contrast": active.get("contrast", DEFAULT_CONTRAST),
        "saturation": active.get("saturation", DEFAULT_SATURATION),
        # Whatever device telemetry was last successfully fetched for
        # THIS frame (see /api/refresh_frame_info) -- read from disk
        # only, no network call here, so a page load never blocks on
        # reaching a possibly sleeping frame just to render its status.
        "device_snapshot": active["device_snapshot"],
        # Last-known reachability (see activity_log.record_reachability) --
        # drives the frame mockup's own status LED. None means never
        # checked yet, treated the same as "offline" by the frontend (the
        # LED just stays hidden either way).
        "online": active.get("last_known_online"),
    }


@app.post("/api/refresh_frame_info")
async def refresh_frame_info() -> dict[str, Any]:
    """Best-effort live refresh of the active frame's battery/wifi
    telemetry. Tries once; on any failure (frame asleep/unreachable, as
    is normal), falls back to whatever was last successfully fetched, so
    the page always has something to show, just possibly old -- the
    frontend is responsible for showing its age."""
    active = config_store.get_active_frame()
    if active is None:
        return {"ok": False, "device_snapshot": None}

    session: aiohttp.ClientSession = app.state.session
    try:
        info, battery = await asyncio.gather(
            frame_api.get_info(session, active["host"]),
            frame_api.get_battery(session, active["host"]),
        )
    except (aiohttp.ClientError, TimeoutError, frame_api.FrameError):
        activity_log.record_reachability(active["id"], online=False)
        return {"ok": False, "device_snapshot": active["device_snapshot"]}

    activity_log.record_reachability(active["id"], online=True)
    snapshot = _build_snapshot(info, battery)
    config_store.save_device_snapshot(active["id"], snapshot)
    return {"ok": True, "device_snapshot": snapshot}


@app.get("/api/activity_log")
async def get_activity_log() -> dict[str, Any]:
    active = config_store.get_active_frame()
    if active is None:
        return {"entries": []}
    return {"entries": activity_log.list_for_frame(active["id"], limit=ACTIVITY_LOG_DISPLAY_LIMIT)}


@app.post("/api/discover")
async def discover() -> dict[str, Any]:
    """Probes the local /24 for Fraimic frames, excluding ones already
    added -- this is specifically for finding a *new* frame to add, not
    for re-confirming one that's already configured."""
    session: aiohttp.ClientSession = app.state.session
    found = await discovery.scan_subnet(session)
    known_ids = {f["id"] for f in config_store.list_frames()}
    candidates = []
    for item in found:
        device_id = device_key_from_info(item["info"], item["ip"])
        if device_id in known_ids:
            continue
        candidates.append(
            {
                "host": item["ip"],
                "panel_size": (item["info"].get("info_page") or {}).get("panel_size"),
            }
        )
    return {"candidates": candidates}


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
    frame_id = device_key_from_info(info, normalized)
    is_new = config_store.get_frame(frame_id) is None
    frame = config_store.add_frame(frame_id, normalized, panel_size, name="New frame")
    config_store.set_active_frame_id(frame_id)
    return JSONResponse(
        {"ok": True, "frame_id": frame["id"], "panel_size": panel_size, "is_new": is_new}
    )


@app.post("/api/activate_frame")
async def activate_frame(frame_id: str = Form(...)) -> JSONResponse:
    if config_store.get_frame(frame_id) is None:
        return JSONResponse({"ok": False, "message": "Unknown frame."}, status_code=404)
    config_store.set_active_frame_id(frame_id)
    return JSONResponse({"ok": True})


@app.post("/api/rename_frame")
async def rename_frame(frame_id: str = Form(...), name: str = Form(...)) -> JSONResponse:
    if config_store.get_frame(frame_id) is None:
        return JSONResponse({"ok": False, "message": "Unknown frame."}, status_code=404)
    name = name.strip() or "Frame"
    config_store.rename_frame(frame_id, name)
    return JSONResponse({"ok": True, "name": name})


@app.post("/api/preview")
async def preview(
    file: UploadFile | None = File(None),
    fit: str = Form(DEFAULT_FIT),
    dither: str = Form(DEFAULT_DITHER),
    orientation: str = Form(DEFAULT_DEVICE_ORIENTATION),
    brightness: float = Form(DEFAULT_BRIGHTNESS),
    contrast: float = Form(DEFAULT_CONTRAST),
    saturation: float = Form(DEFAULT_SATURATION),
) -> JSONResponse:
    """Converts and returns a preview PNG, without sending anything to the
    frame. `file` is only given the first time (or when choosing a new
    photo); every later call (just switching dither/fit/orientation/the
    enhancement sliders) omits it and reuses the already-staged photo for
    the active frame.

    Only kept in memory here, not yet persisted to disk -- see /api/send's
    own success path for why: this is still just a candidate, not
    confirmed to be what the frame actually shows."""
    active = config_store.get_active_frame()
    if active is None:
        return JSONResponse(
            {"ok": False, "message": "No frame configured yet -- scan the network first."},
            status_code=400,
        )

    if file is not None:
        raw_bytes = await file.read()
        app.state.staged_photos[active["id"]] = raw_bytes
    staged_photo = app.state.staged_photos.get(active["id"])
    if staged_photo is None:
        return JSONResponse({"ok": False, "message": "Choose a photo first."}, status_code=400)

    frame_type = frame_type_for_size(active["panel_size"])
    try:
        _, preview_png = await _convert_staged(
            staged_photo, frame_type, fit, dither, orientation, brightness, contrast, saturation
        )
    except Exception:  # noqa: BLE001
        _LOGGER.exception("Could not convert staged photo")
        return JSONResponse(
            {"ok": False, "message": "Could not read this as an image."}, status_code=400
        )

    config_store.save_conversion_settings(
        active["id"], fit, dither, orientation, brightness, contrast, saturation
    )
    return JSONResponse(
        {"ok": True, "preview_png_base64": base64.b64encode(preview_png).decode("ascii")}
    )


@app.post("/api/send")
async def send(
    fit: str = Form(DEFAULT_FIT),
    dither: str = Form(DEFAULT_DITHER),
    orientation: str = Form(DEFAULT_DEVICE_ORIENTATION),
    brightness: float = Form(DEFAULT_BRIGHTNESS),
    contrast: float = Form(DEFAULT_CONTRAST),
    saturation: float = Form(DEFAULT_SATURATION),
) -> JSONResponse:
    """Re-converts the active frame's already-staged photo with the
    current fit/dither/orientation/enhancement sliders and sends it to
    the frame -- no file upload needed here, /api/preview already staged
    it.

    If the frame happens to be asleep right now, this call itself waits
    it out (retrying every 30s for up to 10 minutes, via
    frame_api.upload_waiting_for_frame) rather than failing immediately
    and requiring the page to be re-triggered by hand once it wakes --
    the frontend's own send-overlay stays up for however long that
    takes, with a /api/send_cancel to call off that wait early."""
    active = config_store.get_active_frame()
    if active is None:
        return JSONResponse(
            {"ok": False, "message": "No frame configured yet -- scan the network first."},
            status_code=400,
        )

    staged_photo = app.state.staged_photos.get(active["id"])
    if staged_photo is None:
        return JSONResponse({"ok": False, "message": "Choose a photo first."}, status_code=400)

    frame_type = frame_type_for_size(active["panel_size"])
    try:
        bin_data, preview_png = await _convert_staged(
            staged_photo, frame_type, fit, dither, orientation, brightness, contrast, saturation
        )
    except Exception:  # noqa: BLE001
        _LOGGER.exception("Could not convert staged photo")
        return JSONResponse(
            {"ok": False, "message": "Could not read this as an image."}, status_code=400
        )

    # Logged as its own entry, separate from the "sent"/"send_failed"
    # outcome below -- so Activity shows the attempt itself, not only
    # whatever it eventually resolved to.
    activity_log.add(active["id"], "sending", "Sending to frame...")
    app.state.send_progress[active["id"]] = {"phase": "sending"}

    def _mark_waiting() -> None:
        app.state.send_progress[active["id"]] = {"phase": "waking"}

    # A real task, not a bare await -- /api/send_cancel needs something
    # it can call .cancel() on from a separate request while this one is
    # still in its up-to-10-minute wait, to actually stop the retrying
    # (not just stop this response from being read, which alone wouldn't
    # free the frame's send up for a fresh attempt with new settings).
    session: aiohttp.ClientSession = app.state.session
    task = asyncio.ensure_future(
        frame_api.upload_waiting_for_frame(session, active["host"], bin_data, on_waiting=_mark_waiting)
    )
    app.state.send_tasks[active["id"]] = task
    try:
        await task
    except asyncio.CancelledError:
        activity_log.add(active["id"], "send_cancelled", "Cancelled.")
        return JSONResponse({"ok": False, "cancelled": True, "message": "Cancelled."})
    except frame_api.FrameError as err:
        # The frame answered (with an error), so it's awake -- only the
        # ClientError/TimeoutError case below means genuinely unreachable.
        activity_log.record_reachability(active["id"], online=True)
        activity_log.add(active["id"], "send_failed", str(err))
        return JSONResponse({"ok": False, "online": True, "message": str(err)}, status_code=502)
    except (aiohttp.ClientError, TimeoutError):
        activity_log.record_reachability(active["id"], online=False)
        activity_log.add(active["id"], "send_failed", _UNREACHABLE_MESSAGE)
        return JSONResponse({"ok": False, "online": False, "message": _UNREACHABLE_MESSAGE}, status_code=502)
    finally:
        # Only removes this call's own task -- a newer /api/send call for
        # the same frame (shouldn't normally overlap, but just in case)
        # may have already replaced it in the dict by the time this runs.
        if app.state.send_tasks.get(active["id"]) is task:
            app.state.send_tasks.pop(active["id"], None)
        app.state.send_progress.pop(active["id"], None)

    config_store.save_conversion_settings(
        active["id"], fit, dither, orientation, brightness, contrast, saturation
    )
    # Persisted only now, not the moment a photo was chosen: a choice
    # that was never actually sent (never pressed Send, it failed, it
    # got cancelled) has no business surviving a restart and being shown
    # again later as if it were what the frame currently displays --
    # that's confusing in exactly the way this app most wants to avoid
    # (looking broken when it's actually just showing stale intent).
    config_store.save_staged_photo(active["id"], staged_photo)
    # Records the frame's own next_refresh as of this confirmed-successful
    # send (the last value this app happens to know, not a fresh fetch --
    # same economy ha-fraimic's own resend guard uses), so the resend
    # guard can tell a stale display apart from one it already knows is
    # correct. Uses whatever's already in device_snapshot rather than
    # calling frame_api.get_info again here, keeping a manual send fast.
    snapshot = active["device_snapshot"]
    config_store.mark_synced(active["id"], snapshot["next_refresh"] if snapshot else None)
    activity_log.record_reachability(active["id"], online=True)
    activity_log.add(active["id"], "sent", "Sent to frame.")
    return JSONResponse(
        {
            "ok": True,
            "online": True,
            "preview_png_base64": base64.b64encode(preview_png).decode("ascii"),
        }
    )


@app.get("/api/send_progress")
async def send_progress() -> dict[str, Any]:
    """Polled by the frontend's send-overlay (only while its own
    /api/send request is still in flight) to tell "still trying to reach
    the frame" apart from "the frame is unreachable and we're now
    waiting out its own wake cycle" -- /api/send's single blocking
    response can't carry that mid-flight on its own."""
    active = config_store.get_active_frame()
    if active is None:
        return {"phase": None}
    return app.state.send_progress.get(active["id"], {"phase": None})


@app.post("/api/send_cancel")
async def send_cancel() -> dict[str, Any]:
    """Cancels the active frame's in-flight /api/send, if there is one --
    lets someone back out of the up-to-10-minute wake-wait instead of
    being stuck looking at the send-overlay with no way out. Cancelling
    the task (not just abandoning the response client-side) actually
    stops the retrying, so the frame is immediately free for a fresh
    attempt with different settings rather than still being quietly
    retried in the background."""
    active = config_store.get_active_frame()
    if active is None:
        return {"ok": False}
    task = app.state.send_tasks.get(active["id"])
    if task is not None:
        task.cancel()
    return {"ok": task is not None}
