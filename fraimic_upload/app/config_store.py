"""Persists every configured frame (each with its own name, host, panel
size, conversion settings, and last-known telemetry) across container
restarts, as a small JSON file in the add-on's own /data directory (the
standard HA add-on persistent-storage mount).

Multiple frames are supported, each keyed by a stable id (its hardware
device_key, or the host address as a fallback -- see
frame_types.device_key_from_info). Exactly one is "active" at a time:
that's the one the main screen's photo picker/preview/send all operate
on. Each frame's own conversion settings and telemetry travel with it,
not shared globally, since switching frames is meant to feel like
switching to a genuinely separate device, not just changing an address.

Deliberately not a Supervisor add-on "Option": those need a separate
config page and a restart to apply, whereas this app's web page is meant
to be the one and only place you ever configure anything.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import TypedDict

from .const import (
    DEFAULT_BRIGHTNESS,
    DEFAULT_CONTRAST,
    DEFAULT_DEVICE_ORIENTATION,
    DEFAULT_DITHER,
    DEFAULT_FIT,
    DEFAULT_SATURATION,
)


class DeviceSnapshot(TypedDict):
    """The last-known device telemetry, fetched live from the frame when
    reachable. Deliberately a small, fixed set -- the richer per-field HA
    integration has many more diagnostic entities, but this app only
    surfaces what's actually useful to glance at here (see
    main.py's /api/refresh_frame_info)."""

    battery_percent: float | None
    battery_voltage_mv: float | None
    charging: bool | None
    wifi_rssi: float | None
    wifi_ip: str | None
    next_refresh: str | None
    fetched_at: str


class FrameRecord(TypedDict):
    id: str
    name: str
    host: str
    panel_size: str | None
    fit: str
    dither: str
    orientation: str
    brightness: float
    contrast: float
    saturation: float
    device_snapshot: DeviceSnapshot | None
    # The frame's own display.next_refresh value as of the last time this
    # app successfully confirmed the display shows what was sent -- see
    # main.py's resend-guard loop, which re-sends once this stops
    # matching the frame's current next_refresh.
    synced_as_of_next_refresh: str | None
    # Whether the frame was reachable the last time anything checked
    # (the resend guard's own poll, or a manual "Frame details" refresh).
    # None means never checked yet -- see activity_log.record_reachability,
    # which only logs an online/offline entry on an actual change away
    # from a previously *known* state, never on this first unknown one.
    last_known_online: bool | None


def data_dir() -> Path:
    """Read the env var on every call, not once at import time, so tests
    (and anything else that sets it late) can override it reliably.
    Public: activity_log.py's own storage file lives in the same
    directory, so it reuses this instead of re-reading the env var
    itself."""
    return Path(os.environ.get("FRAIMIC_UPLOAD_DATA_DIR", "/data"))


def _config_path() -> Path:
    return data_dir() / "frame.json"


def _staged_photo_path(frame_id: str) -> Path:
    # frame_id is either a device_key or a host string -- neither is
    # guaranteed filesystem-safe, so this isn't just f"{frame_id}.bin".
    digest = hashlib.sha256(frame_id.encode()).hexdigest()
    return data_dir() / "staged_photos" / f"{digest}.bin"


def save_staged_photo(frame_id: str, raw_bytes: bytes) -> None:
    """Persists the frame's staged source photo (as uploaded, before any
    conversion) so it survives this app's own restarts -- without this,
    every update/restart silently discarded whatever was staged, forcing
    a re-upload each time, which especially hurt the back-and-forth of
    dialing in the enhancement sliders against real hardware."""
    path = _staged_photo_path(frame_id)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw_bytes)


def load_staged_photo(frame_id: str) -> bytes | None:
    try:
        return _staged_photo_path(frame_id).read_bytes()
    except FileNotFoundError:
        return None


def _raw_data() -> dict:
    try:
        raw = _config_path().read_text()
    except FileNotFoundError:
        return {}
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return {}
    return data if isinstance(data, dict) else {}


def _write(data: dict) -> None:
    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def list_frames() -> list[FrameRecord]:
    frames = _raw_data().get("frames") or {}
    return list(frames.values())


def get_frame(frame_id: str) -> FrameRecord | None:
    frames = _raw_data().get("frames") or {}
    return frames.get(frame_id)


def add_frame(frame_id: str, host: str, panel_size: str | None, name: str) -> FrameRecord:
    """Creates a new frame record with default conversion settings, or
    (if frame_id already exists -- the same physical frame re-added,
    e.g. after its IP changed) updates its host/panel_size in place while
    preserving its existing name/settings/telemetry."""
    data = _raw_data()
    frames = data.setdefault("frames", {})
    existing = frames.get(frame_id)
    record: FrameRecord = {
        "id": frame_id,
        "name": existing["name"] if existing else name,
        "host": host,
        "panel_size": panel_size,
        "fit": existing["fit"] if existing else DEFAULT_FIT,
        "dither": existing["dither"] if existing else DEFAULT_DITHER,
        "orientation": existing["orientation"] if existing else DEFAULT_DEVICE_ORIENTATION,
        # .get(), not bare indexing, for these three specifically -- a
        # frame added before this version's own record gained them would
        # otherwise KeyError the next time it's re-added/re-probed.
        "brightness": existing.get("brightness", DEFAULT_BRIGHTNESS) if existing else DEFAULT_BRIGHTNESS,
        "contrast": existing.get("contrast", DEFAULT_CONTRAST) if existing else DEFAULT_CONTRAST,
        "saturation": existing.get("saturation", DEFAULT_SATURATION) if existing else DEFAULT_SATURATION,
        "device_snapshot": existing["device_snapshot"] if existing else None,
        "synced_as_of_next_refresh": existing.get("synced_as_of_next_refresh") if existing else None,
        "last_known_online": existing.get("last_known_online") if existing else None,
    }
    frames[frame_id] = record
    data.setdefault("active_frame_id", frame_id)
    _write(data)
    return record


def rename_frame(frame_id: str, name: str) -> None:
    data = _raw_data()
    frames = data.get("frames") or {}
    if frame_id in frames:
        frames[frame_id]["name"] = name
        _write(data)


def save_conversion_settings(
    frame_id: str,
    fit: str,
    dither: str,
    orientation: str,
    brightness: float,
    contrast: float,
    saturation: float,
) -> None:
    data = _raw_data()
    frames = data.get("frames") or {}
    if frame_id in frames:
        frames[frame_id].update(
            fit=fit,
            dither=dither,
            orientation=orientation,
            brightness=brightness,
            contrast=contrast,
            saturation=saturation,
        )
        _write(data)


def save_device_snapshot(frame_id: str, snapshot: DeviceSnapshot) -> None:
    data = _raw_data()
    frames = data.get("frames") or {}
    if frame_id in frames:
        frames[frame_id]["device_snapshot"] = snapshot
        _write(data)


def mark_synced(frame_id: str, next_refresh: str | None) -> None:
    """Records that the frame's display was just confirmed to show
    whatever was just sent, as of this next_refresh value -- called only
    after a real, successful send (never a preview), so the resend guard
    can tell a stale display (next_refresh has since moved on) apart from
    one it already knows is correct."""
    data = _raw_data()
    frames = data.get("frames") or {}
    if frame_id in frames:
        frames[frame_id]["synced_as_of_next_refresh"] = next_refresh
        _write(data)


def get_online_state(frame_id: str) -> bool | None:
    frame = get_frame(frame_id)
    return frame.get("last_known_online") if frame else None


def set_online_state(frame_id: str, online: bool) -> None:
    data = _raw_data()
    frames = data.get("frames") or {}
    if frame_id in frames:
        frames[frame_id]["last_known_online"] = online
        _write(data)


def get_active_frame_id() -> str | None:
    return _raw_data().get("active_frame_id")


def set_active_frame_id(frame_id: str) -> None:
    data = _raw_data()
    if frame_id in (data.get("frames") or {}):
        data["active_frame_id"] = frame_id
        _write(data)


def get_active_frame() -> FrameRecord | None:
    frame_id = get_active_frame_id()
    return get_frame(frame_id) if frame_id else None
