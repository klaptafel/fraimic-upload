"""Persists the one configured frame (host + last-known panel size) across
container restarts, as a small JSON file in the add-on's own /data
directory (the standard HA add-on persistent-storage mount).

Deliberately not a Supervisor add-on "Option": those need a separate
config page and a restart to apply, whereas this app's web page is meant
to be the one and only place you ever configure anything.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import TypedDict


class FrameConfig(TypedDict):
    host: str
    panel_size: str | None


def _config_path() -> Path:
    """Read the env var on every call, not once at import time, so tests
    (and anything else that sets it late) can override it reliably."""
    return Path(os.environ.get("FRAIMIC_UPLOAD_DATA_DIR", "/data")) / "frame.json"


def load_config() -> FrameConfig | None:
    try:
        raw = _config_path().read_text()
    except FileNotFoundError:
        return None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict) or "host" not in data:
        return None
    return {"host": data["host"], "panel_size": data.get("panel_size")}


def save_config(config: FrameConfig) -> None:
    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config))
