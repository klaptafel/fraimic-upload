"""A small persisted activity log: what got sent to a frame, whether it
succeeded, the resend guard's own automatic re-sends, and online/offline
transitions. Shown in the UI's "Activity" dialog (see main.py's
/api/activity_log and index.html), entirely separate from Python's own
logging module -- this is for the person using the app, not for
debugging it.

One shared file across every frame (entries are tagged with their own
frame_id and filtered on read), capped at ACTIVITY_LOG_MAX_ENTRIES total
so it can't grow forever.
"""
from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Literal, TypedDict

from . import config_store
from .const import ACTIVITY_LOG_MAX_ENTRIES

EventKind = Literal[
    "sending",
    "sent",
    "send_failed",
    "send_cancelled",
    "auto_resend",
    "auto_resend_failed",
    "online",
    "offline",
]


class LogEntry(TypedDict):
    ts: str
    frame_id: str
    kind: EventKind
    message: str


def _log_path():
    return config_store.data_dir() / "activity_log.json"


def _read_all() -> list[LogEntry]:
    try:
        raw = _log_path().read_text()
    except FileNotFoundError:
        return []
    try:
        entries = json.loads(raw)
    except json.JSONDecodeError:
        return []
    return entries if isinstance(entries, list) else []


def _write_all(entries: list[LogEntry]) -> None:
    path = _log_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(entries))


def add(frame_id: str, kind: EventKind, message: str) -> None:
    entries = _read_all()
    entries.append({"ts": datetime.now(UTC).isoformat(), "frame_id": frame_id, "kind": kind, "message": message})
    # Oldest-first in storage, so this just drops from the front.
    if len(entries) > ACTIVITY_LOG_MAX_ENTRIES:
        entries = entries[-ACTIVITY_LOG_MAX_ENTRIES:]
    _write_all(entries)


def list_for_frame(frame_id: str, limit: int) -> list[LogEntry]:
    """Newest first -- the dialog has no use for the oldest end, only for
    "what just happened"."""
    matching = [e for e in _read_all() if e["frame_id"] == frame_id]
    return list(reversed(matching[-limit:]))


def record_reachability(frame_id: str, online: bool) -> None:
    """Logs an online/offline entry only on an actual flip away from a
    previously *known* state. A frame is unreachable most of the time by
    design (it sleeps between its own scheduled refreshes), so logging
    every poll that confirms "still offline" would just be noise -- see
    the brief this was built from. The first ever check for a frame
    (last_known_online still None) always sets the state silently,
    never logs: there's no prior state to have changed away from."""
    previous = config_store.get_online_state(frame_id)
    if previous is not None and previous != online:
        add(frame_id, "online" if online else "offline", "Frame came back online." if online else "Frame went offline.")
    config_store.set_online_state(frame_id, online)
