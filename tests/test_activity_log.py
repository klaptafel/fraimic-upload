from __future__ import annotations

import pytest

from fraimic_upload.app import activity_log, config_store
from fraimic_upload.app.const import ACTIVITY_LOG_MAX_ENTRIES


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAIMIC_UPLOAD_DATA_DIR", str(tmp_path))


def test_list_for_frame_is_newest_first_and_scoped_to_its_own_frame():
    activity_log.add("frame-a", "sent", "first")
    activity_log.add("frame-b", "sent", "other frame's entry")
    activity_log.add("frame-a", "sent", "second")

    entries = activity_log.list_for_frame("frame-a", limit=50)
    assert [e["message"] for e in entries] == ["second", "first"]


def test_list_for_frame_respects_limit():
    for i in range(5):
        activity_log.add("frame-a", "sent", str(i))

    entries = activity_log.list_for_frame("frame-a", limit=2)
    assert [e["message"] for e in entries] == ["4", "3"]


def test_log_is_capped_at_max_entries():
    for i in range(ACTIVITY_LOG_MAX_ENTRIES + 10):
        activity_log.add("frame-a", "sent", str(i))

    entries = activity_log.list_for_frame("frame-a", limit=ACTIVITY_LOG_MAX_ENTRIES + 10)
    assert len(entries) == ACTIVITY_LOG_MAX_ENTRIES
    # The oldest ones (0..9) fell off, not the newest.
    assert entries[-1]["message"] == "10"


def test_record_reachability_does_not_log_the_first_ever_check():
    """No prior known state yet -- nothing to have transitioned away
    from, so this must stay silent (just records the state)."""
    config_store.add_frame("frame-a", "http://1.2.3.4", "13.3", "Frame")
    activity_log.record_reachability("frame-a", online=False)
    assert activity_log.list_for_frame("frame-a", limit=10) == []
    assert config_store.get_online_state("frame-a") is False


def test_record_reachability_logs_only_on_an_actual_flip():
    config_store.add_frame("frame-a", "http://1.2.3.4", "13.3", "Frame")
    activity_log.record_reachability("frame-a", online=True)  # first ever check: silent

    activity_log.record_reachability("frame-a", online=True)  # unchanged: still silent
    assert activity_log.list_for_frame("frame-a", limit=10) == []

    activity_log.record_reachability("frame-a", online=False)  # flipped: logs once
    entries = activity_log.list_for_frame("frame-a", limit=10)
    assert len(entries) == 1
    assert entries[0]["kind"] == "offline"

    activity_log.record_reachability("frame-a", online=False)  # still offline: no repeat
    assert len(activity_log.list_for_frame("frame-a", limit=10)) == 1

    activity_log.record_reachability("frame-a", online=True)  # flipped back: logs again
    entries = activity_log.list_for_frame("frame-a", limit=10)
    assert len(entries) == 2
    assert entries[0]["kind"] == "online"
