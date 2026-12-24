"""Smoke tests for main.py's FastAPI wiring -- not a replacement for the
focused unit tests in test_frame_api.py/test_image_converter.py/etc.,
just confirming the routes and request/response shapes work end-to-end.
"""
from __future__ import annotations

import asyncio
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fraimic_upload.app import activity_log, config_store
from fraimic_upload.app.main import _resend_guard_tick, app


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAIMIC_UPLOAD_DATA_DIR", str(tmp_path))


def _fake_photo_bytes(color=(10, 20, 30)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), color).save(buf, format="JPEG")
    return buf.getvalue()


def _configure_fake_frame(client, monkeypatch, host="1.2.3.4", device_key=None):
    """Adds and activates a frame at `host`, returning /api/configure's
    response data (includes the new frame's id)."""
    info = {"info_page": {"panel_size": "13.3"}}
    if device_key:
        info["device"] = {"device_key": device_key}

    async def fake_probe_frame(session, probed_host):
        return info

    monkeypatch.setattr("fraimic_upload.app.main.discovery.probe_frame", fake_probe_frame)
    res = client.post("/api/configure", data={"host": host})
    assert res.status_code == 200
    return res.json()


def test_status_when_unconfigured():
    with TestClient(app) as client:
        res = client.get("/api/status")
    assert res.status_code == 200
    assert res.json() == {"configured": False}


def test_icon_and_manifest_are_served():
    with TestClient(app) as client:
        icon_res = client.get("/icon.png")
        manifest_res = client.get("/manifest.json")
    assert icon_res.status_code == 200
    assert icon_res.headers["content-type"] == "image/png"
    assert manifest_res.status_code == 200
    assert manifest_res.json()["icons"][0]["src"] == "icon.png"


def test_configure_then_status_reflects_it(monkeypatch):
    with TestClient(app) as client:
        configured = _configure_fake_frame(client, monkeypatch)
        assert configured["is_new"] is True
        frame_id = configured["frame_id"]

        res = client.get("/api/status")
        assert res.json() == {
            "configured": True,
            "frames": [{"id": frame_id, "name": "New frame", "panel_size": "13.3"}],
            "active_frame_id": frame_id,
            "host": "http://1.2.3.4",
            "panel_size": "13.3",
            "width": 1200,
            "height": 1600,
            "has_staged_photo": False,
            "fit": "fill",
            "dither": "atkinson",
            "orientation": "portrait",
            "brightness": 1.5,
            "contrast": 1.0,
            "saturation": 1.0,
            "device_snapshot": None,
            "online": None,
        }


def test_configure_rejects_unreachable_host(monkeypatch):
    async def fake_probe_frame(session, host):
        return None

    monkeypatch.setattr("fraimic_upload.app.main.discovery.probe_frame", fake_probe_frame)

    with TestClient(app) as client:
        res = client.post("/api/configure", data={"host": "1.2.3.4"})
    assert res.status_code == 400
    assert config_store.list_frames() == []


def test_configure_same_frame_again_is_not_new(monkeypatch):
    """Re-adding the same physical frame (same device_key) must not spawn
    a duplicate entry or re-trigger the "name it" flow."""
    with TestClient(app) as client:
        first = _configure_fake_frame(client, monkeypatch, host="1.2.3.4", device_key="abc123")
        again = _configure_fake_frame(client, monkeypatch, host="1.2.3.4", device_key="abc123")
    assert again["is_new"] is False
    assert again["frame_id"] == first["frame_id"]
    assert len(config_store.list_frames()) == 1


def test_adding_a_second_frame_keeps_the_first(monkeypatch):
    with TestClient(app) as client:
        first = _configure_fake_frame(client, monkeypatch, host="1.2.3.4", device_key="frame-a")
        second = _configure_fake_frame(client, monkeypatch, host="5.6.7.8", device_key="frame-b")

        status = client.get("/api/status").json()
        assert {f["id"] for f in status["frames"]} == {first["frame_id"], second["frame_id"]}
        # Configuring the second frame makes it the active one.
        assert status["active_frame_id"] == second["frame_id"]


def test_activate_frame_switches_which_one_is_active(monkeypatch):
    with TestClient(app) as client:
        first = _configure_fake_frame(client, monkeypatch, host="1.2.3.4", device_key="frame-a")
        _configure_fake_frame(client, monkeypatch, host="5.6.7.8", device_key="frame-b")

        res = client.post("/api/activate_frame", data={"frame_id": first["frame_id"]})
        assert res.status_code == 200

        status = client.get("/api/status").json()
        assert status["active_frame_id"] == first["frame_id"]
        assert status["host"] == "http://1.2.3.4"


def test_activate_unknown_frame_returns_404(monkeypatch):
    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        res = client.post("/api/activate_frame", data={"frame_id": "does-not-exist"})
    assert res.status_code == 404


def test_rename_frame(monkeypatch):
    with TestClient(app) as client:
        configured = _configure_fake_frame(client, monkeypatch)
        res = client.post(
            "/api/rename_frame", data={"frame_id": configured["frame_id"], "name": "Living room"}
        )
        assert res.status_code == 200

        status = client.get("/api/status").json()
        assert status["frames"][0]["name"] == "Living room"


def test_discover_excludes_already_added_frames(monkeypatch):
    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch, host="1.2.3.4", device_key="frame-a")

        async def fake_scan_subnet(session):
            return [
                {"ip": "1.2.3.4", "info": {"device": {"device_key": "frame-a"}, "info_page": {"panel_size": "13.3"}}},
                {"ip": "9.9.9.9", "info": {"device": {"device_key": "frame-c"}, "info_page": {"panel_size": "31.5"}}},
            ]

        monkeypatch.setattr("fraimic_upload.app.main.discovery.scan_subnet", fake_scan_subnet)
        res = client.post("/api/discover")

    assert res.json() == {"candidates": [{"host": "9.9.9.9", "panel_size": "31.5"}]}


def test_refresh_frame_info_fetches_and_persists_snapshot(monkeypatch):
    async def fake_get_info(session, host, request_timeout=10):
        return {"wifi": {"rssi": -55, "ip": "1.2.3.4"}, "display": {"next_refresh": "2026-12-24T07:00:00"}}

    async def fake_get_battery(session, host, request_timeout=10):
        return {"percent": 82, "voltage_mv": 4100, "charging": False}

    monkeypatch.setattr("fraimic_upload.app.main.frame_api.get_info", fake_get_info)
    monkeypatch.setattr("fraimic_upload.app.main.frame_api.get_battery", fake_get_battery)

    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        res = client.post("/api/refresh_frame_info")
        assert res.status_code == 200
        data = res.json()
        assert data["ok"] is True
        snapshot = data["device_snapshot"]
        assert snapshot["battery_percent"] == 82
        assert snapshot["wifi_ip"] == "1.2.3.4"
        assert snapshot["fetched_at"]

        # Persisted -- a fresh status check reflects it without another
        # live fetch.
        status = client.get("/api/status").json()
        assert status["device_snapshot"] == snapshot


def test_refresh_frame_info_falls_back_to_last_known_on_failure(monkeypatch):
    async def fake_get_info_ok(session, host, request_timeout=10):
        return {"wifi": {"rssi": -60, "ip": "1.2.3.4"}, "display": {}}

    async def fake_get_battery_ok(session, host, request_timeout=10):
        return {"percent": 50}

    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        monkeypatch.setattr("fraimic_upload.app.main.frame_api.get_info", fake_get_info_ok)
        monkeypatch.setattr("fraimic_upload.app.main.frame_api.get_battery", fake_get_battery_ok)
        first = client.post("/api/refresh_frame_info").json()
        assert first["ok"] is True

        async def fake_get_info_fails(session, host, request_timeout=10):
            raise TimeoutError()

        monkeypatch.setattr("fraimic_upload.app.main.frame_api.get_info", fake_get_info_fails)
        second = client.post("/api/refresh_frame_info").json()

    assert second["ok"] is False
    assert second["device_snapshot"] == first["device_snapshot"]


def test_preview_without_configured_frame_returns_400():
    with TestClient(app) as client:
        res = client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
        )
    assert res.status_code == 400
    assert "scan" in res.json()["message"].lower()


def test_preview_without_a_photo_yet_returns_400(monkeypatch):
    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        res = client.post("/api/preview", data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"})
    assert res.status_code == 400
    assert "choose a photo" in res.json()["message"].lower()


def test_status_reflects_staged_photo_for_any_client(monkeypatch):
    """The staged photo is server-side state, not per-browser -- a status
    check from a "different browser" (just another request here, nothing
    client-specific sent) must see it too."""
    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        assert client.get("/api/status").json()["has_staged_photo"] is False

        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )

        assert client.get("/api/status").json()["has_staged_photo"] is True


def test_status_remembers_last_used_conversion_settings(monkeypatch):
    """A fresh status check (e.g. after reopening the page) must reflect
    whatever fit/dither/orientation were last actually used, not silently
    fall back to the hardcoded defaults."""
    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        status = client.get("/api/status").json()
        assert (status["fit"], status["dither"], status["orientation"]) == ("fill", "atkinson", "portrait")

        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fit", "dither": "none", "orientation": "landscape"},
        )

        status = client.get("/api/status").json()
        assert (status["fit"], status["dither"], status["orientation"]) == ("fit", "none", "landscape")


def test_status_remembers_last_used_enhancement_sliders(monkeypatch):
    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        status = client.get("/api/status").json()
        assert (status["brightness"], status["contrast"], status["saturation"]) == (1.5, 1.0, 1.0)

        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={
                "fit": "fill", "dither": "atkinson", "orientation": "portrait",
                "brightness": "0.9", "contrast": "1.3", "saturation": "0.8",
            },
        )

        status = client.get("/api/status").json()
        assert (status["brightness"], status["contrast"], status["saturation"]) == (0.9, 1.3, 0.8)


def test_status_defaults_enhancement_sliders_for_a_frame_added_before_they_existed(monkeypatch):
    """A frame record saved by an older version of this app has no
    brightness/contrast/saturation keys at all -- /api/status must not
    crash on it, just fall back to the neutral defaults."""
    with TestClient(app) as client:
        configured = _configure_fake_frame(client, monkeypatch)

    frame = config_store.get_frame(configured["frame_id"])
    del frame["brightness"], frame["contrast"], frame["saturation"]
    data = config_store._raw_data()
    data["frames"][configured["frame_id"]] = frame
    config_store._write(data)

    with TestClient(app) as client:
        status = client.get("/api/status").json()
    assert (status["brightness"], status["contrast"], status["saturation"]) == (1.5, 1.0, 1.0)


def test_each_frame_keeps_its_own_staged_photo(monkeypatch):
    with TestClient(app) as client:
        first = _configure_fake_frame(client, monkeypatch, host="1.2.3.4", device_key="frame-a")
        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )

        second = _configure_fake_frame(client, monkeypatch, host="5.6.7.8", device_key="frame-b")
        # The newly-active second frame has no staged photo of its own
        # yet, even though the first one does.
        assert client.get("/api/status").json()["has_staged_photo"] is False

        client.post("/api/activate_frame", data={"frame_id": first["frame_id"]})
        assert client.get("/api/status").json()["has_staged_photo"] is True

        client.post("/api/activate_frame", data={"frame_id": second["frame_id"]})
        assert client.get("/api/status").json()["has_staged_photo"] is False


def test_a_merely_previewed_photo_does_not_survive_a_restart(monkeypatch):
    """A photo that was only ever staged/previewed, never successfully
    sent, must NOT still be there after a restart (a fresh TestClient's
    own lifespan run, like a real container restart) -- otherwise
    reopening the app later would show a photo that was never actually
    sent, looking like it's what the frame currently displays when it
    isn't (confusing in exactly the way this app most wants to avoid)."""
    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )

    with TestClient(app) as client:
        status = client.get("/api/status").json()
    assert status["has_staged_photo"] is False


def test_a_successfully_sent_photo_survives_a_restart(monkeypatch):
    """The whole point of updating this add-on shouldn't silently discard
    the photo actually on the frame -- a fresh TestClient (its own
    lifespan run, like a real container restart) must still see it."""

    async def fake_upload_image(session, host, bin_data):
        return {}

    monkeypatch.setattr("fraimic_upload.app.main.frame_api.upload_image", fake_upload_image)

    with TestClient(app) as client:
        configured = _configure_fake_frame(client, monkeypatch)
        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )
        client.post("/api/send", data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"})

    with TestClient(app) as client:
        status = client.get("/api/status").json()
    assert status["active_frame_id"] == configured["frame_id"]
    assert status["has_staged_photo"] is True


def test_preview_stages_photo_and_returns_preview(monkeypatch):
    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        res = client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )
    assert res.status_code == 200
    data = res.json()
    assert data["ok"] is True
    assert data["preview_png_base64"]


def test_preview_without_file_reuses_already_staged_photo(monkeypatch):
    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        first = client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )
        assert first.status_code == 200

        # No file this time -- just a different dither option -- must
        # still succeed by reusing the one staged photo from above.
        second = client.post(
            "/api/preview", data={"fit": "fill", "dither": "none", "orientation": "portrait"}
        )
    assert second.status_code == 200
    assert second.json()["ok"] is True
    # Different dither option on the same source photo should (almost
    # certainly) produce a different preview.
    assert second.json()["preview_png_base64"] != first.json()["preview_png_base64"]


def test_send_without_a_photo_yet_returns_400(monkeypatch):
    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        res = client.post("/api/send", data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"})
    assert res.status_code == 400
    assert "choose a photo" in res.json()["message"].lower()


def test_send_uses_staged_photo_and_uploads_to_frame(monkeypatch):
    uploaded = {}

    async def fake_upload_image(session, host, bin_data):
        uploaded["host"] = host
        uploaded["bin_data"] = bin_data
        return {}

    monkeypatch.setattr("fraimic_upload.app.main.frame_api.upload_image", fake_upload_image)

    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )
        res = client.post("/api/send", data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"})

    assert res.status_code == 200
    assert res.json()["ok"] is True
    assert uploaded["host"] == "http://1.2.3.4"
    assert uploaded["bin_data"]


def test_uploading_a_new_photo_overwrites_the_staged_one(monkeypatch):
    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        first = client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )

        second = client.post(
            "/api/preview",
            files={"file": ("photo2.jpg", _fake_photo_bytes((200, 100, 50)), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )

    assert second.status_code == 200
    assert second.json()["preview_png_base64"] != first.json()["preview_png_base64"]


def test_send_marks_synced_using_the_last_known_next_refresh(monkeypatch):
    async def fake_upload_image(session, host, bin_data):
        return {}

    monkeypatch.setattr("fraimic_upload.app.main.frame_api.upload_image", fake_upload_image)

    with TestClient(app) as client:
        configured = _configure_fake_frame(client, monkeypatch)
        config_store.save_device_snapshot(
            configured["frame_id"],
            {
                "battery_percent": 80.0, "battery_voltage_mv": None, "charging": None,
                "wifi_rssi": None, "wifi_ip": None,
                "next_refresh": "2026-12-24T06:00:00+00:00", "fetched_at": "2026-12-23T12:00:00+00:00",
            },
        )
        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )
        client.post("/api/send", data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"})

    frame = config_store.get_frame(configured["frame_id"])
    assert frame["synced_as_of_next_refresh"] == "2026-12-24T06:00:00+00:00"


def test_send_marks_synced_as_none_without_a_device_snapshot_yet(monkeypatch):
    async def fake_upload_image(session, host, bin_data):
        return {}

    monkeypatch.setattr("fraimic_upload.app.main.frame_api.upload_image", fake_upload_image)

    with TestClient(app) as client:
        configured = _configure_fake_frame(client, monkeypatch)
        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )
        client.post("/api/send", data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"})

    frame = config_store.get_frame(configured["frame_id"])
    assert frame["synced_as_of_next_refresh"] is None


def test_activity_log_empty_without_a_configured_frame():
    with TestClient(app) as client:
        res = client.get("/api/activity_log")
    assert res.json() == {"entries": []}


def test_send_logs_a_sent_entry_on_success(monkeypatch):
    async def fake_upload_image(session, host, bin_data):
        return {}

    monkeypatch.setattr("fraimic_upload.app.main.frame_api.upload_image", fake_upload_image)

    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )
        client.post("/api/send", data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"})

        entries = client.get("/api/activity_log").json()["entries"]
    # Newest first: the "sending" attempt logged at the start of the call
    # is still there too, alongside the "sent" outcome.
    assert len(entries) == 2
    assert entries[0]["kind"] == "sent"
    assert entries[1]["kind"] == "sending"


def test_send_logs_a_failed_entry_on_frame_error(monkeypatch):
    from fraimic_upload.app import frame_api

    async def fake_upload_image(session, host, bin_data):
        raise frame_api.FrameError("the frame said no")

    monkeypatch.setattr("fraimic_upload.app.main.frame_api.upload_image", fake_upload_image)

    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )
        client.post("/api/send", data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"})

        entries = client.get("/api/activity_log").json()["entries"]
    assert len(entries) == 2
    assert entries[0]["kind"] == "send_failed"
    assert entries[0]["message"] == "the frame said no"
    assert entries[1]["kind"] == "sending"


def test_send_success_reports_online_and_persists_it(monkeypatch):
    async def fake_upload_image(session, host, bin_data):
        return {}

    monkeypatch.setattr("fraimic_upload.app.main.frame_api.upload_image", fake_upload_image)

    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )
        res = client.post("/api/send", data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"})
        assert res.json()["online"] is True

        status = client.get("/api/status").json()
    assert status["online"] is True


def test_send_frame_error_still_reports_online_true(monkeypatch):
    """The frame answered (just with an error), so it's awake -- only a
    genuine connection failure means unreachable."""
    from fraimic_upload.app import frame_api

    async def fake_upload_image(session, host, bin_data):
        raise frame_api.FrameError("the frame said no")

    monkeypatch.setattr("fraimic_upload.app.main.frame_api.upload_image", fake_upload_image)

    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )
        res = client.post("/api/send", data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"})
    assert res.json()["online"] is True


def test_send_unreachable_reports_online_false(monkeypatch):
    async def fake_upload_waiting_for_frame(session, host, bin_data, on_waiting=None):
        raise TimeoutError()

    monkeypatch.setattr(
        "fraimic_upload.app.main.frame_api.upload_waiting_for_frame", fake_upload_waiting_for_frame
    )

    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )
        res = client.post("/api/send", data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"})
        assert res.json()["online"] is False

        status = client.get("/api/status").json()
    assert status["online"] is False


def test_send_progress_is_none_without_a_configured_frame():
    with TestClient(app) as client:
        res = client.get("/api/send_progress")
    assert res.json() == {"phase": None}


def test_send_progress_is_cleared_again_once_send_finishes(monkeypatch):
    async def fake_upload_image(session, host, bin_data):
        return {}

    monkeypatch.setattr("fraimic_upload.app.main.frame_api.upload_image", fake_upload_image)

    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )
        client.post("/api/send", data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"})

        # upload_image resolved immediately (no retrying needed), so by
        # the time /api/send has returned there's nothing left to poll.
        res = client.get("/api/send_progress")
    assert res.json() == {"phase": None}


def test_send_progress_reports_waking_once_the_frame_proves_unreachable(monkeypatch):
    from fraimic_upload.app import main as main_module

    # /api/send's own response only arrives once upload_waiting_for_frame
    # is done retrying entirely -- by then send_progress has already been
    # cleared in /api/send's own finally. The only place to observe the
    # "waking" phase actually land is from inside on_waiting itself,
    # while that request is still in flight.
    seen: dict = {}

    async def fake_upload_waiting_for_frame(session, host, bin_data, on_waiting=None):
        if on_waiting is not None:
            on_waiting()
            seen.update(main_module.app.state.send_progress.get(configured["frame_id"], {}))
        raise TimeoutError()

    monkeypatch.setattr(
        "fraimic_upload.app.main.frame_api.upload_waiting_for_frame", fake_upload_waiting_for_frame
    )

    with TestClient(app) as client:
        configured = _configure_fake_frame(client, monkeypatch)
        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )
        client.post("/api/send", data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"})
    assert seen.get("phase") == "waking"


def test_send_cancel_without_anything_in_flight_reports_not_ok():
    with TestClient(app) as client:
        res = client.post("/api/send_cancel")
    assert res.json() == {"ok": False}


def test_send_cancel_stops_a_pending_send(monkeypatch):
    import threading

    started = threading.Event()

    async def fake_upload_waiting_for_frame(session, host, bin_data, on_waiting=None):
        started.set()
        await asyncio.sleep(10)  # would hang the test if cancel didn't actually work
        raise AssertionError("should have been cancelled before this ever resolves")

    monkeypatch.setattr(
        "fraimic_upload.app.main.frame_api.upload_waiting_for_frame", fake_upload_waiting_for_frame
    )

    with TestClient(app) as client:
        _configure_fake_frame(client, monkeypatch)
        client.post(
            "/api/preview",
            files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )

        result = {}

        def run_send():
            result["response"] = client.post(
                "/api/send", data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"}
            )

        thread = threading.Thread(target=run_send)
        thread.start()
        assert started.wait(timeout=5), "the fake upload never started"

        cancel_res = client.post("/api/send_cancel")
        thread.join(timeout=5)
        assert not thread.is_alive(), "cancelling /api/send never let the request finish"

        entries = client.get("/api/activity_log").json()["entries"]

    assert cancel_res.json() == {"ok": True}
    assert result["response"].json() == {"ok": False, "cancelled": True, "message": "Cancelled."}
    assert entries[0]["kind"] == "send_cancelled"


def test_activity_log_is_scoped_to_the_active_frame(monkeypatch):
    with TestClient(app) as client:
        first = _configure_fake_frame(client, monkeypatch, host="1.2.3.4", device_key="frame-a")
        activity_log.add(first["frame_id"], "sent", "frame a's own entry")

        second = _configure_fake_frame(client, monkeypatch, host="5.6.7.8", device_key="frame-b")
        activity_log.add(second["frame_id"], "sent", "frame b's own entry")

        # frame-b is active -- must not see frame-a's entry.
        entries = client.get("/api/activity_log").json()["entries"]
        assert [e["message"] for e in entries] == ["frame b's own entry"]

        client.post("/api/activate_frame", data={"frame_id": first["frame_id"]})
        entries = client.get("/api/activity_log").json()["entries"]
        assert [e["message"] for e in entries] == ["frame a's own entry"]


def test_refresh_frame_info_logs_only_the_offline_transition(monkeypatch):
    async def fake_get_info_ok(session, host, request_timeout=10):
        return {"wifi": {}, "display": {}}

    async def fake_get_battery_ok(session, host, request_timeout=10):
        return {}

    with TestClient(app) as client:
        configured = _configure_fake_frame(client, monkeypatch)

        monkeypatch.setattr("fraimic_upload.app.main.frame_api.get_info", fake_get_info_ok)
        monkeypatch.setattr("fraimic_upload.app.main.frame_api.get_battery", fake_get_battery_ok)
        client.post("/api/refresh_frame_info")  # first ever check: online, but silent

        async def fake_get_info_fails(session, host, request_timeout=10):
            raise TimeoutError()

        monkeypatch.setattr("fraimic_upload.app.main.frame_api.get_info", fake_get_info_fails)
        client.post("/api/refresh_frame_info")  # flips to offline: logs once

        entries = client.get("/api/activity_log").json()["entries"]

    assert [e["kind"] for e in entries] == ["offline"]
    assert config_store.get_online_state(configured["frame_id"]) is False


class TestResendGuard:
    """_resend_guard_tick directly -- the loop around it (main._resend_guard_loop)
    just sleeps RESEND_GUARD_POLL_INTERVAL seconds between ticks, not worth
    driving through a real sleep in a test."""

    def test_skips_a_frame_with_nothing_staged(self, monkeypatch):
        calls = []

        async def fake_get_info(session, host):
            calls.append(host)
            return {"display": {"next_refresh": "x"}}

        monkeypatch.setattr("fraimic_upload.app.main.frame_api.get_info", fake_get_info)

        with TestClient(app) as client:
            _configure_fake_frame(client, monkeypatch)
            asyncio.run(_resend_guard_tick(app))

        assert calls == []  # never even checked -- nothing to resend anyway

    def test_skips_an_unreachable_frame(self, monkeypatch):
        async def fake_get_info(session, host):
            raise TimeoutError

        uploaded = []

        async def fake_upload_image(session, host, bin_data):
            uploaded.append(host)
            return {}

        monkeypatch.setattr("fraimic_upload.app.main.frame_api.get_info", fake_get_info)
        monkeypatch.setattr("fraimic_upload.app.main.frame_api.upload_image", fake_upload_image)

        with TestClient(app) as client:
            _configure_fake_frame(client, monkeypatch)
            client.post(
                "/api/preview",
                files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
                data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
            )
            asyncio.run(_resend_guard_tick(app))

        assert uploaded == []

    def test_skips_when_next_refresh_has_not_changed(self, monkeypatch):
        uploaded = []

        async def fake_upload_image(session, host, bin_data):
            uploaded.append(host)
            return {}

        async def fake_get_info(session, host):
            return {"display": {"next_refresh": "same"}}

        monkeypatch.setattr("fraimic_upload.app.main.frame_api.upload_image", fake_upload_image)
        monkeypatch.setattr("fraimic_upload.app.main.frame_api.get_info", fake_get_info)

        with TestClient(app) as client:
            configured = _configure_fake_frame(client, monkeypatch)
            client.post(
                "/api/preview",
                files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
                data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
            )
            config_store.mark_synced(configured["frame_id"], "same")

            asyncio.run(_resend_guard_tick(app))

        assert uploaded == []

    def test_resends_once_next_refresh_has_moved_on(self, monkeypatch):
        uploaded = []

        async def fake_upload_image(session, host, bin_data):
            uploaded.append((host, bin_data))
            return {}

        async def fake_get_info(session, host):
            return {"display": {"next_refresh": "new-value"}}

        monkeypatch.setattr("fraimic_upload.app.main.frame_api.upload_image", fake_upload_image)
        monkeypatch.setattr("fraimic_upload.app.main.frame_api.get_info", fake_get_info)

        with TestClient(app) as client:
            configured = _configure_fake_frame(client, monkeypatch)
            client.post(
                "/api/preview",
                files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
                data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
            )
            config_store.mark_synced(configured["frame_id"], "old-value")

            asyncio.run(_resend_guard_tick(app))

            frame = config_store.get_frame(configured["frame_id"])

        assert len(uploaded) == 1
        assert uploaded[0][0] == "http://1.2.3.4"
        assert uploaded[0][1]  # non-empty bin data
        assert frame["synced_as_of_next_refresh"] == "new-value"

    def test_logs_auto_resend_on_success(self, monkeypatch):
        async def fake_upload_image(session, host, bin_data):
            return {}

        async def fake_get_info(session, host):
            return {"display": {"next_refresh": "new-value"}}

        monkeypatch.setattr("fraimic_upload.app.main.frame_api.upload_image", fake_upload_image)
        monkeypatch.setattr("fraimic_upload.app.main.frame_api.get_info", fake_get_info)

        with TestClient(app) as client:
            configured = _configure_fake_frame(client, monkeypatch)
            client.post(
                "/api/preview",
                files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
                data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
            )
            config_store.mark_synced(configured["frame_id"], "old-value")

            asyncio.run(_resend_guard_tick(app))

            entries = activity_log.list_for_frame(configured["frame_id"], limit=10)

        assert [e["kind"] for e in entries] == ["auto_resend"]

    def test_logs_auto_resend_failed_when_the_upload_itself_fails(self, monkeypatch):
        # upload_waiting_for_frame directly, not upload_image -- the latter
        # would hit its own real wake-wait retry loop (up to 10 minutes of
        # real asyncio.sleep calls) before giving up.
        async def fake_upload_waiting_for_frame(session, host, bin_data):
            raise TimeoutError()

        async def fake_get_info(session, host):
            return {"display": {"next_refresh": "new-value"}}

        monkeypatch.setattr(
            "fraimic_upload.app.main.frame_api.upload_waiting_for_frame", fake_upload_waiting_for_frame
        )
        monkeypatch.setattr("fraimic_upload.app.main.frame_api.get_info", fake_get_info)

        with TestClient(app) as client:
            configured = _configure_fake_frame(client, monkeypatch)
            client.post(
                "/api/preview",
                files={"file": ("photo.jpg", _fake_photo_bytes(), "image/jpeg")},
                data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
            )
            config_store.mark_synced(configured["frame_id"], "old-value")

            asyncio.run(_resend_guard_tick(app))

            entries = activity_log.list_for_frame(configured["frame_id"], limit=10)

        assert [e["kind"] for e in entries] == ["auto_resend_failed"]
