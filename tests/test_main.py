"""Smoke tests for main.py's FastAPI wiring -- not a replacement for the
focused unit tests in test_frame_api.py/test_image_converter.py/etc.,
just confirming the routes and request/response shapes work end-to-end.
"""
from __future__ import annotations

import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from fraimic_upload.app import config_store
from fraimic_upload.app.main import app


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAIMIC_UPLOAD_DATA_DIR", str(tmp_path))


def _fake_photo_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (40, 30), (10, 20, 30)).save(buf, format="JPEG")
    return buf.getvalue()


def _configure_fake_frame(client, monkeypatch):
    async def fake_probe_frame(session, host):
        return {"info_page": {"panel_size": "13.3"}}

    monkeypatch.setattr("fraimic_upload.app.main.discovery.probe_frame", fake_probe_frame)
    res = client.post("/api/configure", data={"host": "1.2.3.4"})
    assert res.status_code == 200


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
    async def fake_probe_frame(session, host):
        return {"info_page": {"panel_size": "13.3"}}

    monkeypatch.setattr("fraimic_upload.app.main.discovery.probe_frame", fake_probe_frame)

    with TestClient(app) as client:
        res = client.post("/api/configure", data={"host": "1.2.3.4"})
        assert res.status_code == 200
        assert res.json() == {"ok": True, "host": "http://1.2.3.4", "panel_size": "13.3"}

        res = client.get("/api/status")
        assert res.json() == {
            "configured": True,
            "host": "http://1.2.3.4",
            "panel_size": "13.3",
            "has_staged_photo": False,
        }


def test_configure_rejects_unreachable_host(monkeypatch):
    async def fake_probe_frame(session, host):
        return None

    monkeypatch.setattr("fraimic_upload.app.main.discovery.probe_frame", fake_probe_frame)

    with TestClient(app) as client:
        res = client.post("/api/configure", data={"host": "1.2.3.4"})
    assert res.status_code == 400
    assert config_store.load_config() is None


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

        buf = io.BytesIO()
        Image.new("RGB", (40, 30), (200, 100, 50)).save(buf, format="JPEG")
        second = client.post(
            "/api/preview",
            files={"file": ("photo2.jpg", buf.getvalue(), "image/jpeg")},
            data={"fit": "fill", "dither": "atkinson", "orientation": "portrait"},
        )

    assert second.status_code == 200
    assert second.json()["preview_png_base64"] != first.json()["preview_png_base64"]
