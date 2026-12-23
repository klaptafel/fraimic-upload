"""Smoke tests for main.py's FastAPI wiring -- not a replacement for the
focused unit tests in test_frame_api.py/test_image_converter.py/etc.,
just confirming the routes and request/response shapes work end-to-end.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from fraimic_upload.app import config_store
from fraimic_upload.app.main import app


@pytest.fixture(autouse=True)
def isolated_data_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("FRAIMIC_UPLOAD_DATA_DIR", str(tmp_path))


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
        assert res.json() == {"configured": True, "host": "http://1.2.3.4", "panel_size": "13.3"}


def test_configure_rejects_unreachable_host(monkeypatch):
    async def fake_probe_frame(session, host):
        return None

    monkeypatch.setattr("fraimic_upload.app.main.discovery.probe_frame", fake_probe_frame)

    with TestClient(app) as client:
        res = client.post("/api/configure", data={"host": "1.2.3.4"})
    assert res.status_code == 400
    assert config_store.load_config() is None


def test_upload_without_configured_frame_returns_400():
    with TestClient(app) as client:
        res = client.post(
            "/api/upload",
            files={"file": ("photo.jpg", b"not-a-real-image", "image/jpeg")},
        )
    assert res.status_code == 400
    assert "scan" in res.json()["message"].lower()
