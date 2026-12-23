"""Tests for frame_api.py: the standalone (no Home Assistant) HTTP client."""
from __future__ import annotations

import aiohttp
import pytest
from aioresponses import CallbackResult, aioresponses

from fraimic_upload.app import frame_api


def test_normalize_host_adds_scheme():
    assert frame_api.normalize_host("fraimic.local") == "http://fraimic.local"


def test_normalize_host_keeps_existing_scheme():
    assert frame_api.normalize_host("https://1.2.3.4/") == "https://1.2.3.4"


def test_normalize_host_strips_whitespace_and_trailing_slash():
    assert frame_api.normalize_host("  1.2.3.4/  ") == "http://1.2.3.4"


def test_info_page_values_extracts_rows():
    html = (
        "<span class='info-label'>Device Type</span>"
        "<span class='info-value'>13.3\" E-Ink</span>"
    )
    assert frame_api._info_page_values(html) == {"Device Type": '13.3" E-Ink'}


@pytest.mark.asyncio
async def test_get_info_page_extracts_panel_size():
    html = (
        "<span class='info-label'>Device Type</span>"
        "<span class='info-value'>31.5\" E-Ink</span>"
    )
    with aioresponses() as mocked:
        mocked.get("http://1.2.3.4/info", status=200, body=html)
        async with aiohttp.ClientSession() as session:
            result = await frame_api.get_info_page(session, "http://1.2.3.4")
    assert result == {"panel_size": "31.5"}


@pytest.mark.asyncio
async def test_get_info_page_missing_page_returns_empty_dict():
    with aioresponses() as mocked:
        mocked.get("http://1.2.3.4/info", status=404)
        async with aiohttp.ClientSession() as session:
            result = await frame_api.get_info_page(session, "http://1.2.3.4")
    assert result == {}


@pytest.mark.asyncio
async def test_upload_image_raises_frame_error_on_known_code():
    with aioresponses() as mocked:
        mocked.post(
            "http://1.2.3.4/api/image",
            status=400,
            payload={"error": "invalid_image_size"},
        )
        async with aiohttp.ClientSession() as session:
            with pytest.raises(frame_api.FrameError) as exc_info:
                await frame_api.upload_image(session, "http://1.2.3.4", b"fake-bin-data")
    assert exc_info.value.code == "invalid_image_size"


@pytest.mark.asyncio
async def test_upload_image_succeeds_on_200():
    with aioresponses() as mocked:
        mocked.post("http://1.2.3.4/api/image", status=200, payload={})
        async with aiohttp.ClientSession() as session:
            result = await frame_api.upload_image(session, "http://1.2.3.4", b"fake-bin-data")
    assert result == {}

# A retry-on-connection-error test is deliberately not here: the retry
# loop's own delays (_UPLOAD_RETRY_DELAYS) are real asyncio.sleep calls,
# so exercising it would make this suite slow for no extra coverage --
# the retry logic is unchanged from ha-fraimic's own api.py, already
# proven there.


@pytest.mark.asyncio
async def test_upload_waiting_for_frame_keeps_retrying_past_uploads_own_budget(monkeypatch):
    """upload_image's own 3-attempt budget must not be the end of the
    story -- the frame being asleep can easily outlast that, so the outer
    loop here has to keep going until it wakes up on its own."""

    async def instant_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr("asyncio.sleep", instant_sleep)

    attempts = {"count": 0}

    def flaky_then_ok(url, **kwargs):
        attempts["count"] += 1
        if attempts["count"] < 5:
            raise aiohttp.ClientConnectionError("asleep")
        return CallbackResult(payload={})

    with aioresponses() as mocked:
        mocked.post("http://1.2.3.4/api/image", callback=flaky_then_ok, repeat=True)
        async with aiohttp.ClientSession() as session:
            result = await frame_api.upload_waiting_for_frame(session, "http://1.2.3.4", b"fake-bin-data")

    assert attempts["count"] == 5
    assert result == {}


@pytest.mark.asyncio
async def test_upload_waiting_for_frame_gives_up_once_the_deadline_passes(monkeypatch):
    async def instant_sleep(delay: float) -> None:
        return None

    monkeypatch.setattr("asyncio.sleep", instant_sleep)
    # A deadline already in the past means the very first failure (after
    # upload_image's own 3-attempt budget) is enough to give up -- no
    # need to actually wait out WAKE_WAIT_TIMEOUT_SECONDS of real time.
    monkeypatch.setattr(frame_api, "WAKE_WAIT_TIMEOUT_SECONDS", -1)

    with aioresponses() as mocked:
        mocked.post(
            "http://1.2.3.4/api/image", exception=aiohttp.ClientConnectionError("asleep"), repeat=True
        )
        async with aiohttp.ClientSession() as session:
            with pytest.raises(aiohttp.ClientConnectionError):
                await frame_api.upload_waiting_for_frame(session, "http://1.2.3.4", b"fake-bin-data")
