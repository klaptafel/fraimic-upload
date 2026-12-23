"""Tests for frame_api.py: the standalone (no Home Assistant) HTTP client."""
from __future__ import annotations

import aiohttp
import pytest
from aioresponses import aioresponses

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
