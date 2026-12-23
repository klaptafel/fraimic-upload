"""Tests for discovery.py's probe_frame -- in particular that a
non-Fraimic device which merely answers GET /api/info with some
unrelated 200 isn't mistaken for a frame.
"""
from __future__ import annotations

import aiohttp
import pytest
from aioresponses import aioresponses

from fraimic_upload.app import discovery

INFO_WITH_DEVICE_KEY = {"device": {"device_key": "abc123"}}


@pytest.mark.asyncio
async def test_probe_frame_matches_genuine_response():
    with aioresponses() as mocked:
        mocked.get("http://1.2.3.4/api/info", status=200, payload=INFO_WITH_DEVICE_KEY)
        mocked.get("http://1.2.3.4/info", status=404)
        async with aiohttp.ClientSession() as session:
            result = await discovery.probe_frame(session, "http://1.2.3.4")
    assert result == {**INFO_WITH_DEVICE_KEY, "info_page": {}}


@pytest.mark.asyncio
async def test_probe_frame_matches_without_device_key():
    """A frame whose firmware doesn't report a device_key still counts,
    as long as the response has a "device" object at all."""
    with aioresponses() as mocked:
        mocked.get("http://1.2.3.4/api/info", status=200, payload={"device": {}})
        mocked.get("http://1.2.3.4/info", status=404)
        async with aiohttp.ClientSession() as session:
            result = await discovery.probe_frame(session, "http://1.2.3.4")
    assert result == {"device": {}, "info_page": {}}


@pytest.mark.asyncio
async def test_probe_frame_rejects_unrelated_device_answering_200():
    """A router/IoT device that happens to respond 200 to an unknown
    path, with a body that has nothing to do with Fraimic, must not be
    mistaken for a frame."""
    with aioresponses() as mocked:
        mocked.get("http://1.2.3.4/api/info", status=200, payload={"status": "ok"})
        async with aiohttp.ClientSession() as session:
            result = await discovery.probe_frame(session, "http://1.2.3.4")
    assert result is None


@pytest.mark.asyncio
async def test_probe_frame_rejects_non_json_200_response():
    """Same idea, but the unrelated device returns plain HTML/text
    rather than any JSON at all (get_info's own {} fallback)."""
    with aioresponses() as mocked:
        mocked.get("http://1.2.3.4/api/info", status=200, body="<html>not a frame</html>")
        async with aiohttp.ClientSession() as session:
            result = await discovery.probe_frame(session, "http://1.2.3.4")
    assert result is None


@pytest.mark.asyncio
async def test_probe_frame_connection_error_returns_none():
    with aioresponses() as mocked:
        mocked.get("http://1.2.3.4/api/info", exception=aiohttp.ClientError())
        async with aiohttp.ClientSession() as session:
            result = await discovery.probe_frame(session, "http://1.2.3.4")
    assert result is None
