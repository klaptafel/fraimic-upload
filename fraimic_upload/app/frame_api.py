"""Thin async HTTP client for the Fraimic REST API, with no Home Assistant
dependency -- ported from ha-fraimic's own custom_components/fraimic/api.py.

Centralizes error handling for the documented failure modes (section
"The Endpoints" / "Upload Image" of the official Fraimic REST API Guide
v0.2.16): POST /api/image: 400 invalid_image_size, 400 file_too_large,
501 unsupported_content_type, 503 buffer_not_ready.

Errors are raised as plain FrameError with a machine-readable `code`, not
HomeAssistantError/translation_key (there's no Home Assistant translation
system here) -- callers show `str(err)` directly in the web UI's status line.
"""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Callable
from typing import Any

from aiohttp import ClientError, ClientSession

from .const import (
    DEFAULT_TIMEOUT,
    EP_BATTERY,
    EP_IMAGE,
    EP_INFO,
    EP_INFO_PAGE,
    WAKE_WAIT_INTERVAL_SECONDS,
    WAKE_WAIT_TIMEOUT_SECONDS,
)

_LOGGER = logging.getLogger(__name__)

# Error codes documented by the frame's own API.
_KNOWN_ERROR_MESSAGES = {
    "invalid_image_size": "The frame rejected this image's size for its panel.",
    "file_too_large": "The converted image is too large for the frame to accept.",
    "unsupported_content_type": "The frame didn't recognize the upload's content type.",
    "buffer_not_ready": "The frame's own buffer wasn't ready yet; try again in a moment.",
}

# Retry budget for uploads specifically -- covers a genuine transient
# hiccup (a dropped packet, a momentary Wi-Fi blip) while the frame is
# awake and listening. It does NOT help if the frame is actually asleep:
# deep sleep means its web server isn't running at all, so no amount of
# retrying reaches it -- only a real "connection refused/timed out while
# otherwise reachable" case benefits here.
_UPLOAD_MAX_ATTEMPTS = 3
_UPLOAD_RETRY_DELAYS = (2, 5)  # seconds to wait before attempt 2 and 3

# /info's rows look like:
#   <span class='info-label'>Device Type</span><span class='info-value'>13.3" E-Ink</span>
_PANEL_SIZE_INCHES_RE = re.compile(r'([\d.]+)\s*"')
_INFO_ROW_RE = re.compile(
    r"<span class='info-label'>([^<]*)</span>\s*"
    r"<span class='info-value'>([^<]*)</span>"
)


class FrameError(Exception):
    """A Fraimic frame rejected a request, or a documented error occurred.

    `code` is the frame's own machine-readable error string when known
    (see _KNOWN_ERROR_MESSAGES), else None for a generic HTTP-status error.
    """

    def __init__(self, message: str, *, code: str | None = None) -> None:
        super().__init__(message)
        self.code = code


def _info_page_values(html: str) -> dict[str, str]:
    return {label.strip(): value.strip() for label, value in _INFO_ROW_RE.findall(html)}


def _frame_error(payload: dict[str, Any], status: int) -> FrameError | None:
    error_code = payload.get("error")
    if error_code in _KNOWN_ERROR_MESSAGES:
        return FrameError(_KNOWN_ERROR_MESSAGES[error_code], code=error_code)
    if error_code:
        return FrameError(f"The frame reported an error: {error_code}", code=str(error_code))
    if status >= 400:
        return FrameError(f"The frame responded with HTTP {status}.")
    return None


async def _request_json(
    session: ClientSession,
    method: str,
    url: str,
    request_timeout: int = DEFAULT_TIMEOUT,
    **kwargs: Any,
) -> dict[str, Any]:
    async with asyncio.timeout(request_timeout):
        async with session.request(method, url, **kwargs) as resp:
            try:
                payload = await resp.json(content_type=None)
            except Exception:  # noqa: BLE001
                payload = {}
            if not isinstance(payload, dict):
                payload = {}

            err = _frame_error(payload, resp.status)
            if err is not None:
                raise err
            return payload


def normalize_host(host: str) -> str:
    """Strip incidental whitespace/trailing slash, and default to http://
    if no scheme was typed -- the frame has no https support."""
    host = host.strip().rstrip("/")
    if not host.startswith(("http://", "https://")):
        host = f"http://{host}"
    return host


async def get_info(
    session: ClientSession, host: str, request_timeout: int = DEFAULT_TIMEOUT
) -> dict[str, Any]:
    return await _request_json(session, "GET", f"{host}{EP_INFO}", request_timeout=request_timeout)


async def get_battery(
    session: ClientSession, host: str, request_timeout: int = DEFAULT_TIMEOUT
) -> dict[str, Any]:
    return await _request_json(session, "GET", f"{host}{EP_BATTERY}", request_timeout=request_timeout)


async def get_info_page(
    session: ClientSession, host: str, request_timeout: int = DEFAULT_TIMEOUT
) -> dict[str, Any]:
    """GET /info -- an undocumented HTML admin page, scraped only for the
    physical panel size (e.g. "13.3"), which isn't in /api/info's JSON at
    all. Best-effort only: any fetch/parse failure here just means
    panel_size is missing from the result, never an exception -- callers
    fall back to the default panel size (see frame_types.frame_type_for_size)."""
    result: dict[str, Any] = {}
    try:
        async with asyncio.timeout(request_timeout):
            async with session.get(f"{host}{EP_INFO_PAGE}") as resp:
                if resp.status != 200:
                    return result
                html = await resp.text()
    except Exception:  # noqa: BLE001
        return result

    values = _info_page_values(html)
    device_type = values.get("Device Type")
    if device_type:
        size_match = _PANEL_SIZE_INCHES_RE.search(device_type)
        if size_match:
            result["panel_size"] = size_match.group(1)
    return result


async def upload_image(session: ClientSession, host: str, bin_data: bytes) -> dict[str, Any]:
    """POST the converted image to the frame.

    Retries on connection-level failures (ClientError/TimeoutError) --
    NOT on the frame's own reported error codes (invalid_image_size,
    buffer_not_ready, etc.), which are meaningful responses that a retry
    can't fix.
    """
    last_error: ClientError | TimeoutError | None = None
    for attempt in range(_UPLOAD_MAX_ATTEMPTS):
        if attempt > 0:
            await asyncio.sleep(_UPLOAD_RETRY_DELAYS[attempt - 1])
        try:
            return await _request_json(
                session,
                "POST",
                f"{host}{EP_IMAGE}",
                request_timeout=60,
                data=bin_data,
                headers={"Content-Type": "application/octet-stream"},
            )
        except (ClientError, TimeoutError) as err:
            last_error = err
            _LOGGER.debug(
                "Upload attempt %s/%s failed (%s): %s",
                attempt + 1,
                _UPLOAD_MAX_ATTEMPTS,
                "retrying" if attempt + 1 < _UPLOAD_MAX_ATTEMPTS else "giving up",
                err,
            )
    assert last_error is not None
    raise last_error


async def upload_waiting_for_frame(
    session: ClientSession,
    host: str,
    bin_data: bytes,
    on_waiting: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Upload, retrying at WAKE_WAIT_INTERVAL_SECONDS until the frame
    wakes up on its own (a tap or its own refresh schedule -- never an
    incoming request) or WAKE_WAIT_TIMEOUT_SECONDS elapses, whichever
    comes first -- so a send started while the frame happens to be asleep
    waits it out instead of failing immediately and needing a manual
    retry once it's awake. Ported from ha-fraimic's own
    media_player._upload_waiting_for_frame.

    on_waiting, if given, fires once per retry -- i.e. only once this
    function's own first attempt (which already includes upload_image's
    short internal retries) has failed, meaning the frame is genuinely
    unreachable rather than just slow. A plain callback, not a direct
    state write, so this module stays free of any caller's own app state
    (main.py uses it to update a per-frame progress dict for /api/send
    to poll)."""
    loop = asyncio.get_running_loop()
    deadline = loop.time() + WAKE_WAIT_TIMEOUT_SECONDS
    while True:
        try:
            return await upload_image(session, host, bin_data)
        except (ClientError, TimeoutError):
            if loop.time() >= deadline:
                raise
            if on_waiting is not None:
                on_waiting()
            await asyncio.sleep(WAKE_WAIT_INTERVAL_SECONDS)
