"""Best-effort discovery of Fraimic frames on the local network, with no
Home Assistant dependency -- ported from ha-fraimic's own
custom_components/fraimic/discovery.py.
"""
from __future__ import annotations

import asyncio
import socket
from ipaddress import ip_network
from typing import Any

from aiohttp import ClientError, ClientSession

from . import frame_api
from .const import DISCOVERY_PROBE_TIMEOUT


def _local_ip() -> str:
    """The local machine's own LAN IP, used to derive the /24 to scan.

    Opens a UDP socket "connected" to a public address with no data ever
    sent (UDP connect just picks a local route/source address, nothing
    reaches 8.8.8.8) -- a standard, dependency-free trick for asking the
    OS "what's my address on the interface that would reach the internet",
    which is ha-fraimic's own homeassistant.components.network helper
    does under the hood too, just via Home Assistant's own plumbing.
    """
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    finally:
        sock.close()


async def probe_frame(session: ClientSession, host: str) -> dict[str, Any] | None:
    """GET /api/info at `host` with a short timeout -- returns the parsed
    payload if it responds like a Fraimic frame, None on any failure.

    A connection-level failure (refused, timed out) isn't the only way
    to rule a host out: get_info() falls back to `{}` for any response
    that doesn't parse as JSON, so any other device on the LAN that just
    happens to answer GET /api/info with some unrelated 200 (a router's
    catch-all page, an unrelated web server) would otherwise look like a
    match too. A genuine Fraimic frame always has a "device" object in
    its /api/info response, even when device_key itself is unset -- so
    require that shape specifically, rather than accepting any 2xx.

    Also opportunistically scrapes /info for the panel size, so callers
    can show the detected model at discovery time -- get_info_page is
    best-effort and never raises, so this never turns a real match into
    a failure.
    """
    try:
        info = await frame_api.get_info(session, host, request_timeout=DISCOVERY_PROBE_TIMEOUT)
    except (ClientError, TimeoutError):
        return None
    if not isinstance(info.get("device"), dict):
        return None
    info["info_page"] = await frame_api.get_info_page(
        session, host, request_timeout=DISCOVERY_PROBE_TIMEOUT
    )
    return info


async def scan_subnet(session: ClientSession) -> list[dict[str, Any]]:
    """Probe every host address in the local /24 concurrently, returning
    {"ip": ..., "info": ...} for each that responded, sorted by IP for a
    stable picker order."""
    loop = asyncio.get_running_loop()
    local_ip = await loop.run_in_executor(None, _local_ip)
    network = ip_network(f"{local_ip}/24", strict=False)
    hosts = [str(host) for host in network.hosts()]
    results = await asyncio.gather(
        *(probe_frame(session, frame_api.normalize_host(host)) for host in hosts),
        return_exceptions=True,
    )
    found = [
        {"ip": host, "info": info}
        for host, info in zip(hosts, results)
        if isinstance(info, dict)
    ]
    return sorted(found, key=lambda d: str(d["ip"]))
