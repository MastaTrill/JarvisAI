"""Outbound URL scheme and public-address checks.

User- or operator-configured URLs must not be opened against loopback,
private, link-local, or other non-global addresses. Local development can
opt in with JARVIS_ALLOW_PRIVATE_WEBHOOKS=1.
"""

from __future__ import annotations

import ipaddress
import os
import socket
from urllib.parse import urlparse

ALLOWED_OUTBOUND_SCHEMES = frozenset({"http", "https"})


def is_public_ip(addr: str) -> bool:
    ip = ipaddress.ip_address(addr.split("%", 1)[0])
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped:
        ip = ip.ipv4_mapped
    return ip.is_global and not ip.is_multicast


def assert_public_http_url(url: str, *, purpose: str = "URL") -> None:
    """Refuse non-HTTP(S) URLs and hosts that resolve to non-public addresses."""
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in ALLOWED_OUTBOUND_SCHEMES:
        raise ValueError(
            f"refusing {purpose} with unsupported URL scheme: {scheme or '(none)'}"
        )
    host = parsed.hostname
    if not host:
        raise ValueError(f"refusing {purpose} without a host")
    if str(os.getenv("JARVIS_ALLOW_PRIVATE_WEBHOOKS") or "").strip() == "1":
        return
    try:
        infos = socket.getaddrinfo(
            host,
            parsed.port or (443 if scheme == "https" else 80),
            proto=socket.IPPROTO_TCP,
        )
    except socket.gaierror as exc:
        raise ValueError(f"refusing {purpose}: cannot resolve host {host}") from exc
    addrs = {info[4][0] for info in infos}
    if not addrs or not all(is_public_ip(a) for a in addrs):
        raise ValueError(f"refusing {purpose} to non-public address for host {host}")
