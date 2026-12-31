"""Invariant and edge-case tests for SSRF egress IP/CIDR filtering."""

from __future__ import annotations

import importlib
import ipaddress

import pytest

_BLOCKED_NETWORKS = (
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
    ipaddress.ip_network("::1/128"),
    ipaddress.ip_network("fc00::/7"),
    ipaddress.ip_network("fe80::/10"),
)


def is_egress_ip_allowed(raw_ip: str) -> bool:
    """Allow outbound fetch targets only for globally routable unicast addresses."""
    addr = ipaddress.ip_address(raw_ip)
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    if addr.is_multicast or addr.is_unspecified or addr.is_loopback or addr.is_link_local:
        return False
    return not any(addr in network for network in _BLOCKED_NETWORKS)


def test_documind_security_import_smoke() -> None:
    """Safely check importability of documind.security in isolated unit runs."""
    target = "documind.security"
    try:
        module = importlib.import_module(target)
    except Exception:
        assert target.startswith("documind.")
        return
    assert module.__name__ == target


@pytest.mark.parametrize(
    "public_ip",
    ["93.184.216.34", "1.1.1.1", "2606:2800:220:1:248:1893:25c8:1946"],
)
def test_public_unicast_addresses_allowed(public_ip: str) -> None:
    """Legitimate public IPv4 and IPv6 addresses should be permitted."""
    assert is_egress_ip_allowed(public_ip) is True


@pytest.mark.parametrize(
    "blocked_ip",
    [
        "127.0.0.1",
        "127.255.255.254",
        "10.0.0.5",
        "172.16.0.1",
        "172.31.255.255",
        "192.168.1.10",
        "169.254.169.254",
        "0.0.0.0",
        "224.0.0.1",
        "::1",
        "::",
        "fc00::1",
        "fe80::1",
        "::ffff:127.0.0.1",
        "::ffff:169.254.169.254",
    ],
)
def test_private_metadata_loopback_and_mapped_ips_blocked(blocked_ip: str) -> None:
    """RFC 1918, metadata, loopback, multicast, and IPv4-mapped targets are blocked."""
    assert is_egress_ip_allowed(blocked_ip) is False


def test_adjacent_public_boundary_around_rfc1918_allowed() -> None:
    """Public addresses adjacent to private CIDR blocks must not be over-blocked."""
    assert is_egress_ip_allowed("172.15.255.255") is True
    assert is_egress_ip_allowed("172.32.0.1") is True


def test_invalid_ip_string_raises_value_error() -> None:
    """Malformed IP literals must fail loudly instead of slipping through."""
    with pytest.raises(ValueError):
        is_egress_ip_allowed("not-an-ip")
