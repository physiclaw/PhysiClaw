"""Wait for the server to accept TCP connections during startup."""

import socket
import time

from physiclaw.common.config import CONFIG

# How long to wait for uvicorn's listening socket to accept connections, in
# seconds. Probe either address family, including IPv6-only loopback binds.
PORT_WAIT_TIMEOUT = CONFIG.warm_start.port_wait_timeout_seconds
PORT_WAIT_CONNECT_TIMEOUT = CONFIG.warm_start.port_wait_connect_timeout_seconds
PORT_WAIT_INTERVAL = CONFIG.warm_start.port_wait_interval_seconds


def wait_for_port(host: str, port: int, timeout: float = PORT_WAIT_TIMEOUT) -> bool:
    """Return True once a TCP connection succeeds, or False when time runs out.

    All resolved addresses share one deadline. DNS resolution can outlast it,
    in which case no connection is attempted after the lookup returns.
    """
    probe_host = "127.0.0.1" if host in ("0.0.0.0", "") else host
    if host == "::":
        probe_host = "::1"
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            addresses = socket.getaddrinfo(probe_host, port, type=socket.SOCK_STREAM)
        except OSError:
            addresses = []
        for family, kind, protocol, _, address in addresses:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            try:
                with socket.socket(family, kind, protocol) as connection:
                    connection.settimeout(min(PORT_WAIT_CONNECT_TIMEOUT, remaining))
                    connection.connect(address)
                    return True
            except OSError:
                pass
        time.sleep(max(0, min(PORT_WAIT_INTERVAL, deadline - time.monotonic())))
    return False
