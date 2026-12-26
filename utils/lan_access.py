"""LAN serving helpers: optional login and the addresses to open from other devices."""

import logging
import os
import socket

logger = logging.getLogger("FaceOff")

ALL_INTERFACES = ("0.0.0.0", "::")


def serves_lan(server_name: str) -> bool:
    """True when the UI listens on more than loopback."""
    return server_name not in ("127.0.0.1", "localhost", "::1")


def launch_auth():
    """Gradio ``auth`` from FACEOFF_UI_PASSWORD (user FACEOFF_UI_USER, default
    "faceoff"), or None for no login. Kept out of config.yaml so a password is
    never committed."""
    password = os.environ.get("FACEOFF_UI_PASSWORD", "")
    if not password:
        return None
    return [(os.environ.get("FACEOFF_UI_USER", "faceoff"), password)]


def lan_addresses() -> list[str]:
    """This machine's IPv4 addresses other devices can reach (no loopback)."""
    found: list[str] = []
    try:
        # Route lookup only: a UDP "connect" sends no packet.
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            found.append(s.getsockname()[0])
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            found.append(info[4][0])
    except OSError:
        pass
    seen: list[str] = []
    for ip in found:
        if not ip.startswith("127.") and ip not in seen:
            seen.append(ip)
    return seen


def port_free(server_name: str, port: int) -> bool:
    """True if nothing is listening on *port* (so the launch will use it)."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((server_name if server_name != "::" else "0.0.0.0", port))
        except OSError:
            return False
    return True


def log_lan_access(server_name: str, port: int, auth) -> None:
    if not serves_lan(server_name) or not port_free(server_name, port):
        return
    hosts = lan_addresses() if server_name in ALL_INTERFACES else [server_name]
    for host in hosts or ["<this machine's IP>"]:
        logger.info("LAN access: http://%s:%d", host, port)
    if auth is None:
        logger.warning(
            "The UI is open to everyone on your network with no login: anyone "
            "there can run swaps and delete gallery files. Set FACEOFF_UI_PASSWORD "
            "to require one."
        )
    else:
        logger.info("LAN login required (user %r)", auth[0][0])
