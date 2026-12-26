"""LAN serving: login from the environment, LAN address discovery, warnings."""

import logging

from utils import lan_access


def test_auth_from_environment(monkeypatch):
    monkeypatch.delenv("FACEOFF_UI_PASSWORD", raising=False)
    monkeypatch.delenv("FACEOFF_UI_USER", raising=False)
    assert lan_access.launch_auth() is None
    monkeypatch.setenv("FACEOFF_UI_PASSWORD", "s3cret")
    assert lan_access.launch_auth() == [("faceoff", "s3cret")]
    monkeypatch.setenv("FACEOFF_UI_USER", "me")
    assert lan_access.launch_auth() == [("me", "s3cret")]


def test_serves_lan():
    assert lan_access.serves_lan("0.0.0.0")
    assert lan_access.serves_lan("192.168.1.10")
    assert not lan_access.serves_lan("127.0.0.1")
    assert not lan_access.serves_lan("localhost")


def test_lan_addresses_skip_loopback_and_duplicates(monkeypatch):
    class _Sock:
        def __init__(self, *a):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def connect(self, addr):
            pass

        def getsockname(self):
            return ("192.168.1.10", 5000)

    monkeypatch.setattr(lan_access.socket, "socket", _Sock)
    monkeypatch.setattr(
        lan_access.socket,
        "getaddrinfo",
        lambda *a: [
            (0, 0, 0, "", ("127.0.1.1", 0)),
            (0, 0, 0, "", ("192.168.1.10", 0)),
        ],
    )
    assert lan_access.lan_addresses() == ["192.168.1.10"]


def test_log_warns_without_login_only_on_lan(monkeypatch, caplog):
    monkeypatch.setattr(lan_access, "lan_addresses", lambda: ["192.168.1.10"])
    monkeypatch.setattr(lan_access, "port_free", lambda *a: True)
    with caplog.at_level(logging.INFO, logger="FaceOff"):
        lan_access.log_lan_access("127.0.0.1", 7860, None)
        assert not caplog.records
        lan_access.log_lan_access("0.0.0.0", 7860, None)
    text = caplog.text
    assert "http://192.168.1.10:7860" in text and "no login" in text
    caplog.clear()
    with caplog.at_level(logging.INFO, logger="FaceOff"):
        lan_access.log_lan_access("0.0.0.0", 7860, [("faceoff", "x")])
    assert "no login" not in caplog.text and "login required" in caplog.text


def test_busy_port_is_not_logged(monkeypatch, caplog):
    import socket

    with socket.socket() as busy:
        busy.bind(("0.0.0.0", 0))
        busy.listen()
        port = busy.getsockname()[1]
        assert not lan_access.port_free("0.0.0.0", port)
        with caplog.at_level(logging.INFO, logger="FaceOff"):
            lan_access.log_lan_access("0.0.0.0", port, None)
    assert not caplog.records
