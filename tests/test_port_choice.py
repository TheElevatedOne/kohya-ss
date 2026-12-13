"""A busy port moves the GUI to the next free one."""

import socket

from kohya_gui.launcher_common import choose_port, first_free_port, port_is_free


def _listen():
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    sock.listen()
    return sock


def test_busy_port_moves_to_the_next_free_one():
    with _listen() as busy:
        port = busy.getsockname()[1]
        assert not port_is_free("127.0.0.1", port)
        chosen = first_free_port("127.0.0.1", port)
        assert chosen > port and port_is_free("127.0.0.1", chosen)
        params = {"server_name": "127.0.0.1", "server_port": port}
        choose_port(params)
        assert params["server_port"] == chosen


def test_free_port_is_kept_and_the_default_is_filled_in(monkeypatch):
    with _listen() as probe:
        port = probe.getsockname()[1]
    params = {"server_port": port}
    choose_port(params)
    assert params["server_port"] == port
    monkeypatch.setenv("GRADIO_SERVER_PORT", str(port))
    params = {}
    choose_port(params)
    assert params["server_port"] == port
