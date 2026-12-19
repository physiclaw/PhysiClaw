import os
import select

import pytest

from hardware.port import terminal
from hardware.port.backends import posix, windows


@pytest.mark.parametrize(
    "backend,env,expected",
    [
        (posix, {}, True),
        (windows, {}, False),
        (windows, {"WT_SESSION": "session"}, True),
        (windows, {"TERM": "xterm"}, True),
        (windows, {"TERM": "xterm", "NO_COLOR": ""}, False),
        (posix, {"NO_COLOR": "1"}, False),
    ],
)
def test_terminal_color(monkeypatch, backend, env, expected):
    monkeypatch.setattr(terminal, "_native", backend)
    monkeypatch.setattr(os, "environ", env)

    assert terminal.color_enabled() is expected


@pytest.mark.parametrize(
    "sequence,expected",
    [(b"\x1b", "\x1b"), (b"\x1b[1;", "special"), (b"\x1bO", "special")],
)
def test_posix_escape_sequence_ends_at_eof(mocker, sequence, expected):
    stream = mocker.Mock(encoding="utf-8")
    # EOF remains readable. Supply exactly one EOF so a repeated read fails.
    chunks = [bytes([byte]) for byte in sequence] + [b""]
    mocker.patch.object(os, "read", side_effect=chunks)
    mocker.patch.object(select, "select", return_value=([1], [], []))

    assert posix.read_key(stream) == expected


@pytest.mark.skipif(os.name != "nt", reason="Native Windows console input")
@pytest.mark.parametrize(
    "keys,expected",
    [
        (["x"], "x"),
        (["中"], "中"),
        (["\xe0", "H"], "special"),
        (["\x00", "K"], "special"),
    ],
)
def test_windows_console_key_handles_unicode_and_extended_keys(
    monkeypatch, keys, expected
):
    import msvcrt

    characters = iter(keys)
    monkeypatch.setattr(msvcrt, "getwch", lambda: next(characters))

    result = terminal.read_key()

    assert result == expected


@pytest.mark.skipif(os.name != "nt", reason="Native Windows console input")
def test_windows_ctrl_c_interrupts_key_prompt(monkeypatch):
    import msvcrt

    monkeypatch.setattr(msvcrt, "getwch", lambda: "\x03")

    with pytest.raises(KeyboardInterrupt):
        terminal.read_key()
