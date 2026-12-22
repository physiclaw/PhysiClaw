"""Check raw Grbl framing through a real serial port on a pseudo-terminal."""

import os
import subprocess
import sys
from collections.abc import Iterator
from contextlib import ExitStack
from pathlib import Path

import pytest
import serial

from firmware.esp32.bundle import BOARD_NAMES, config_path


@pytest.fixture(params=tuple(BOARD_NAMES))
def port(
    simulator_binary: Path, request: pytest.FixtureRequest
) -> Iterator[serial.Serial]:
    if sys.platform == "win32":
        pytest.skip("requires a pseudo-terminal")

    board = request.param
    with ExitStack() as stack:
        master, slave = os.openpty()
        stack.callback(os.close, master)
        stack.callback(os.close, slave)
        peer = stack.enter_context(
            serial.Serial(os.ttyname(slave), 115200, timeout=3, write_timeout=3)
        )
        simulator = stack.enter_context(
            subprocess.Popen(
                [simulator_binary, config_path(board)], stdin=master, stdout=master
            )
        )
        stack.callback(simulator.terminate)

        assert peer.readline() == b"Grbl 1.1 [Paw]\r\n"
        peer.write(b" \t$/BoArD  \r\n")
        assert peer.readline() == f"$/board={BOARD_NAMES[board]}\r\n".encode()
        assert peer.readline() == b"ok\r\n"
        yield peer
        assert simulator.poll() is None


def test_fragmented_motion_and_status(port: serial.Serial) -> None:
    # Status interrupts a number without terminating the command.
    port.write(b"g91g1x0.?")
    assert port.readline().startswith(b"<Idle|MPos:0.000,0.000,0.000|FS:0,0|")
    port.write(b"125 f600\r")
    assert port.readline() == b"ok\r\n"
    # Finish the CRLF in a separate write, then use the inherited motion mode.
    port.write(b"\ny-0.25\ng4p0\n")
    assert port.readline() == b"ok\r\n"
    assert port.readline() == b"ok\r\n"
    port.write(b"?")
    assert port.readline().startswith(b"<Idle|MPos:0.125,-0.250,0.000|FS:0,0|")


def test_bad_lines_cannot_execute_a_prefix_or_desynchronize_replies(
    port: serial.Serial,
) -> None:
    for line, error in [
        (b"$G", 3),
        (b"o100 if [1]", 20),
        (b"#<a> = 1", 20),
        (b"M66 P0", 20),
        (b"G0X1\xff", 1),
        (b"M3S150" + b" " * 123, 11),
        (b"M3S1~50", 20),
    ]:
        port.write(line + b"\r\n?")
        assert port.readline() == f"error:{error}\r\n".encode(), line
        # WCO and override fields rotate, so FS can also end the report.
        status = port.readline().removesuffix(b">\r\n").split(b"|")
        assert status[:3] == [b"<Idle", b"MPos:0.000,0.000,0.000", b"FS:0,0"], line


def test_binary_stop_needs_no_line_ending_and_cannot_resume(
    port: serial.Serial,
) -> None:
    port.write(b"M3S150\n")
    assert port.readline() == b"ok\r\n"
    port.write(b"\x84")
    assert port.readline() == b"ALARM:3\r\n"
    port.write(b"~\r\nG0X1\n?")
    assert port.readline() == b"error:20\r\n"
    assert port.readline() == b"error:9\r\n"
    assert port.readline().startswith(b"<Alarm|MPos:0.000,0.000,0.000|FS:0,0|")
    port.write(b"$X\n?")
    assert port.readline() == b"ok\r\n"
    assert port.readline().startswith(b"<Idle|MPos:0.000,0.000,0.000|FS:0,0|")
