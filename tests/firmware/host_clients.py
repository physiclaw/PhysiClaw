"""Exercise Paw over pipes using the production Python clients.

Run explicitly with pytest so the Python suite can run without Cargo.
"""

import logging
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import closing
from io import StringIO
from pathlib import Path
from queue import Empty, Queue
from threading import Event, Thread
from types import SimpleNamespace
from typing import Self, cast

import pytest
import serial
from serial.tools import list_ports
from serial.tools.list_ports_common import ListPortInfo

from firmware.esp32.bundle import build_simulator, config_path
from physiclaw.common.firmware import BOARD_NAMES, BOARD_USB_IDS, MKS, PCW
from physiclaw.core.hardware import arm as arm_module
from physiclaw.core.hardware import grbl
from physiclaw.core.hardware.arm import StylusArm
from physiclaw.core.hardware.device import DeviceAlarm, ProtocolError
from physiclaw.dryrun.devices import SerialDevice
from scripts import grbl_jog, grbl_protocol, grbl_solenoid_test


class PipePort:
    """Only the serial byte stream is emulated here. Rust owns every response."""

    def __init__(self, binary: Path, profile: Path, timeout: float):
        self.timeout: float | None = timeout
        self.process = subprocess.Popen(
            [binary, profile],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        assert self.process.stdin and self.process.stdout
        self.tx, self.rx = self.process.stdin, self.process.stdout
        self.buffer: Queue[bytes] = Queue()
        self.ready = Event()
        self.reader = Thread(target=self._receive, daemon=True)
        self.reader.start()
        if not self.ready.wait(timeout=3):
            self.close()
            pytest.fail("Simulator did not emit its startup banner")

    def _receive(self) -> None:
        while byte := self.rx.read(1):
            self.buffer.put(byte)
            if byte == b"\n":
                self.ready.set()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        self.close()

    @property
    def in_waiting(self) -> int:
        return self.buffer.qsize()

    def read(self, size: int) -> bytes:
        # PySerial applies one timeout to the entire read, even when bytes
        # arrive in separate bursts.
        deadline = None if self.timeout is None else time.monotonic() + self.timeout
        data = bytearray()
        try:
            for _ in range(size):
                remaining = (
                    None if deadline is None else max(0.0, deadline - time.monotonic())
                )
                data.extend(self.buffer.get(timeout=remaining))
        except Empty:
            pass
        return bytes(data)

    def reset_input_buffer(self) -> None:
        self.read(self.in_waiting)

    def write(self, data: bytes) -> int:
        count = self.tx.write(data)
        self.tx.flush()
        return count

    def close(self) -> None:
        self.tx.close()
        try:
            assert self.process.wait(timeout=3) == 0
        finally:
            if self.process.poll() is None:
                self.process.kill()
                self.process.wait()
            self.reader.join()
            self.rx.close()


class Simulator:
    def __init__(self, binary: Path, board: str):
        self.binary = binary
        self.profile = config_path(board)
        self.port = ListPortInfo(board)
        self.port.vid, self.port.pid = BOARD_USB_IDS[board]

    def list_ports(self) -> list[ListPortInfo]:
        return [self.port]

    def open(
        self,
        port: str,
        baudrate: int,
        *,
        timeout: float,
        write_timeout: float | None = None,
    ) -> PipePort:
        assert port == self.port.device and baudrate == 115200
        return PipePort(self.binary, self.profile, timeout)


@pytest.fixture(scope="session")
def simulator_binary() -> Path:
    return build_simulator()


@pytest.fixture(params=tuple(BOARD_NAMES))
def simulator(
    request: pytest.FixtureRequest,
    monkeypatch: pytest.MonkeyPatch,
    simulator_binary: Path,
) -> Simulator:
    sim = Simulator(simulator_binary, request.param)
    monkeypatch.setattr(list_ports, "comports", sim.list_ports)
    monkeypatch.setattr(serial, "Serial", sim.open)

    # PipePort waits for a complete banner. Skip only USB reset delays,
    # leaving the client's status polling and the firmware's timing intact.
    def sleep(seconds: float) -> None:
        if seconds not in (0.5, 2.0):
            time.sleep(seconds)

    for client in (arm_module, grbl, grbl_protocol):
        monkeypatch.setattr(
            client, "time", SimpleNamespace(monotonic=time.monotonic, sleep=sleep)
        )
    return sim


@pytest.fixture
def board(simulator: Simulator) -> str:
    return str(simulator.port.device)


@pytest.fixture
def arm(board: str) -> Iterator[StylusArm]:
    """Open the selected simulator port. Each test chooses when to run setup."""
    with closing(StylusArm(port=board)) as client:
        yield client


def test_dryrun_reports_the_shipped_profile(board: str, arm: StylusArm) -> None:
    virtual = SerialDevice(0j, lambda *_: None, StringIO(), board=board)
    with closing(StylusArm(backend=virtual)) as dry:
        for command in ("$I", "$/board", "$/stepping/idle_ms", "$/interlock/arm_pin"):
            assert dry.transport.query(command) == arm.transport.query(command)
        if board == PCW:
            assert dry.transport.query("$GD") == arm.transport.query("$GD")


def test_cartesian_arm(simulator: Simulator, tmp_path: Path) -> None:
    yaml = (
        simulator.profile.read_text(encoding="utf-8")
        .replace("  CoreXY:", "  Cartesian:")
        .replace("    x_scaler: 1.0\n", "")
        .replace("steps_per_mm: 80.0", "steps_per_mm: 40.0", 1)
    )
    simulator.profile = tmp_path / "config.yaml"
    simulator.profile.write_text(yaml, encoding="utf-8")
    with closing(StylusArm()) as arm:
        arm.setup()
        arm.set_work_position(2, 3)
        arm.transport.send("G91 G1 F600")
        # 0.01 mm rounds to zero steps at 40 steps/mm and one at 80.
        arm.transport.send("X0.01")
        arm.transport.send("Y0.01")
        arm.wait_idle()
        assert arm.position() == pytest.approx((2, 3.0125), abs=0.00051)
        arm.rapid_to(1, -1)
        arm.wait_idle()
        assert arm.position() == (1, -1)
        arm.jog(-1, 1)
        assert arm.position() == (0, 0)


def test_arm_and_gestures(board: str) -> None:
    with closing(StylusArm()) as arm:
        arm.setup()
        assert arm.port == board and arm.health()
        assert f"$/board={BOARD_NAMES[board]}" in arm.transport.query("$/board")
        arm.unlock()

        arm.set_work_position(-2.5, 3)
        arm.jog(1.5, -2)
        assert arm.position() == (-1, 1)
        arm.rapid_to(4, 1, speed=6000)
        arm.wait_idle()
        assert arm.position() == (4, 1)

        arm.tap()
        arm.tap(duration=0.15)  # calibration and AssistiveTouch
        arm.double_tap()
        start = time.monotonic()
        arm.long_press()
        assert time.monotonic() - start >= arm.LONG_PRESS_DURATION
        arm.set_direction_mapping((1, 0), (0, 1))
        arm.swipe("left")
        assert arm.position() == (4 - arm.SWIPE_DISTANCE, 1)
        arm.swipe_to(2, -3, speed="fast", start_dwell=0.015625, end_dwell=0.02)
        assert arm.position() == (2, -3)
        arm.move("top-right", "nudge")
        assert arm.position() == pytest.approx((2.707, -3.707), abs=0.007)
        arm.lift_stylus()

        with pytest.raises(ProtocolError, match="GRBL error"):
            arm.transport.send("G999")
        arm.return_to_origin()
        assert arm.position() == (0, 0)


def test_unsupported_commands_keep_the_transport_synchronized(
    board: str, arm: StylusArm
) -> None:
    arm.setup()
    for command, code in [
        ("$H", 3),
        ("G91 G2 X10", 20),
        ("M3 S750 M8", 20),
        ("M3", 28),
        ("M3 S1001", 38),
    ]:
        with pytest.raises(ProtocolError, match=f"GRBL error: error:{code} "):
            arm.transport.send(command)
        assert arm.transport.query("$/board") == [f"$/board={BOARD_NAMES[board]}"]
    arm.jog(1, 0)
    assert arm.position() == (1, 0)


def test_origin_retains_substep_target(arm: StylusArm) -> None:
    arm.setup()
    # Convert motor steps (5, -3) to mm before averaging.
    # Reversing that rounding order reports X0.013 instead of X0.012.
    arm.rapid_to(0.008, 0.049)
    arm.transport.send("G4 P0")
    assert arm.position() == (0.012, 0.050)
    arm.return_to_origin()

    # At 80 steps/mm, two such jogs together produce one 0.0125 mm step.
    # G92 uses the commanded target. Status reports the actual steps.
    arm.jog(0.004, 0)
    arm.set_origin()
    assert arm.position() == (-0.004, 0)
    arm.jog(0.004, 0)
    assert arm.position() == pytest.approx((0.0085, 0), abs=0.00051)


def test_an_mks_label_cannot_bypass_an_interlock(
    simulator: Simulator, tmp_path: Path
) -> None:
    profile = (
        config_path(PCW)
        .read_text(encoding="utf-8")
        .replace(BOARD_NAMES[PCW], BOARD_NAMES[MKS])
    )
    simulator.profile = tmp_path / "config.yaml"
    simulator.profile.write_text(profile, encoding="utf-8")
    if simulator.port.device == PCW:
        with closing(StylusArm()) as arm:
            with pytest.raises(grbl.FirmwareMismatch, match="USB bridge"):
                arm.setup()
        # Without a recognized USB ID the physical gate must still veto
        # both the mislabeled Idle response and an automatic unlock.
        simulator.port.vid, simulator.port.pid = 0x0403, 0x6001
    with closing(StylusArm()) as arm:
        with pytest.raises(ProtocolError, match="MKS-DLC32"):
            arm.setup()
        arm.transport.send("M3S750")
        port = cast(serial.Serial, arm.ser)
        port.write(b"!$X\nM3S750\n")
        assert grbl_protocol.read_line(port, time.monotonic() + 3) == "ALARM:3"
        with pytest.raises(DeviceAlarm, match="explicit unlock"):
            arm.setup()
        assert arm.transport.query("$GD") == ["27 GPIO27 O0"]


def test_connect_releases_an_idle_but_energized_solenoid(arm: StylusArm) -> None:
    wire = arm.transport
    wire.send("M3 S750")
    assert "|FS:0,750" in wire.query_status()
    grbl.prepare_controller(wire.query, wire.query_status)
    assert "|FS:0,0" in wire.query_status()


def test_identity_after_a_stop_mid_command_keeps_the_board_locked(
    arm: StylusArm,
) -> None:
    arm.setup()
    arm.transport.send("M3 S500")
    port = cast(serial.Serial, arm.ser)
    port.write(b"G0X0.!")
    assert grbl_protocol.read_line(port, time.monotonic() + 3) == "ALARM:3"
    assert arm.transport.query("$I")[0].startswith("[VER:Paw ")
    status = arm.transport.query_status(startup=True)
    assert status.startswith("<Alarm|") and "|FS:0,0" in status


def test_reset_during_motion(board: str, arm: StylusArm) -> None:
    arm.setup()
    port = cast(serial.Serial, arm.ser)
    arm.rapid_to(25, -25, speed=60)
    assert grbl_protocol.query_status(port).startswith("<Run|")
    port.write(b"\x18")
    banner = grbl_protocol.read_line(port, time.monotonic() + 3)
    assert banner and banner.startswith("Grbl ")
    assert grbl_protocol.query_status(port, startup=True).startswith("<Alarm|")

    # Only MKS may auto-unlock. On PCW an explicit $X re-arms GPIO27.
    if board == PCW:
        with pytest.raises(DeviceAlarm, match="Alarm"):
            arm.setup()
        assert "27 GPIO27 O0" in arm.transport.query("$GD")
        arm.unlock()
        assert "27 GPIO27 O1" in arm.transport.query("$GD")
    arm.setup()
    assert arm.health()


def test_jog_script(
    board: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(grbl_jog, "configure_console", lambda *a, **kw: None)
    monkeypatch.setattr(sys, "argv", ["grbl_jog.py", "--dist", "1.25", "--loops", "1"])
    caplog.set_level(logging.INFO, logger=grbl_jog.log.name)
    assert grbl_jog.main() == 0
    assert "Final status: <Idle|WPos:0.000,0.000,0.000" in caplog.text


@pytest.mark.parametrize("keep_on", [False, True])
def test_solenoid_script(
    board: str,
    keep_on: bool,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(grbl_solenoid_test, "configure_console", lambda *a, **kw: None)
    args = ["grbl_solenoid_test.py", "--port", board]
    if keep_on:
        args += ["--keep-on", "0.01"]
    else:
        args += ["--taps", "1", "--gap", "0", "--hold", "0.125"]
    monkeypatch.setattr(sys, "argv", args)
    caplog.set_level(logging.DEBUG, logger=grbl_solenoid_test.log.name)
    assert grbl_solenoid_test.main() == 0
    assert "TX M3 S1000" in caplog.messages
    assert ("TX M3 S150" in caplog.messages) is not keep_on
    assert caplog.messages.count("TX M5") >= 3
    # The script deliberately suppresses failures during its final emergency M5.
    assert caplog.messages.count("RX ok") == sum(
        message.startswith("TX ") for message in caplog.messages
    )
