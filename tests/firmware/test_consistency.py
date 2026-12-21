"""Check both firmware profiles against the builder, CLI and gantry."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from ruamel.yaml import YAML

from firmware import firmware
from physiclaw.cli import _flash_layout
from physiclaw.cli.flash import BOARD_NAMES, FLASH_LAYOUT
from physiclaw.core.hardware.arm import X_TRAVEL, Y_TRAVEL
from physiclaw.core.hardware.grbl import prepare_controller
from physiclaw.core.hardware.solenoid import Solenoid
from tests.flash_helpers import (
    COREDUMP,
    checksummed_table,
    extra_partitions,
    flash_table,
    partition,
    upstream_table,
)

REPO = Path(__file__).resolve().parents[2]


def test_build_paths_are_inside_firmware_output():
    assert firmware.OUTPUT_DIR == REPO / "firmware/output"
    assert firmware.CACHE_DIR == firmware.OUTPUT_DIR / ".cache"
    assert firmware.DEFAULT_OUTPUT == firmware.OUTPUT_DIR / "fluidnc.zip"


def test_builder_and_cli_agree_on_flash_layout():
    assert firmware.FLASH_SIZE == _flash_layout.FLASH_SIZE
    assert firmware.LFS_BLOCK_SIZE == _flash_layout.SECTOR_SIZE
    assert firmware.FLASH_OFFSETS == _flash_layout.FLASH_OFFSETS
    assert FLASH_LAYOUT == [
        ("0x1000", "bootloader.bin"),
        ("0x8000", "partitions.bin"),
        ("0xe000", "boot_app0.bin"),
        ("0x10000", "firmware.bin"),
        ("0x3d0000", "littlefs.bin"),
    ]


@pytest.mark.parametrize("app_size", [0x1000, 0x1E0000])
def test_builder_and_cli_agree_on_image_limits(app_size):
    table = flash_table(app_size=app_size)
    expected = {
        "bootloader.bin": 0x7000,
        "partitions.bin": 0x1000,
        "boot_app0.bin": 0x2000,
        "firmware.bin": app_size,
        "littlefs.bin": 0x20000,
    }
    for data in (
        table,
        checksummed_table(table),
        flash_table(app_size=app_size, fs_label=b"littlefs"),
    ):
        assert (
            firmware.image_capacities(data)
            == _flash_layout.image_capacities(data)
            == expected
        )


@settings(derandomize=True, max_examples=30)
@given(order=st.permutations(range(6)), tail=st.binary(min_size=1, max_size=31))
def test_partition_order_does_not_matter_and_partial_records_are_rejected(order, tail):
    table = flash_table()
    reordered = b"".join(table[i * 32 : (i + 1) * 32] for i in order)
    for validate in (firmware.image_capacities, _flash_layout.image_capacities):
        assert validate(reordered) == validate(table)
        with pytest.raises(ValueError, match="partition"):
            validate(reordered + tail)


# Leave room after the first OTA slot to isolate individual record errors.
_SMALL_APP_TABLE = flash_table(app_size=0x1000)


def test_esp32_needs_an_end_marker_within_the_first_3_kib():
    # Of the 96 slots, a checksummed table needs two for the MD5 and end marker.
    full = _SMALL_APP_TABLE + extra_partitions(90)
    assert len(full) == 0xC00
    for validate in (firmware.image_capacities, _flash_layout.image_capacities):
        assert validate(checksummed_table(full[:-64])) == validate(_SMALL_APP_TABLE)
        for invalid in (full, checksummed_table(full[:-32]), full + b"\xff" * 32):
            with pytest.raises(ValueError, match="partition"):
                validate(invalid)


@pytest.mark.parametrize(
    "table",
    [
        pytest.param(b"", id="empty"),
        pytest.param(b"\xaaP" * 15, id="truncated"),
        pytest.param(partition()[:-1], id="partial-record"),
        pytest.param(b"\xff" * 32 + partition(), id="end-marker"),
        pytest.param(partition(subtype=0), id="wrong-type"),
        pytest.param(flash_table() + b"\xeb\xeb" + bytes(30), id="checksum"),
        pytest.param(
            checksummed_table(flash_table(), after_md5=COREDUMP), id="record-after-md5"
        ),
        pytest.param(
            checksummed_table(flash_table(), after_md5=b"\xeb\xeb" + bytes(30)),
            id="second-md5",
        ),
        pytest.param(flash_table(fs_label=b"custom"), id="unmountable-filesystem"),
        pytest.param(
            flash_table(coredump=partition(1, 3, 0x3F0000, 0x10000, b"littlefs")),
            id="coredump-shadows-filesystem",
        ),
        pytest.param(flash_table(app_offset=0x20000, app_size=0x1D0000), id="moved"),
        pytest.param(flash_table(app_size=0x1F0000), id="overlap"),
        pytest.param(flash_table(fs_size=0x1F000), id="short-filesystem"),
        pytest.param(upstream_table(), id="unsplit-filesystem"),
        pytest.param(flash_table(coredump=b""), id="missing-coredump"),
        pytest.param(
            flash_table(coredump=partition(1, 2, 0x3F0000, 0x10000)), id="wrong-subtype"
        ),
        pytest.param(
            flash_table(coredump=partition(1, 3, 0x3F0000, 0xF000)), id="short-coredump"
        ),
        pytest.param(
            flash_table(coredump=partition(1, 3, 0x3EF000, 0x10000)),
            id="moved-coredump",
        ),
        pytest.param(flash_table() + COREDUMP, id="duplicate-coredump"),
        pytest.param(flash_table(fs_size=0x30000), id="coredump-overlaps-filesystem"),
        pytest.param(
            _SMALL_APP_TABLE + partition(1, 3, 0x20000, 0x10000), id="stray-coredump"
        ),
        pytest.param(flash_table(fs_size=0x40000), id="outside-flash"),
        pytest.param(flash_table() + partition(), id="duplicate-filesystem"),
        pytest.param(flash_table()[:32] + flash_table()[64:], id="missing-ota-data"),
        pytest.param(flash_table()[:64] + flash_table()[96:], id="missing-app"),
        pytest.param(
            _SMALL_APP_TABLE + partition(1, 2, 0x8000, 0x1000), id="reserved-flash"
        ),
        pytest.param(_SMALL_APP_TABLE + partition(1, 2, 0x11000, 0), id="zero-size"),
        pytest.param(
            _SMALL_APP_TABLE + partition(1, 2, 0x11001, 0x1000), id="unaligned-offset"
        ),
        pytest.param(
            _SMALL_APP_TABLE + partition(1, 2, 0x11000, 1), id="unaligned-size"
        ),
        pytest.param(
            _SMALL_APP_TABLE + partition(0, 0x10, 0x20000, 0x1000), id="duplicate-app"
        ),
        pytest.param(
            _SMALL_APP_TABLE + partition(1, 0, 0x20000, 0x1000), id="duplicate-ota-data"
        ),
    ],
)
def test_builder_and_cli_reject_incompatible_partitions(table):
    for validate in (firmware.image_capacities, _flash_layout.image_capacities):
        with pytest.raises(ValueError, match="partition"):
            validate(table)


@pytest.mark.parametrize("name", firmware.FLASH_OFFSETS)
@pytest.mark.parametrize("empty", [True, False], ids=["empty", "oversize"])
def test_builder_and_cli_reject_invalid_image_sizes(name, empty):
    table = flash_table()
    capacities = firmware.image_capacities(table)
    data = b"" if empty else bytes(capacities[name] + 1)
    with pytest.raises(ValueError, match=name):
        firmware.validate_image_sizes({name: data}, capacities)
    with pytest.raises(ValueError, match=name):
        _flash_layout.validate_images({"partitions.bin": table, name: data})


@pytest.fixture(scope="module")
def profiles():
    return {
        board: YAML(typ="safe").load(firmware.config_path(board))
        for board in BOARD_NAMES
    }


def test_board_profiles_match_flash_command(profiles):
    assert firmware.BOARD_NAMES == BOARD_NAMES
    assert set(BOARD_NAMES) == {"mks-dlc32", "pcw-mc-01"}
    assert {"config.yaml", "littlefs.bin"}.isdisjoint(firmware.ORDER)
    for board, label in BOARD_NAMES.items():
        path = REPO / "firmware" / board / "config.yaml"
        assert firmware.config_path(board) == path
        assert profiles[board]["board"] == label
        assert f"{board}/config.yaml" in firmware.ORDER
        assert f"{board}/littlefs.bin" in firmware.ORDER


def test_arm_recognizes_both_shipped_board_labels_and_checks_only_the_pcw_gate(
    profiles,
):
    for key, config in profiles.items():
        replies = {
            "$I": ["[VER:4.1 FluidNC v4.1.1 (esp32-noradio) :]"],
            "$/board": [f"$/board={config['board']}"],
        }
        if key == "pcw-mc-01":
            pin = config["user_outputs"]["digital0_pin"]
            replies["$/user_outputs/digital0_pin"] = [
                f"$/user_outputs/digital0_pin={pin}"
            ]
            replies["$GD"] = ["27 GPIO27 O1"]
        prepare_controller(replies.pop, lambda: "<Idle>")
        assert not replies


def test_both_profiles_match_the_gantry(profiles):
    for config in profiles.values():
        assert "CoreXY" in config["kinematics"]
        assert config["stepping"]["idle_ms"] == 8000
        assert config["start"]["must_home"] is False
        for axis, travel in (("x", X_TRAVEL), ("y", Y_TRAVEL)):
            settings = config["axes"][axis]
            assert settings["max_travel_mm"] == travel
            assert settings["steps_per_mm"] == 80
            assert settings["max_rate_mm_per_min"] == 10000
            assert settings["acceleration_mm_per_sec2"] == 1000


def test_both_profiles_match_the_solenoid_commands(profiles):
    for config in profiles.values():
        pwm = config["PWM"]
        assert pwm["output_pin"] == "gpio.32"
        assert pwm["pwm_hz"] == 1000
        assert pwm["speed_map"] == f"0=0% {Solenoid.PWM_MAX}=100%"
        assert pwm["s0_with_disable"] is True
        assert pwm["off_on_alarm"] is True
        assert pwm.get("spinup_ms", 0) == pwm.get("spindown_ms", 0) == 0


def test_mks_uses_the_dlc32_i2s_bus(profiles):
    config = profiles["mks-dlc32"]
    assert config["stepping"]["engine"] == "I2S_STATIC"
    assert config["i2so"] == {
        "bck_pin": "gpio.16",
        "data_pin": "gpio.21",
        "ws_pin": "gpio.17",
    }
    assert config["axes"]["shared_stepper_disable_pin"] == "I2SO.0"
    for axis, step, direction in (("x", 1, 2), ("y", 5, 6)):
        driver = config["axes"][axis]["motor0"]["stepstick"]
        assert driver["step_pin"] == f"I2SO.{step}"
        assert driver["direction_pin"] == f"I2SO.{direction}:low"


def test_pcw_enables_the_gate_with_outputs_off_after_reset_or_unlock(profiles):
    config = profiles["pcw-mc-01"]
    assert config["user_outputs"]["digital0_pin"] == "gpio.27"
    macros = config["macros"]
    assert macros["after_reset"] == macros["after_unlock"] == "M5&$MD&M64 P0"
    assert config["axes"]["shared_stepper_disable_pin"] == "gpio.13:high"


def test_pcw_uses_dedicated_driver_pins(profiles):
    config = profiles["pcw-mc-01"]
    assert config["stepping"]["engine"] == "RMT"
    assert "i2so" not in config
    assert config["uart1"]["txd_pin"] == "gpio.17"
    assert config["uart1"]["rxd_pin"] == "gpio.16"
    for axis, address, step, direction in (("x", 0, 25, 26), ("y", 1, 21, 22)):
        driver = config["axes"][axis]["motor0"]["tmc_2209"]
        assert driver["uart_num"] == 1
        assert driver["addr"] == address
        assert driver["microsteps"] == 16
        assert driver["r_sense_ohms"] == 0.1
        assert driver["step_pin"] == f"gpio.{step}"
        assert driver["direction_pin"] == f"gpio.{direction}:low"
