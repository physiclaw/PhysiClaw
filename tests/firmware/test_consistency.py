"""Check Paw's board profiles against the host and gantry."""

from pathlib import Path

import pytest
from ruamel.yaml import YAML

from firmware.esp32.bundle import config_path
from physiclaw.common.firmware import BOARD_NAMES
from physiclaw.core.hardware.arm import X_TRAVEL, Y_TRAVEL
from physiclaw.core.hardware.grbl import prepare_controller

REPO = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def profiles():
    return {board: YAML(typ="safe").load(config_path(board)) for board in BOARD_NAMES}


def test_board_profiles_match_flash_command(profiles):
    assert set(BOARD_NAMES) == {"mks-dlc32", "pcw-mc-01"}
    for board, label in BOARD_NAMES.items():
        assert config_path(board) == REPO / "firmware" / "config" / f"{board}.yaml"
        assert profiles[board]["board"] == label


@pytest.mark.parametrize("board", BOARD_NAMES)
def test_arm_checks_the_interlock_setting_on_both_profiles(profiles, board):
    config = profiles[board]
    pin = config.get("interlock", {}).get("arm_pin", "NO_PIN")
    replies = {
        "$I": ["[VER:Paw 1.0.0:]"],
        "$/board": [f"$/board={config['board']}"],
        "$/interlock/arm_pin": [f"$/interlock/arm_pin={pin}"],
    }
    if board == "pcw-mc-01":
        replies["$GD"] = ["27 GPIO27 O1"]
    prepare_controller(replies.pop, lambda: "<Idle|MPos:0,0,0|FS:0,0>")
    assert not replies


def test_both_profiles_match_the_gantry(profiles):
    for config in profiles.values():
        assert "CoreXY" in config["kinematics"]
        assert config["stepping"]["idle_ms"] == 600_000
        for axis, travel in (("x", X_TRAVEL), ("y", Y_TRAVEL)):
            settings = config["axes"][axis]
            assert settings["max_travel_mm"] == travel
            assert settings["steps_per_mm"] == 80
            assert settings["max_rate_mm_per_min"] == 10000
            assert settings["acceleration_mm_per_sec2"] == 1000


def test_both_profiles_match_the_solenoid_commands(profiles):
    for config in profiles.values():
        assert config["pwm"] == {"output_pin": "gpio.32", "pwm_hz": 1000}
        assert config["solenoid"] == {"max_strike_ms": 6000, "max_contact_ms": 30000}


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


def test_only_pcw_uses_the_interlock(profiles):
    assert "interlock" not in profiles["mks-dlc32"]
    config = profiles["pcw-mc-01"]
    assert config["interlock"] == {
        "arm_pin": "gpio.27",
        "idle_pin": "gpio.18",
        "alarm_pin": "gpio.19",
    }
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
