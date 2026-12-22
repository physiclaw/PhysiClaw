"""Build the desktop simulator once for all serial tests."""

from pathlib import Path

import pytest

from firmware.esp32.bundle import build_simulator


@pytest.fixture(scope="session")
def simulator_binary() -> Path:
    return build_simulator()
