"""Board-specific regressions for the ESP32-C3 circuit and its reference planes."""

import pytest


@pytest.fixture(scope="module")
def r5(load_board):
    pytest.importorskip("shapely", reason="Use make pcb-check for the CAD dependencies")
    return load_board("PCW-MC-R5")


def test_circuit(r5):
    from tests.pcb import r5_circuit

    r5_circuit.check_wiring(r5)
    r5_circuit.check_clock(r5)
    r5_circuit.check_usb_lengths(r5)


def test_thermal_holes(r5):
    from tests.pcb import r5_circuit

    r5_circuit.check_thermal_holes(r5)


def test_returns_and_power_distribution(r5):
    from tests.pcb import r5_planes

    r5_planes.check_planes(r5)
