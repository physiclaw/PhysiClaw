"""Board-specific regressions for the ESP32-C3 circuit and its reference planes."""

import pytest

from pcb.build import ROOT
from pcb.tools.kicad_board import children, read_kicad, values


@pytest.fixture(scope="module")
def r5(load_board):
    pytest.importorskip("shapely", reason="Use make pcb-check for the CAD dependencies")
    return load_board("PCW-MC-R5")


def test_circuit(r5):
    from tests.pcb import r5_circuit

    r5_circuit.check_wiring(r5)
    r5_circuit.check_clock(r5)


def test_mcu_flash_pins(r5):
    """The FH4 exposes six flash signals even though all six pads are unwired."""
    from tests.pcb.r5_circuit import IC_PINS

    cad = ROOT / r5.name / "kicad"
    sheet = read_kicad(cad / "schematics/02-mcu.kicad_sch")
    library = read_kicad(cad / "libraries/Physiclaw.kicad_sym")
    mpn, functions = IC_PINS["U3"]
    symbol = "MCU_Espressif_" + mpn.replace("-", "_")
    flash = {str(n): pin for n, pin in enumerate(functions.split()[18:24], 19)}
    for source, name in (
        (library, symbol),
        (values(sheet, "lib_symbols"), "Physiclaw:" + symbol),
    ):
        (mcu,) = (s for s in children(source, "symbol") if s[1] == name)
        pins = {
            values(pin, "number")[0]: values(pin, "name")[0]
            for unit in children(mcu, "symbol")
            for pin in children(unit, "pin")
        }
        assert {n: pins[n] for n in flash} == flash

    (u3,) = (node for node, part in r5.footprint_items() if part.ref == "U3")
    pads = {pad[1]: pad for pad in children(u3, "pad")}
    for number, signal in flash.items():
        assert values(pads[number], "pinfunction") == [f"{signal}_{number}"]


def test_thermal_holes(r5):
    from tests.pcb import r5_circuit

    r5_circuit.check_thermal_holes(r5)


def test_returns_and_power_distribution(r5):
    from tests.pcb import r5_planes

    r5_planes.check_planes(r5)
