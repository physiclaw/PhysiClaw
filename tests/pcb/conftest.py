"""Shared PCB test data."""

from pathlib import Path

import pytest

from pcb.tools.board_data import read_catalog
from pcb.tools.kicad_board import Board

PCB = Path(__file__).resolve().parents[2] / "pcb"


@pytest.fixture(scope="session")
def pcb_catalog():
    return read_catalog(PCB / "jlc-parts.csv")


@pytest.fixture(scope="session")
def pcb_board():
    """Parse the board once for read-only geometry and rendering tests."""
    return Board(PCB / "kicad/PCW-MC-01.kicad_pcb")
