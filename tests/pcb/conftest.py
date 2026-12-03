"""Shared PCB test data."""

from pathlib import Path

import pytest

from pcb.tools.kicad_board import Board


@pytest.fixture(scope="session")
def pcb_board():
    """Parse the board once for read-only geometry and rendering tests."""
    return Board(Path(__file__).resolve().parents[2] / "pcb/kicad/PCW-MC-01.kicad_pcb")
