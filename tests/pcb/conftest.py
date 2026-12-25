"""Shared PCB test data."""

from functools import cache

import pytest

from pcb import build
from pcb.tools.board_data import read_catalog
from pcb.tools.kicad_board import Board


@pytest.fixture(scope="session")
def pcb_catalog():
    return read_catalog(build.ROOT / "PCW-MC-01/jlc-parts.csv")


@pytest.fixture(scope="session")
def load_board():
    """Parse only the requested projects, once each for read-only checks."""

    @cache
    def load(name: str) -> Board:
        return Board(build.ROOT / name / "kicad" / f"{name}.kicad_pcb")

    return load


@pytest.fixture(scope="session")
def pcb_board(load_board):
    return load_board("PCW-MC-01")
