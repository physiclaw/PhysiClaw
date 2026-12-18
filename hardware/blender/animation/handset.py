"""Shared phone dimensions and display targets in workbench millimetres."""

from pathlib import Path

# The earpiece faces +Y. The left buttons clear the tall locating fence.
# Dimensions follow Apple's iPhone 16 Pro Max dimensional drawing, sheet 1.
CX, CY = -2.5, -17.15
WIDTH, HEIGHT, DEPTH = 77.58, 163.03, 8.25
SCREEN_W, SCREEN_H, SCREEN_R = 72.86, 158.31, 11.0
BED = 25.0
BACK = BED + 4.28
TOP = BACK + DEPTH
UPPER, LOWER = CY + HEIGHT / 2, CY - HEIGHT / 2

CRAB = Path(__file__).resolve().parents[2] / "documents/assets/icon/crab.svg"
ICON_Y = CY + (0.5 - 1224 / 2868) * SCREEN_H
ICON_W = SCREEN_W * 288 / 1320
# The first frame of chapter 02 fills the width of the phone on release.
SCREEN = (CX, CY, TOP)
PREVIEW_H = SCREEN_W * 9 / 16
