"""Model a TMC2209 stepper driver on a StepStick carrier.

The underside of the carrier PCB is at Z = 0. Two rows of eight pins run
along X and extend through the spacers toward -Z. The ``mount`` joint lies
on the lower face of the spacers, where they rest on the board sockets.
The carrier and board use the same pin and row pitches from ``_fits``.

Run from the repo root:

    uv run --group cad python -m hardware.parts.standard.tmc2209
"""

from build123d import (
    MM,
    Align,
    Box,
    BuildPart,
    Color,
    Compound,
    Cone,
    GridLocations,
    Location,
    Locations,
    Part,
    Plane,
    RigidJoint,
)

from hardware.parts._fits import (
    DRIVER_PIN_PROTRUSION,
    DRIVER_PINS_PER_ROW,
    DRIVER_ROW_PITCH,
    DRIVER_SPACER_HEIGHT,
    HDR_PITCH,
)
from hardware.parts.base import BaseStandardPart, built_part

# ── Carrier PCB ───────────────────────────────────────────────────────────────
carrier_x = 20.32 * MM  # along the 8-pin rows
carrier_y = 15.24 * MM  # across the rows
carrier_th = 1.6 * MM

# ── Pins (2×8 male headers) ───────────────────────────────────────────────────
pin_w = 0.64 * MM  # square header pin
pin_protrude = DRIVER_PIN_PROTRUSION * MM  # total length below the carrier
pin_stickout = 0.6 * MM  # pin length above the solder joint
pin_rows = 2
pin_cols = DRIVER_PINS_PER_ROW

# One plastic spacer supports each row of pins below the carrier.
hdr_strip_len = pin_cols * HDR_PITCH
hdr_strip_w = HDR_PITCH
hdr_plastic_h = DRIVER_SPACER_HEIGHT * MM

# Each solder joint is a truncated cone on the top face.
solder_base_r = 1.0 * MM
solder_tip_r = 0.55 * MM
solder_h = 0.9 * MM

# Exposed thermal pad under the driver chip.
pad_x, pad_y, pad_h = 9 * MM, 7 * MM, 0.1 * MM

# Colors (black solder mask, black header plastic, silver metal, gold pad).
COL_PCB = Color(0.08, 0.08, 0.09)
COL_PLASTIC = Color(0.05, 0.05, 0.06)
COL_METAL = Color(0.75, 0.75, 0.78)
COL_PAD = Color(0.83, 0.68, 0.21)

# Locations shared by the pins and their top-face solder joints.
_PIN_GRID = (HDR_PITCH, DRIVER_ROW_PITCH, pin_cols, pin_rows)


def _carrier() -> Part:
    with BuildPart() as p:
        Box(
            carrier_x,
            carrier_y,
            carrier_th,
            align=(Align.CENTER, Align.CENTER, Align.MIN),
        )
    return built_part(p)


def _pad() -> Part:
    """Exposed gold thermal pad on the top face."""
    with BuildPart() as p:
        with Locations(Plane.XY.offset(carrier_th)):
            Box(pad_x, pad_y, pad_h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return built_part(p)


def _pins() -> Part:
    """Extend the pins from above the solder joints through the carrier."""
    pin_top = carrier_th + solder_h + pin_stickout
    with BuildPart() as p:
        with Locations(Plane.XY.offset(pin_top)):
            with GridLocations(*_PIN_GRID):
                Box(
                    pin_w,
                    pin_w,
                    pin_top + pin_protrude,
                    align=(Align.CENTER, Align.CENTER, Align.MAX),
                )
    return built_part(p)


def _header_plastic() -> Part:
    """Black plastic spacer strip per pin row, on the carrier underside."""
    with BuildPart() as p:
        with Locations((0, -DRIVER_ROW_PITCH / 2, 0), (0, DRIVER_ROW_PITCH / 2, 0)):
            Box(
                hdr_strip_len,
                hdr_strip_w,
                hdr_plastic_h,
                align=(Align.CENTER, Align.CENTER, Align.MAX),
            )
    return built_part(p)


def _solder() -> Part:
    with BuildPart() as p:
        with Locations(Plane.XY.offset(carrier_th)):
            with GridLocations(*_PIN_GRID):
                Cone(
                    solder_base_r,
                    solder_tip_r,
                    solder_h,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                )
    return built_part(p)


class Tmc2209(BaseStandardPart):
    def _build(self) -> Compound:
        pins = _pins()
        parts = [
            ("carrier", _carrier().cut(pins), COL_PCB),
            ("pad", _pad(), COL_PAD),
            ("plastic", _header_plastic().cut(pins), COL_PLASTIC),
            ("pins", pins, COL_METAL),
            ("solder", _solder().cut(pins), COL_METAL),
        ]
        children = []
        for label, part, color in parts:
            part.color = color
            part.label = label
            children.append(part)

        module = Compound(label="Tmc2209", children=children)

        RigidJoint(
            "mount", to_part=module, joint_location=Location((0, 0, -hdr_plastic_h))
        )
        return module


if __name__ == "__main__":
    Tmc2209().export()
