"""Model the MKS DLC32 V2.1 board and its main connectors for assembly views.

The 90 × 70 mm board is centered in XY with its underside at Z = 0.
The motor headers sit along the +Y edge. The USB and power ports face -Y.
The four M3 holes match the holder's 82 × 62 mm standoff pattern.
Connector bodies, pins and cavities use simplified geometry.

Run from the repo root:

    uv run --group cad python -m hardware.parts.standard.board
"""

from build123d import (
    MM,
    Align,
    Axis,
    Box,
    BuildLine,
    BuildPart,
    BuildSketch,
    Color,
    Compound,
    Cylinder,
    FontStyle,
    GridLocations,
    Hole,
    Location,
    Locations,
    Mode,
    Part,
    Plane,
    Polyline,
    RigidJoint,
    Text,
    available_fonts,
    chamfer,
    extrude,
    fillet,
    make_face,
)

from hardware.parts._fits import (
    DRIVER_PIN_INSERTION,
    DRIVER_PINS_PER_ROW,
    DRIVER_ROW_PITCH,
    HDR_PITCH,
    M3_NORMAL,
    PCB_HOLE_PITCH,
)
from hardware.parts.base import BaseStandardPart, built_part

# ── PCB ───────────────────────────────────────────────────────────────────────
board_x = 90 * MM  # long axis (left↔right, X)
board_y = 70 * MM  # short axis (front↔back, Y)
pcb_th = 1.6 * MM  # standard PCB thickness
corner_r = 3 * MM  # rounded PCB corners
edge_tol = 0.5 * MM  # fuzz for matching corner edges by center

hole_pitch_x, hole_pitch_y = PCB_HOLE_PITCH
hole_dia = M3_NORMAL

# Silkscreen-style board label, engraved into an empty strip of the top
# face (above the USB port, below the bulk cap, left of the ESP32).
label_text = "MKS DLC32 V2.1"
label_size = 3.0 * MM  # cap height
label_depth = 0.5 * MM  # engrave depth
label_cx = 24 * MM  # center X
label_cy = -17 * MM  # center Y


def _label_font() -> str:
    """Choose an installed sans-serif font so OCCT can engrave the label."""
    installed = {
        font.name for font in available_fonts() if FontStyle.REGULAR in font.styles
    }
    for name in ("Arial", "Liberation Sans", "DejaVu Sans", "Noto Sans", "Helvetica"):
        if name in installed:
            return name
    raise RuntimeError(
        "The controller-board label needs a regular sans-serif font. "
        "Install Arial, Liberation Sans, DejaVu Sans, Noto Sans or Helvetica "
        "and rerun the hardware build."
    )


XH_PITCH = 2.54 * MM  # Board-side motor connectors
HDR_HEIGHT = 8.5 * MM  # female-header (driver-slot) height above the PCB

# Colors (visual aid in STEP viewers; the SVG render pipeline ignores them).
COL_PCB = Color(0.05, 0.32, 0.13)  # green solder mask
COL_BLACK = Color(0.10, 0.10, 0.12)  # plastic connector bodies / caps
COL_METAL = Color(0.62, 0.64, 0.66)  # USB shield / ESP32 RF can
COL_BLUE = Color(0.10, 0.22, 0.60)  # screw terminal
COL_RED = Color(0.70, 0.10, 0.10)  # DIP switches


def hole_locations(z: float = 0) -> list[tuple[float, float, float]]:
    """The four corner mounting-hole (x, y) centers, lifted to height z."""
    return [
        (sx, sy, z)
        for sx in (-hole_pitch_x / 2, hole_pitch_x / 2)
        for sy in (-hole_pitch_y / 2, hole_pitch_y / 2)
    ]


# ── Component builders (canonical orientation, base on z = 0) ──────────────────
def _xh_header(n: int) -> Part:
    """Build a top-entry motor header with ``n`` pins along X."""
    span = (n - 1) * XH_PITCH
    length = span + 4.9 * MM
    width = 5.75 * MM
    h = 6.0 * MM
    floor = 1.5 * MM
    with BuildPart() as p:
        Box(length, width, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0, 0, h)):
            Box(
                span + 1.5 * MM,
                width - 1.5 * MM,
                h - floor,
                align=(Align.CENTER, Align.CENTER, Align.MAX),
                mode=Mode.SUBTRACT,
            )
        # The pins start on the cavity floor and end just below the rim.
        with Locations((0, 0, floor)):
            with GridLocations(XH_PITCH, 0, n, 1):
                Box(
                    0.64 * MM,
                    0.64 * MM,
                    4.0 * MM,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                )
    return built_part(p)


def _female_header(n: int) -> Part:
    """Build one row of driver sockets as deep as the exposed carrier pins."""
    span = (n - 1) * HDR_PITCH
    length = span + HDR_PITCH
    h = HDR_HEIGHT
    with BuildPart() as p:
        Box(length, HDR_PITCH, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
        with Locations((0, 0, h)):
            with GridLocations(HDR_PITCH, 0, n, 1):
                Box(
                    1.0 * MM,
                    1.0 * MM,
                    DRIVER_PIN_INSERTION * MM,
                    align=(Align.CENTER, Align.CENTER, Align.MAX),
                    mode=Mode.SUBTRACT,
                )
    return built_part(p)


def _dc_jack() -> Part:
    """Build a DC-005 jack with an 8 mm diameter recess opening toward -Y."""
    width, length, height = 9.0 * MM, 14.0 * MM, 11.0 * MM
    depth = 9.0 * MM
    with BuildPart() as p:
        Box(width, length, height, align=(Align.CENTER, Align.CENTER, Align.MIN))
        front = Plane(
            origin=(0, -length / 2, height / 2), x_dir=(1, 0, 0), z_dir=(0, 1, 0)
        )
        with Locations(front):
            Cylinder(
                8.0 / 2 * MM,
                depth,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
                mode=Mode.SUBTRACT,
            )
            # The center pin meets the back wall of the recess.
            Cylinder(2.1 / 2 * MM, depth, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return built_part(p)


def _usb_b() -> Part:
    """Build a USB Type-B receptacle with beveled upper corners facing -Y."""
    width, length, height = 12.0 * MM, 16.4 * MM, 11.0 * MM
    op_w, op_h = 8.0 * MM, 8.0 * MM  # opening width / height
    bevel = 2.2 * MM  # top-corner chamfer
    depth = 9.0 * MM  # opening cut depth into the shell
    cz = height / 2  # opening vertical center
    with BuildPart() as p:
        Box(width, length, height, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Map local +Y to world +Z to put the bevels at the top of the opening.
        front = Plane(origin=(0, -length / 2, cz), x_dir=(-1, 0, 0), z_dir=(0, 1, 0))
        with BuildSketch(front):
            with BuildLine():
                Polyline(
                    (-op_w / 2, -op_h / 2),
                    (op_w / 2, -op_h / 2),
                    (op_w / 2, op_h / 2 - bevel),
                    (op_w / 2 - bevel, op_h / 2),
                    (-op_w / 2 + bevel, op_h / 2),
                    (-op_w / 2, op_h / 2 - bevel),
                    close=True,
                )
            make_face()
        extrude(amount=depth, mode=Mode.SUBTRACT)
        # The contact tongue spans the opening depth to meet the back wall.
        tongue = Plane(
            origin=(0, -length / 2, cz + op_h / 2 - 2.0 * MM),
            x_dir=(1, 0, 0),
            z_dir=(0, 1, 0),
        )
        with Locations(tongue):
            Box(
                5.0 * MM,
                1.6 * MM,
                depth,
                align=(Align.CENTER, Align.CENTER, Align.MIN),
            )
    return built_part(p)


def _screw_terminal(poles: int = 2, pitch: float = 5.08 * MM) -> Part:
    """KF301-style PCB screw terminal, ``poles`` ways (poles along Y).

    Body ~7.5 (X) × span+5 (Y) × 9 (Z). Wire-entry bores face -X; screw
    heads sit on top.
    """
    span = (poles - 1) * pitch
    width, length, height = 7.5 * MM, span + 5.0 * MM, 9.0 * MM
    screw_r, screw_h = 2.0 * MM, 2.0 * MM  # raised clamp-screw heads
    slot_w, slot_depth = 0.7 * MM, 1.0 * MM  # flat-head screwdriver slot
    with BuildPart() as p:
        Box(width, length, height, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Wire-entry bores facing -X (one per pole).
        side = Plane(
            origin=(-width / 2, 0, height * 0.4), x_dir=(0, 1, 0), z_dir=(1, 0, 0)
        )
        with Locations(side):
            with GridLocations(pitch, 0, poles, 1):
                Cylinder(
                    3.0 / 2 * MM,
                    5.0 * MM,
                    align=(Align.CENTER, Align.CENTER, Align.MIN),
                    mode=Mode.SUBTRACT,
                )
        # Raised cylindrical screw heads on the top face, one per pole.
        with Locations((0, 0, height)):
            with GridLocations(0, pitch, 1, poles):
                Cylinder(
                    screw_r, screw_h, align=(Align.CENTER, Align.CENTER, Align.MIN)
                )
        # Straight screwdriver slot across the top of each screw head.
        with Locations((0, 0, height + screw_h)):
            with GridLocations(0, pitch, 1, poles):
                Box(
                    2 * screw_r,
                    slot_w,
                    slot_depth,
                    align=(Align.CENTER, Align.CENTER, Align.MAX),
                    mode=Mode.SUBTRACT,
                )
    return built_part(p)


def _esp32(side: float, notch: float) -> Part:
    """ESP32-WROOM-32 module — a square RF-shielded can with a small square
    notch removed from its bottom-right corner (board +X / -Y after
    placement), matching how the module reads on the board."""
    h = 3.1 * MM
    with BuildPart() as p:
        Box(side, side, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
        # Bottom-right corner notch (+X, -Y corner in the canonical frame).
        with Locations((side / 2, -side / 2, 0)):
            Box(
                notch,
                notch,
                h,
                align=(Align.MAX, Align.MIN, Align.MIN),
                mode=Mode.SUBTRACT,
            )
    return built_part(p)


def _dip3() -> Part:
    """Body of the 3-position microstep DIP switch."""
    body_l, body_w, body_h = 10.0 * MM, 4.0 * MM, 3.0 * MM
    with BuildPart() as p:
        Box(body_l, body_w, body_h, align=(Align.CENTER, Align.CENTER, Align.MIN))
    return built_part(p)


def _cap(dia: float, h: float) -> Part:
    """Radial electrolytic capacitor (can), base on z = 0."""
    with BuildPart() as p:
        Cylinder(dia / 2, h, align=(Align.CENTER, Align.CENTER, Align.MIN))
        top = p.faces().sort_by(Axis.Z)[-1]
        chamfer(top.edges(), length=0.5 * MM)
    return built_part(p)


# ── Layout (board-frame placement of each component) ──────────────────────────
# Motor connectors: XH 4-pin, packed along the +Y edge.
MOTOR_X = (-31 * MM, -17.5 * MM, -4 * MM, 9.5 * MM)  # X centers (X, Y1, Y2, Z)
MOTOR_Y = 27 * MM  # Y center, inboard of the +Y corner holes

# Stepper-driver slots: each is 2× 1×8 female headers, pins running along Y,
# the two rows ``DRIVER_ROW_PITCH`` apart along X. One DIP-3 below each.
DRIVER_X = (-29 * MM, -11 * MM, 5 * MM)  # X centers of the three slots
DRIVER_Y = 12 * MM  # Y center of the socket pair
DIP_Y = -1 * MM  # microstep DIP just below each slot

# ESP32 module: square can, right face up against the board's right edge.
esp_side = 22 * MM
esp_notch = 4 * MM  # bottom-right corner cut-out
esp_margin = 2.5 * MM  # gap from the +X board edge
esp_cx = board_x / 2 - esp_margin - esp_side / 2
esp_cy = 4 * MM  # vertical center

# Electrolytic capacitors: one 100 µF per driver (nestled between its two
# socket rows) plus the bulk power-section caps. (cx, cy, dia, h). Heights
# stay below the driver-slot sockets so no can stands proud.
cap_h = HDR_HEIGHT - 0.5 * MM
CAPS = [
    (-29 * MM, 18 * MM, 8 * MM, cap_h),  # 100 µF 35 V — driver X
    (-11 * MM, 18 * MM, 8 * MM, cap_h),  # 100 µF 35 V — driver Y
    (5 * MM, 18 * MM, 8 * MM, cap_h),  # 100 µF 35 V — driver Z
    (-2 * MM, -8 * MM, 10 * MM, cap_h),  # 220 µF 16 V — bulk
    (-20 * MM, -8 * MM, 8 * MM, cap_h),  # 100 µF 35 V — power section
]


class MksBoard(BaseStandardPart):
    def _build(self) -> Compound:
        children = []

        # ── PCB ───────────────────────────────────────────────────────────────
        with BuildPart() as pcb:
            Box(board_x, board_y, pcb_th, align=(Align.CENTER, Align.CENTER, Align.MIN))
            corners = [
                e
                for e in pcb.edges().filter_by(Axis.Z)
                if abs(abs(e.center().X) - board_x / 2) < edge_tol
                and abs(abs(e.center().Y) - board_y / 2) < edge_tol
            ]
            fillet(corners, radius=corner_r)
            with Locations(*hole_locations(pcb_th)):
                Hole(radius=hole_dia / 2)
            # Engrave the board label into the top face.
            with BuildSketch(Plane.XY.offset(pcb_th)):
                with Locations((label_cx, label_cy)):
                    Text(label_text, font_size=label_size, font=_label_font())
            extrude(amount=-label_depth, mode=Mode.SUBTRACT)
        pcb_part = built_part(pcb)
        pcb_part.color = COL_PCB
        pcb_part.label = "pcb"
        children.append(pcb_part)

        def place(
            part: Part,
            x: float,
            y: float,
            rz: float = 0,
            color: Color | None = None,
            label: str = "",
        ) -> None:
            moved = part.moved(Location((x, y, pcb_th), (0, 0, rz)))
            if color is not None:
                moved.color = color
            moved.label = label
            children.append(moved)

        # ── Motor connectors (XH 4-pin) along the +Y edge ─────────────────────
        xh4 = _xh_header(4)
        for x, lbl in zip(
            MOTOR_X, ("X-Motor", "Y1-Motor", "Y2-Motor", "Z-Motor"), strict=True
        ):
            place(xh4, x, MOTOR_Y, color=COL_BLACK, label=lbl)

        # ── Stepper-driver slots (2× 1×8 female headers) + DIP switches ───────
        socket = _female_header(DRIVER_PINS_PER_ROW)
        dip = _dip3()
        for dx in DRIVER_X:
            for off in (-DRIVER_ROW_PITCH / 2, DRIVER_ROW_PITCH / 2):
                place(
                    socket,
                    dx + off,
                    DRIVER_Y,
                    rz=90,
                    color=COL_BLACK,
                    label="driver_slot",
                )
            place(dip, dx, DIP_Y, color=COL_RED, label="dip3")

        # ── ESP32-WROOM-32 (the "chip") — right edge, square, corner-notched ──
        place(
            _esp32(esp_side, esp_notch), esp_cx, esp_cy, color=COL_METAL, label="esp32"
        )

        # ── Bottom-edge power / data ──────────────────────────────────────────
        place(
            _dc_jack(), -23 * MM, -30 * MM, color=COL_BLACK, label="dc_input"
        )  # 12/24 V in
        place(_usb_b(), -8 * MM, -28.8 * MM, color=COL_METAL, label="usb_pc")  # USB-PC

        # ── CNC principal-axis (spindle) screw terminal, left edge ────────────
        # Sits low on the left edge, clear of the first driver slot above it.
        place(_screw_terminal(2), -40 * MM, -6 * MM, color=COL_BLUE, label="spindle")

        # ── Electrolytic capacitors ───────────────────────────────────────────
        for cx, cy, dia, h in CAPS:
            place(_cap(dia, h), cx, cy, color=COL_BLACK, label="cap")

        board = Compound(label="MksBoard", children=children)

        # Placement reference: board center on the bottom (mounting) face.
        RigidJoint("mount", to_part=board, joint_location=Location((0, 0, 0)))
        return board


if __name__ == "__main__":
    MksBoard().export()
