"""Controller silkscreen, plated lands, connectors, driver sinks and SMD parts."""

import numpy as np

from hardware.blender.scene.shapes import Components, label
from hardware.parts._fits import DRIVER_PINS_PER_ROW, DRIVER_ROW_PITCH, HDR_PITCH

DRIVERS = (91, 73, 57)
MOTORS = (93, 79.5, 66, 52.5)
XH_PITCH = 2.54  # Match the board model's four-pin motor sockets.
XH_PINS = tuple((j - 1.5) * XH_PITCH for j in range(4))
HEADER_PINS = tuple(-3.11 - HDR_PITCH * j for j in range(DRIVER_PINS_PER_ROW))
WHITE = "Warm white epoxy"
TIN = "Tin plating"
MOLD = "Mold compound"
PBT = "Socket PBT"
GOLD = "Immersion gold"
INK = "Graphite ink"
RF = "RF shield printing"
FUSE = "Mini fuse"
CERAMIC = "Ceramic"


class _Board:
    """Place parts by X/Z footprint and height along the board's +Y normal."""

    def __init__(self, *finishes: str) -> None:
        self.mesh = Components()
        self.materials = ["PCB • " + mat for mat in finishes]

    def box(
        self,
        x: float,
        z: float,
        w: float,
        h: float,
        y: float,
        depth: float,
        slot: int = 0,
        angle: float = 0,
    ) -> None:
        self.mesh.box(-z, -x, y, h, w, depth, slot, angle)

    def disc(
        self,
        x: float,
        z: float,
        r: float,
        y: float,
        depth: float,
        slot: int,
        inner: float = 0,
        sides: int = 48,
    ) -> None:
        self.mesh.pad(-z, -x, y, r, depth, slot, inner, sides)

    def outline(self, x: float, z: float, w: float, h: float, slot: int) -> None:
        for sign in (-1, 1):
            self.box(x, z + sign * h / 2, w, 0.079, 184.111, 0.018, slot)
            self.box(x + sign * w / 2, z, 0.079, h, 184.111, 0.018, slot)

    def build(self, name: str, bevel: float = 0.041, segments: int = 2) -> None:
        self.mesh.build(name, self.materials, bevel, segments, rotation=(-90, 90, 0))


def _silkscreen(names: tuple[str, ...]) -> None:
    def mark(
        index: int,
        x: float,
        z: float,
        size: float,
        y: float = 184.133,
        ink: str = WHITE,
        *,
        horizontal: bool = False,
    ) -> None:
        angle = (90, 0, 180) if horizontal else (-90, 90, 0)
        text = names[index].removeprefix("Print • ").split(".00")[0]
        if index <= 385:
            text = text.replace(" ", "\n")
        label(names[index], text, "PCB • " + ink, (x, y, z), size, angle, lines=0.93)

    for i, (x, z) in enumerate(((-18, 57), (8, 64), (8, 82)), 383):
        mark(i, x, z, 1.85, 192.25, INK)
    mark(386, 33.25, 27.86, 1.4)
    mark(387, 26, 53.5, 2.3, 186.12, RF)
    mark(388, 22.5, 104.1, 1.46, horizontal=True)
    mark(389, -8.25, 30.5, 1.9, 187.239, RF)
    mark(390, -5.15, 30.5, 1.29, 187.239, RF)
    mark(391, 2, 29, 2.7, 187.239, RF)
    mark(392, 17.15, 80.15, 2.12, 188.46, INK)
    for i, height in enumerate(MOTORS, 393):
        mark(i, -33.3, height, 1.65)
    mark(397, 32, 45, 1.5, horizontal=True)
    mark(398, 9.15, 51.5, 1.25, 185.605, RF, horizontal=True)
    mark(399, -5.1, 46, 1.18, 185.605, RF, horizontal=True)
    for i, height in enumerate(DRIVERS):
        mark(400 + i, 2.705, height, 0.855, 187.138)
        mark(407 + i, -1, height, 1.2)
    mark(403, -33.9, 31, 1.35)
    mark(404, -25, 23.1, 1.1, horizontal=True)
    mark(405, 24.5, 25.3, 1.24, horizontal=True)
    mark(406, 6, 106.4, 0.87, horizontal=True)


def _drivers(names: tuple[str, ...]) -> None:
    for i, z in enumerate(DRIVERS[:2], 410):
        # The pad and aluminium are slots 0 and 1. details.mount_components
        # transfers the SMD components in the remaining slots to the driver.
        sink = _Board(WHITE, "Cobalt anodized aluminum", MOLD, TIN, GOLD)
        sink.box(-12, z, 8.4, 9.4, 196.915, 0.23)
        sink.box(-12, z, 15, 10.3, 197.755, 1.45, 1)
        for j in range(8):
            sink.box(-12, z + 4.76 - j * 1.36, 15, 0.58, 203.55, 10.2, 1)
        for x in (-3.2, -20.8):
            sink.box(x, z, 1, 3.2, 196.975, 0.55, 2)
            for dz in (-2.0, 2.0):
                sink.box(x, z + dz, 1, 0.8, 196.98, 0.56, 3)
        # The driver IC sits under the exposed thermal pad, between the
        # two spacer strips. Its four rows of lands wrap the package edges.
        sink.box(-12, z, 5, 5, 194.58, 0.9, 2)
        for sign in (-1, 1):
            for pin in np.linspace(-1.5, 1.5, 7):
                sink.box(-12 + pin, z + sign * 2.45, 0.26, 0.7, 195, 0.2, 3)
                sink.box(-12 + sign * 2.45, z + pin, 0.7, 0.26, 195, 0.2, 3)
            for x in HEADER_PINS:
                sink.disc(
                    x, z + sign * DRIVER_ROW_PITCH / 2, 1.09, 196.72, 0.04, 4, 0.96, 20
                )
        sink.build(names[i], 0.105, 3)

    switches = _Board(PBT, WHITE, TIN)
    for base in DRIVERS:
        for dz in (-2.54, 0, 2.54):
            switches.box(1, base + dz, 2.95, 1.48, 187.15, 0.1)
            switches.box(0.3, base + dz, 1.08, 1.16, 187.69, 1, 1)
            for x in (-1.23, 3.23):
                switches.box(x, base + dz, 0.55, 0.88, 184.255, 0.31, 2)
    switches.build(names[412])

    caps = _Board(TIN, INK, WHITE)
    for x, z in [(-18, 91), (-18, 73), (-18, 57), (8, 64), (8, 82)]:
        r = 4.48 if z == 64 else 3.48
        caps.disc(x, z, r, 192.155, 0.13, 0)
        caps.disc(x, z, r - 0.37, 192.227, 0.014, 1, r - 0.48)
        caps.disc(x, z, r + 0.86, 184.1105, 0.015, 2, r + 0.72)
        if z in DRIVERS[:2]:
            # The two unprinted lids have a cross-scored pressure vent.
            for angle in (-np.pi / 4, np.pi / 4):
                caps.box(x, z, 4.7, 0.12, 192.225, 0.012, 1, angle)
    caps.build(names[413])

    pads = _Board(GOLD, TIN)
    for x in (-31, 31):
        for z in (21, 103):
            pads.disc(x, z, 3.57, 184.118, 0.026, 0, 1.72)
    for j in range(15):
        x = 24 - 3.5 * j
        pads.disc(x, 18.2, 0.29, 184.122, 0.034, 1, 0.16, 16)
        if x < 0:
            pads.disc(x, 105.8, 0.29, 184.122, 0.034, 1, 0.16, 16)
    for base in DRIVERS:
        for dz in (DRIVER_ROW_PITCH / 2, -DRIVER_ROW_PITCH / 2):
            for x in HEADER_PINS:
                # Spring contacts line each 1 mm socket, leaving the 0.64 mm
                # square pin clear during insertion.
                for dx in (-0.425, 0.425):
                    pads.box(x + dx, base + dz, 0.17, 0.85, 191.45, 2)
    pads.build(names[414], 0)


def _connectors(names: tuple[str, ...]) -> None:
    headers = _Board(PBT, GOLD, WHITE, TIN, INK)

    def header(x: float, z: float, n: int, cols: int = 1, pitch: float = 2.54) -> None:
        w, h = 3.5 + (cols - 1) * pitch, 3.5 + (n - 1) * pitch
        headers.box(x, z, w, h, 185.15, 2.1)
        for sign in (-1, 1):
            headers.box(x, z + sign * (h - 0.9) / 2, w, 0.9, 189.52, 6.7)
            headers.box(x + sign * (w - 0.9) / 2, z, 0.9, h - 1.8, 189.52, 6.7)
        for i in range(n):
            for j in range(cols):
                headers.box(
                    x + (j - (cols - 1) / 2) * pitch,
                    z + (i - (n - 1) / 2) * pitch,
                    0.6,
                    0.6,
                    189.05,
                    5.7,
                    1,
                )
        headers.outline(x, z, w + 0.46, h + 0.46, 2)

    for x in (29.9, 22.6):
        header(x, 37.7, 5, 2)
    header(29.9, 27.86, 2, pitch=2)
    for x in (-28, -22.6):
        for height in (39.2, 29.5):
            header(x, height, 3)
    # MicroSD cage and contacts.
    headers.box(27, 53.5, 15.4, 12.8, 184.92, 1.64)
    headers.box(27, 53.5, 15.4, 13, 185.92, 0.36, 3)
    for sign in (-1, 1):
        headers.box(27, 53.5 + 6.47 * sign, 15.4, 0.15, 184.94, 1.68, 3)
        headers.box(33, 53.5 + 4.75 * sign, 2.2, 0.6, 186.106, 0.011, 4)
    for j in range(8):
        headers.box(19, 57.35 - j * 1.1, 1.2, 0.65, 184.24, 0.28, 1)
    # Two contacts on each face of the USB-B tongue.
    for y in (190.74, 192.46):
        for z in (68.75, 71.25):
            headers.box(32, z, 7.6, 0.74, y, 0.14, 1)
    # Fold seam and sprung tabs on the receptacle shield.
    headers.box(28.8, 70, 16.2, 0.09, 195.11, 0.026, 4)
    for z in (66.8, 73.2):
        headers.box(31.2, z, 4.7, 1.4, 195.11, 0.026, 4)
        headers.box(31.33, z, 4.45, 1.1, 195.15, 0.12, 3)
    for x in (3.46, 8.54):
        headers.disc(x, 102, 2.33, 193.24, 0.28, 0, 2.04)
    headers.build(names[415])

    fuse = _Board(PBT, TIN, FUSE, WHITE, GOLD, INK)
    fuse.box(25.9, 94.2, 13, 4.4, 186.45, 4.7)
    fuse.box(25.9, 94.2, 11.3, 3.55, 196.3, 7.1, 2)
    fuse.box(25.9, 94.2, 12.05, 4.15, 199.725, 1.05, 2)
    fuse.outline(22.5, 102, 8.2, 8.1, 3)
    for sign in (-1, 1):
        x = 25.9 + sign * 3.55
        fuse.box(x, 94.2, 2.5, 1.25, 190.82, 4.1, 1)
        fuse.box(x, 94.2, 1.73, 0.64, 196.55, 7.6, 1)
        fuse.disc(22.5 + sign * 2, 101.5, 1.47, 184.1245, 0.035, 4, 0.88)
        fuse.disc(22.5 + sign * 2, 101.5, 0.87, 184.121, 0.032, 5)
    fuse.build(names[416])

    radio = _Board(TIN, RF)
    for i in range(14):
        radio.box(7.5, 41 - 1.6 * i, 1.51, 0.83, 184.29, 0.36)
        if i < 11:
            radio.box(-15.5, 41 - 1.6 * i, 1.51, 0.83, 184.29, 0.36)
        radio.box(5.75 - 1.5 * i, 42, 0.78, 1.44, 184.29, 0.35)
    for x in (-2.9, -2.14, -1.38):
        radio.box(x, 30.5, 0.1, 16, 187.216, 0.008, 1)
    radio.build(names[417])


def _electronics(names: tuple[str, ...]) -> None:
    chips = _Board(MOLD, RF, TIN, WHITE, INK)
    for x, z, w, h, n in [
        (9.2, 51.5, 8.1, 3.6, 8),
        (-5.15, 46, 6.7, 3.45, 8),
        (10.2, 91, 5, 4.2, 4),
        (16.6, 70, 5.4, 4.8, 4),
        (-7.1, 57, 5.2, 4.1, 4),
    ]:
        chips.box(x, z, w, h, 184.94, 1.28)
        chips.disc(x - w / 2 + 0.74, z + h / 2 - 0.74, 0.34, 185.5875, 0.015, 1)
        for pin in np.linspace(x - w / 2 + 0.4, x + w / 2 - 0.4, n):
            for d in (-1, 1):
                edge = z + d * h / 2
                chips.box(pin, edge + d * 0.48, 0.31, 1.35, 184.19, 0.18, 2)
                chips.box(pin, edge + d * 0.22, 0.31, 0.35, 184.6, 0.7, 2)
                chips.box(pin, edge + d * 0.04, 0.31, 0.5, 184.92, 0.18, 2)
        chips.outline(x, z, w + 0.6, h + 2.8, 3)
    chips.box(17.15, 80.15, 7.3, 7.4, 184.685, 1.17)
    chips.disc(17.15, 80.15, 3.7, 186.83, 3.12, 4)
    chips.disc(17.15, 80.15, 3.26, 188.415, 0.05, 1)
    chips.build(names[418])

    banks = _Board(CERAMIC, TIN, WHITE, MOLD)
    for start, z, count in [
        (19.9, 88, 4),
        (12.4, 96.3, 5),
        (16.25, 102, 3),
        (10.6, 76, 4),
        (10.7, 71.8, 4),
        (12.7, 56.8, 6),
        (12.85, 46.3, 7),
        (-10.6, 47.8, 7),
        (-10.6, 45.2, 6),
        (18, 61.7, 3),
        (25.2, 22.6, 4),
        (25.2, 28, 4),
        (14, 19.9, 4),
        (-2.25, 103, 12),
        (-2.25, 100.2, 12),
        (-3, 82, 5),
        (-11, 60, 2),
        (-11, 53.75, 2),
        (-17.25, 41, 2),
        (-17.25, 38, 2),
        (-17.25, 35, 2),
        (-17.25, 32, 2),
    ]:
        for j in range(count):
            x = start - j * 1.67
            banks.box(x, z, 0.93, 1.35, 184.368, 0.48, 3 if j % 3 else 0)
            for dz in (-0.89, 0.89):
                banks.box(x, z + dz, 0.96, 0.45, 184.375, 0.53, 1)
            banks.outline(x, z, 1.315, 2.48, 2)
    banks.build(names[419])

    traces = _Board("Signal traces under mask")
    for j in range(7):
        for base in (97, 83, 69, 56, 41, 31):
            z = base - 0.46 * j
            traces.box(-25, z, 13, 0.21, 184.108, 0.012)
            traces.box(-32.88, z - 1.42, 4.02, 0.21, 184.108, 0.012, angle=-np.pi / 4)
        for x in (-2, -12, 9, 26):
            traces.box(x - j * 0.36, 66, 0.15, 62, 184.1095, 0.015)
    traces.build(names[420], 0)

    signal = _Board(MOLD, TIN, CERAMIC)
    for x, z in [
        (12, 35),
        (12, 31),
        (13.6, 26.1),
        (12, 23),
        (10, 26),
        (11.4, 43),
        (17.2, 23.5),
    ]:
        signal.box(x, z, 2.87, 1.96, 184.61, 0.86)
        for dx, dz in [(0, 1.19), (0.93, -1.19), (-0.93, -1.19)]:
            signal.box(x + dx, z + dz, 0.48, 0.85, 184.271, 0.33, 1)
    for x, z in [(11.6, 39), (12, 37.1), (13.2, 28.4), (15.8, 99), (15.8, 98)]:
        signal.box(x, z, 1.69, 0.55, 184.396, 0.56, 2)
        for dx in (-0.81, 0.81):
            signal.box(x + dx, z, 0.51, 0.59, 184.421, 0.61, 1)
    signal.build(names[421])

    led = _Board(WHITE, FUSE)
    led.box(-1.81, 94, 0.87, 1.73, 184.42, 0.59)
    led.box(-1.81, 94, 0.76, 1.11, 184.833, 0.27, 1)
    led.build(names[422])


def build(names: tuple[str, ...]) -> None:
    _silkscreen(names)
    _drivers(names)
    _connectors(names)
    _electronics(names)
