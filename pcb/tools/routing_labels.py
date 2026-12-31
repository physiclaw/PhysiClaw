"""Place static PCB captions in free space around their physical footprints."""

from collections import defaultdict
from collections.abc import Collection, Iterable, Mapping

from pcb.tools.inspection_views import Box, box_inside, boxes_overlap
from pcb.tools.kicad_board import Board, Point

LABEL_HEIGHT = 1.03
LINE_SPACING = 1.10
LABEL_BASELINE = 0.87
GRID_RADIUS = 40
OFFSETS = sorted(
    (
        (i, j)
        for i in range(-GRID_RADIUS, GRID_RADIUS + 1)
        for j in range(-GRID_RADIUS, GRID_RADIUS + 1)
    ),
    key=lambda offset: offset[0] ** 2 + offset[1] ** 2,
)


def bounds(boxes: Collection[Box]) -> Box:
    return (
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    )


def area(box: Box) -> float:
    a, b, c, d = box
    return (c - a) * (d - b)


def text_width(text: str) -> float:
    # Upper bounds for the drawing's Arial capitals, digits and lower-case names.
    widths = {"W": 0.97, "m": 0.86, " ": 0.30, "i": 0.30, "l": 0.30}
    return 0.15 + sum(widths.get(c, 0.80 if c.isupper() else 0.58) for c in text)


def place_label(
    anchor: Point, size: Point, frame: Box, *obstacle_sets: Iterable[Box]
) -> Box:
    """Find the nearest free position, trying the strictest clearance first."""
    x, y = anchor
    w, h = size
    step = 0.25
    reach = GRID_RADIUS * step
    search = (
        max(frame[0], x - reach - w / 2),
        max(frame[1], y - reach - h / 2),
        min(frame[2], x + reach + w / 2),
        min(frame[3], y + reach + h / 2),
    )
    for obstacles in obstacle_sets:
        nearby = [box for box in obstacles if boxes_overlap(search, box)]
        for i, j in OFFSETS:
            cx, cy = x + i * step, y + j * step
            box = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
            if box_inside(box, frame) and not any(
                boxes_overlap(box, ink) for ink in nearby
            ):
                return box
    raise ValueError(f"No space for a PCB label near {anchor}")


def routing_labels(
    anchors: Mapping[str, Point],
    bodies: Mapping[str, Box],
    hits: Mapping[str, Box],
    artwork: list[Box],
    lands: list[Box],
    frame: Box,
    branches: Iterable[Collection[str]],
    *,
    board: Board,
) -> dict[str, list[tuple[str, Box]]]:
    result = {}
    fixed: list[Box] = []
    # Reserve space only for names visible before selection.
    dc_input = board.ref_on("J", "VIN_RAW")
    solenoid = board.ref_on("J", "SOL_POS")
    module = board.module
    names = {
        "U3": ("ESP 32" if module == "ESP32" else module, 0, -4.7),
        dc_input: ("12V input", 6.4, 0),
        "J1": ("USB-C", 1.5, 2.25),
        "J4": ("X motor", 0, 0),
        "J5": ("Y motor", 0, 0),
        solenoid: ("Solenoid", 0, 2.5),
    }
    for ref, (name, dx, dy) in names.items():
        if ref not in anchors or not name:
            continue
        name_w, ref_w = text_width(name), text_width(ref)
        other = [box for key, box in bodies.items() if key != ref]
        obstacles = artwork + other + fixed
        if ref in ("J4", "J5"):
            # Center the name under the housing. Its optional reference fits to the right.
            left, _, right, bottom = hits[ref]
            gap = 0.35
            size = name_w + gap + ref_w, LABEL_HEIGHT
            anchor = (left + right + gap + ref_w) / 2, bottom + 0.12 + size[1] / 2
            box = place_label(anchor, size, frame, obstacles)
            a, b, c, d = box
            name_box, ref_box = (a, b, a + name_w, d), (c - ref_w, b, c, d)
        else:
            size = max(name_w, ref_w), LABEL_HEIGHT + LINE_SPACING
            x, y = anchors[ref]
            # The side connectors turn 180° when moved to the opposite edge.
            on_left = x < (frame[0] + frame[2]) / 2
            if (ref in ("J1", dc_input) and on_left) or (
                ref == solenoid and not on_left
            ):
                dx, dy = -dx, -dy
            box = place_label((x + dx, y + dy), size, frame, obstacles, other + fixed)
            a, b, c, d = box
            name_box, ref_box = (a, b, c, b + LABEL_HEIGHT), (a, b + LINE_SPACING, c, d)
        result[ref] = [(name, name_box), (ref, ref_box)]
        fixed.append(box)

    # Only references on the same physical branch can appear together.
    branch_mates: defaultdict[str, set[str]] = defaultdict(set)
    for branch in branches:
        for ref in branch:
            branch_mates[ref].update(branch)

    ref_clearance: dict[str, Box] = {}
    for ref, anchor in anchors.items():
        if ref in result:
            continue
        width, height = text_width(ref), LABEL_HEIGHT
        a, b, c, d = hits[ref]
        # Keep the nearest edge within 0.5 mm and the text baseline within 2 mm.
        label_top = anchor[1] - LABEL_BASELINE
        local = (
            max(frame[0], a - width - 0.5),
            max(frame[1], b - height - 0.5, label_top - 2),
            min(frame[2], c + width + 0.5),
            min(frame[3], d + height + 0.5, label_top + 2 + height),
        )
        other = [box for key, box in bodies.items() if key != ref]
        occupied = fixed + [
            ref_clearance[mate] for mate in branch_mates[ref] if mate in ref_clearance
        ]
        # Relax copper clearance in dense areas before moving a reference away from its part.
        box = place_label(
            anchor,
            (width, height),
            local,
            artwork + other + occupied,
            lands + other + occupied,
            lands + occupied,
            occupied,
            fixed,
        )
        result[ref] = [(ref, box)]
        left, top, right, bottom = box
        ref_clearance[ref] = left - 0.12, top - 0.12, right + 0.12, bottom + 0.12
    return result
