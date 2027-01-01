"""Read KiCad files, extract board geometry and prepare PCB review copies."""

import math
from collections.abc import Collection, Iterable, Iterator, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, Self

from sexpdata import Symbol, dumps, loads

# sexpdata's untyped reader and writer use nested lists of symbols, strings and
# numbers. Each KiCad tag determines the types of the following fields.
type SExpr = list[Any]

type Point = tuple[float, float]


def read_kicad(path: Path) -> SExpr:
    """Read a KiCad S-expression, keeping bare atoms such as t and nil as symbols."""
    tree: SExpr = loads(
        path.read_text(encoding="utf-8"), nil=None, true=None, false=None
    )  # type: ignore[no-untyped-call]
    return tree


def children(node: SExpr, name: str) -> list[SExpr]:
    key = Symbol(name)
    return [item for item in node if isinstance(item, list) and item and item[0] == key]


def values(node: SExpr, name: str, default: SExpr | None = None) -> SExpr:
    matches = children(node, name)
    if matches:
        return matches[0][1:]
    if default is None:
        raise ValueError(f"Missing {name} in {node[0]}")
    return default


def point_value(node: SExpr, name: str) -> Point:
    x, y = values(node, name)
    return x, y


def rotate(x: float, y: float, degrees: float) -> Point:
    """Rotate a local CAD vector counterclockwise in KiCad's Y-down frame."""
    angle = math.radians(degrees)
    c, s = math.cos(angle), math.sin(angle)
    return x * c + y * s, -x * s + y * c


def fabrication_shapes(
    node: SExpr, layer: str
) -> Iterator[tuple[SExpr, Sequence[Sequence[float]]]]:
    """Yield the footprint's fabrication primitives and their local outline points."""
    for item in node:
        if not isinstance(item, list) or not str(item[0]).startswith("fp_"):
            continue
        kind = str(item[0])
        if kind == "fp_text" or values(item, "layer") != [layer]:
            continue
        points: list[Sequence[float]]
        if kind in ("fp_line", "fp_rect"):
            a, b = values(item, "start"), values(item, "end")
            points = (
                [a, b] if kind == "fp_line" else [a, (a[0], b[1]), b, (b[0], a[1]), a]
            )
        elif kind == "fp_poly":
            points = [p[1:] for p in values(item, "pts")]
            points.append(points[0])
        elif kind == "fp_circle":
            x, y = values(item, "center")
            radius = math.dist((x, y), values(item, "end"))
            count = max(16, math.ceil(math.tau * radius / 0.2))
            points = [
                (x + radius * math.cos(angle), y + radius * math.sin(angle))
                for angle in (math.tau * i / count for i in range(count + 1))
            ]
        else:
            raise ValueError(f"Unsupported fabrication geometry: {kind}")
        yield item, points


@dataclass
class Pad:
    number: str
    kind: str
    shape: str
    xy: Point
    angle: float
    size: tuple[float, float]
    layers: list[str]
    drill: tuple[float, float]
    radius: float
    net: str

    def on_layer(self, name: str) -> bool:
        return name in self.layers or "*." + name.split(".")[1] in self.layers

    def bounds(
        self, size: Point, margin: float = 0.0
    ) -> tuple[float, float, float, float]:
        """Board-space bounds of a rotated copper land or drill, in millimetres."""
        width, height = size
        corners = [
            rotate(dx, dy, self.angle)
            for dx in (-width / 2, width / 2)
            for dy in (-height / 2, height / 2)
        ]
        xs, ys = zip(*corners, strict=True)
        x, y = self.xy
        return (
            x + min(xs) - margin,
            y + min(ys) - margin,
            x + max(xs) + margin,
            y + max(ys) + margin,
        )

    def edge_distance(self, point: Point) -> float:
        """Return distance to the pad edge, negative inside the copper land."""
        x, y = rotate(point[0] - self.xy[0], point[1] - self.xy[1], -self.angle)
        width, height = self.size
        radius = self.radius
        dx, dy = abs(x) - width / 2 + radius, abs(y) - height / 2 + radius
        return math.hypot(max(dx, 0), max(dy, 0)) + min(max(dx, dy), 0) - radius


@dataclass
class Footprint:
    land: str
    fields: dict[str, str]
    attributes: set[str]
    layer: str
    xy: Point
    angle: float
    pads: list[Pad]

    @property
    def ref(self) -> str:
        return self.fields["Reference"]

    @classmethod
    def read(cls, node: SExpr) -> Self:
        x, y, *rotation = values(node, "at")
        angle = rotation[0] if rotation else 0
        pads = []
        for item in children(node, "pad"):
            u, v, *pad_angle = values(item, "at")
            dx, dy = rotate(u, v, angle)
            # KiCad stores local pad centres but board-space pad angles, in nm resolution.
            centre = (round(x + dx, 6), round(y + dy, 6))
            size = point_value(item, "size")
            hole = values(item, "drill", [])
            if hole and hole[0] == Symbol("oval"):
                _, w, h = hole
            elif hole:
                (w,) = hole
                h = w
            else:
                w = h = 0
            shape = str(item[3])
            radius = min(size) * values(item, "roundrect_rratio", [0])[0]
            if shape in {"circle", "oval"}:
                radius = min(size) / 2
            pads.append(
                Pad(
                    item[1],
                    str(item[2]),
                    shape,
                    centre,
                    pad_angle[0] if pad_angle else 0,
                    size,
                    values(item, "layers"),
                    (w, h),
                    round(radius, 6),
                    values(item, "net", [""])[-1],
                )
            )
        return cls(
            node[1],
            {p[1]: p[2] for p in children(node, "property")},
            set(map(str, values(node, "attr", []))),
            values(node, "layer")[0],
            (float(x), float(y)),
            float(angle),
            pads,
        )


def write_pcb(path: Path, items: Iterable[SExpr]) -> None:
    # Keep each top-level element on a separate line for KiCad's file reader.
    with path.open("w", encoding="utf-8") as output:
        output.write("(kicad_pcb\n")
        for item in items:
            output.write(dumps(item) + "\n")  # type: ignore[no-untyped-call]
        output.write(")\n")


def hide_property(prop: SExpr) -> None:
    if hide := children(prop, "hide"):
        hide[0][1:] = [Symbol("yes")]
    else:
        prop.append([Symbol("hide"), Symbol("yes")])


_MODULE_OFFSETS = {"J4": (-3.75, -1.8), "J5": (-3.75, -1.8), "SW1": (0, 0)}
ASSEMBLY_OFFSETS: dict[str, dict[str, Point]] = {
    "PCW-MC-01": {
        **_MODULE_OFFSETS,
        "J3": (5, -2.4),
        "D2": (-4, 0),
        "D6": (0, -2.6),
        "D7": (0, -4),
    },
    "PCW-MC-C3": {"J3": (5, 2.8), "U3": (0, 0)},
    "PCW-MC-R5": {"J3": (5, 2.8)},
    "PCW-MC-S3": {
        **_MODULE_OFFSETS,
        "J2": (-5, -2.4),
        "J3": (0, -2.5),
        "D4": (0, -4),
        "D5": (0, -2.6),
        "D6": (0, 2.8),
        "C23": (0, -1.75),
        "C30": (0, -1.75),
    },
}


class Track(NamedTuple):
    layer: str
    net: str
    start: Point
    end: Point
    width: float

    @property
    def ends(self) -> tuple[Point, Point]:
        return self.start, self.end


class Board:
    def __init__(self, path: Path) -> None:
        self.tree = read_kicad(path)
        if self.tree[0] != Symbol("kicad_pcb"):
            raise ValueError(f"Expected KiCad PCB in {path}")
        title = children(self.tree, "title_block")[0]
        self.name = values(title, "title")[0]
        self.revision = values(title, "rev")[0]
        self.footprints = [Footprint.read(f) for f in children(self.tree, "footprint")]
        self.by_ref: dict[str, Footprint] = {}
        for part in self.footprints:
            if part.ref in self.by_ref:
                raise ValueError(f"Duplicate PCB reference {part.ref} in {path}")
            self.by_ref[part.ref] = part
        self.tracks = [
            Track(
                values(seg, "layer")[0],
                values(seg, "net")[0],
                point_value(seg, "start"),
                point_value(seg, "end"),
                values(seg, "width")[0],
            )
            for seg in children(self.tree, "segment")
        ]
        self.vias = []
        self.capped_vias = []
        for via in children(self.tree, "via"):
            x, y = values(via, "at")
            (drill,) = values(via, "drill")
            self.vias.append((x, y, drill))
            filled = values(via, "filling", []) == [Symbol("yes")]
            capped = values(via, "capping", []) == [Symbol("yes")]
            if filled != capped:
                raise ValueError(f"Specify both fill and cap for the via at {(x, y)}")
            if capped:
                self.capped_vias.append((x, y, drill, values(via, "net")[0]))

    def footprint_items(self) -> Iterator[tuple[SExpr, Footprint]]:
        """Pair original KiCad geometry with its parsed footprint in file order."""
        return zip(children(self.tree, "footprint"), self.footprints, strict=True)

    @property
    def module(self) -> str:
        """Controller module family, or an empty string for a discrete MCU."""
        value = self.by_ref["U3"].fields["Value"]
        for marker in ("-WROOM", "-MINI"):
            family, found, _ = value.partition(marker)
            if found:
                return family
        return ""

    @property
    def antenna_overhang_mm(self) -> float:
        """Space above the top edge for the module antenna in board views."""
        return 5.4 if self.name == "PCW-MC-C3" else 0

    def ref_on(self, prefix: str, net: str) -> str:
        """Identify a unique part by role, independent of the board's numbering."""
        (ref,) = (
            fp.ref
            for fp in self.footprints
            if fp.ref.startswith(prefix) and any(p.net == net for p in fp.pads)
        )
        return ref

    def write_assembly_view(self, path: Path, board_name: str, version: str) -> None:
        # Move labels in the drawing copy to clear switches, slots and polarity marks.
        label_offsets = ASSEMBLY_OFFSETS[board_name]
        drawing = deepcopy(self.tree)
        for node, footprint in zip(
            children(drawing, "footprint"), self.footprints, strict=True
        ):
            labels = [
                t
                for t in children(node, "fp_text")
                if t[2] == "${REFERENCE}" and values(t, "layer")[0] == "F.Fab"
            ]
            board_only = "board_only" in footprint.attributes
            if labels or board_only:
                reference = next(
                    p for p in children(node, "property") if p[1] == "Reference"
                )
                hide_property(reference)
            for label in labels:
                if board_only:
                    children(label, "layer")[0][1] = "Dwgs.User"
                elif footprint.ref in label_offsets:
                    dx, dy = rotate(*label_offsets[footprint.ref], -footprint.angle)
                    children(label, "at")[0][1:] = [round(dx, 6), round(dy, 6), 0]
        title_block = children(drawing, "title_block")[0]
        if values(title_block, "rev") != [version] or values(title_block, "title") != [
            board_name
        ]:
            raise ValueError("PCB title block disagrees with the board name or version")
        children(title_block, "title")[0][1] = f"{board_name} | Top assembly"
        write_pcb(path, drawing[1:])

    def write_routing_view(self, path: Path) -> None:
        # Omit board zones in this temporary copy to make individual traces visible.
        write_pcb(path, (item for item in self.tree[1:] if item[0] != Symbol("zone")))

    def write_layer_net_view(self, path: Path, layer: str, net: str | None) -> None:
        # All plots share lands and drills. A net adds its pours and routed copper.
        copper = {Symbol("zone"), Symbol("segment"), Symbol("arc")}
        write_pcb(
            path,
            (
                item
                for item in self.tree[1:]
                if item[0] not in copper
                or (
                    layer in values(item, "layers", values(item, "layer", []))
                    and values(item, "net", []) == [net]
                )
            ),
        )

    def write_outline_view(self, path: Path) -> None:
        items = self.tree[1:]
        for index, item in enumerate(items):
            if item[0] != Symbol("footprint"):
                continue
            footprint = deepcopy(item)
            for prop in children(footprint, "property"):
                if prop[1] in {"Reference", "Value"}:
                    hide_property(prop)
            for label in children(footprint, "fp_text"):
                footprint.remove(label)
            items[index] = footprint
        write_pcb(path, items)

    def write_aperture_view(self, path: Path, references: Collection[str]) -> None:
        # Keep the requested footprints and the original board outline and setup.
        omitted = {
            Symbol(name)
            for name in ("footprint", "segment", "arc", "via", "zone", "group")
        }
        items = [item for item in self.tree[1:] if item[0] not in omitted]
        items.extend(
            node
            for node, footprint in self.footprint_items()
            if footprint.ref in references
        )
        write_pcb(path, items)
