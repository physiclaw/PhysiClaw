"""DC power distribution on the exported top and L3 Gerbers.

Each grid edge is one square of copper. A plated wall joins equipotential
contacts at the drill on each sheet. Only the L1-to-L3 length carries DC.
Drops are relative to the source pads, excluding devices and ground.
"""

from dataclasses import dataclass
from functools import cache
from math import dist
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.sparse import coo_matrix, csgraph  # type: ignore[import-untyped]
from scipy.sparse.linalg import splu  # type: ignore[import-untyped]
from shapely import contains_xy, get_parts, multipoints, prepare, union_all
from shapely.geometry.base import BaseGeometry

from pcb.tools.board_data import require, write_csv
from pcb.tools.kicad_board import Board, children, point_value, values

# L1 copper centre to L3 copper centre in the JLC04161H-7628 build.
DEPTH_MM = 0.035 / 2 + 0.2104 + 0.0152 + 1.065 + 0.0152 / 2


@dataclass(frozen=True)
class Supply:
    reverse_fet: str
    solenoid_fet: str
    drivers: tuple[str, str]
    logic: dict[str, float]
    buck: str = "U1"


# Allocate 0.50 A to the controller and USB interface, 10 mA per logic
# device and driver VIO. These are scenario inputs, not measured currents.
C3_LOGIC_LOADS = dict.fromkeys(("U5.5", "U6.5", "U7.5", "U8.15", "U9.15"), 0.01)
SUPPLIES = {
    "PCW-MC-01": Supply(
        "Q5",
        "Q4",
        ("U9", "U10"),
        {
            "U3.2": 0.45,
            "U4.6": 0.05,
            **dict.fromkeys(("U6.5", "U7.5", "U8.5", "U9.15", "U10.15"), 0.01),
        },
    ),
    "PCW-MC-C3": Supply("Q4", "Q3", ("U8", "U9"), {"U3.3": 0.50, **C3_LOGIC_LOADS}),
    "PCW-MC-R5": Supply(
        "Q4",
        "Q3",
        ("U8", "U9"),
        {
            **dict.fromkeys(("U3.11", "U3.17", "U3.31", "U3.32", "L2.1"), 0.1),
            **C3_LOGIC_LOADS,
        },
    ),
    "PCW-MC-S3": Supply(
        "Q2",
        "Q4",
        ("U8", "U9"),
        {
            "U3.2": 0.50,
            **dict.fromkeys(("U7.5", "U5.5", "U6.5", "U8.15", "U9.15"), 0.01),
        },
        buck="U4",
    ),
}


type Indices = NDArray[np.intp]
type Floats = NDArray[np.float64]
type Mesh = tuple[list[Indices], list[Indices], tuple[Floats, Floats, Indices], int]
type Voltage = tuple[str, int, str, str, float, float]


def loads(net: str, stress: bool, supply: Supply) -> dict[str, dict[str, float]]:
    """DC allocations, not winding current ratings or a switching simulation."""
    if net == "V3V3":
        return {
            "logic": {p: a / 0.55 if stress else a for p, a in supply.logic.items()}
        }
    fixed = {
        f"{supply.buck}.3": 0.3,
        **{f"{supply.solenoid_fet}.{i}": 0.8 / 3 for i in (1, 2, 3)},
    }
    drivers = supply.drivers
    if not stress:
        return {
            "balanced": {
                **fixed,
                **{f"{u}.{p}": 0.35 for u in drivers for p in (22, 28)},
            }
        }
    # Keep the solenoid and buck loaded. Steer each driver's full DC budget into one
    # VS pin in turn. Include all four combinations, even mixed winding use.
    return {
        f"X{x}_Y{y}": {**fixed, f"{drivers[0]}.{x}": 0.95, f"{drivers[1]}.{y}": 0.95}
        for x in (22, 28)
        for y in (22, 28)
    }


def grid(copper: list[BaseGeometry], holes: Floats, step: float) -> Mesh:
    """Return links, barrel indices and top contact coordinates for one rail."""
    centres = multipoints(holes[:, :2])
    parts = []
    for layer in copper:
        shapes = [p for p in get_parts(layer) if p.intersects(centres)]
        parts.append(union_all(shapes))
    edges, barrels = [], []
    top = None
    offset = 0
    for face, shape in enumerate(parts):
        x0, y0, x1, y1 = shape.bounds
        x = np.arange(x0 + step / 2, x1, step)
        y = np.arange(y0 + step / 2, y1, step)
        prepare(shape)
        inside = contains_xy(shape, x[None, :], y[:, None])
        ids = np.full(inside.shape, -1, dtype=int)
        ids[inside] = np.arange(inside.sum())
        indices = []
        # Collapse each circular drill to one rim potential on this face.
        for cx, cy, d in holes:
            rows = np.flatnonzero(abs(y - cy) <= d / 2)
            cols = np.flatnonzero(abs(x - cx) <= d / 2)
            yy, xx = np.meshgrid(rows, cols, indexing="ij")
            disk = (x[xx] - cx) ** 2 + (y[yy] - cy) ** 2 <= (d / 2) ** 2
            cells = yy[disk], xx[disk]
            ring = ids[cells]
            require(
                len(ring) and ring.min() >= 0, f"Unconnected power barrel at {cx}, {cy}"
            )
            ids[cells] = ring[0]
            indices.append(ring[0])
        unique, inverse = np.unique(ids[inside], return_inverse=True)
        ids[inside] = inverse + offset
        barrels.append(np.searchsorted(unique, indices) + offset)
        offset += len(unique)
        if face == 0:
            rows, cols = np.where(inside)
            top = x[cols], y[rows], ids[inside]
        links = []
        for a, b in ((ids[1:, :], ids[:-1, :]), (ids[:, 1:], ids[:, :-1])):
            valid = (a >= 0) & (b >= 0) & (a != b)
            links.append(np.array([a[valid], b[valid]]))
        edges.append(np.hstack(links))
    if top is None:
        raise ValueError("Missing top copper")
    return edges, barrels, top, offset


def solve(
    net: str,
    mesh: Mesh,
    holes: Floats,
    pads: dict[str, tuple[float, float]],
    stress: bool,
    supply: Supply,
) -> tuple[list[Voltage], Floats, Floats]:
    edges, (upper, lower), (x, y, nodes), count = mesh

    @cache
    def contact(pin: str) -> Indices:
        cx, cy = pads[pin]
        indices = nodes[(x - cx) ** 2 + (y - cy) ** 2 <= 0.12**2]
        require(len(indices), f"Missing power contact {pin}")
        return indices

    # Temperature is imposed, not calculated. Wall thickness is in µm.
    temp, wall = (80, 15) if stress else (20, 18)
    rho = 17.24 * (1 + 0.00393 * (temp - 20))
    # mΩ/square and mΩ/barrel. Treat drill diameter as the outside
    # diameter of the copper cylinder for the section calculation.
    rv = rho * DEPTH_MM / (np.pi * (holes[:, 2] - wall / 1000) * wall)
    i, j = np.hstack([*edges, np.array([upper, lower])])
    g = np.concatenate(
        [np.full(e.shape[1], t / rho) for e, t in zip(edges, (35, 15.2), strict=True)]
        + [1 / rv]
    )
    links = coo_matrix((g, (i, j)), shape=(count, count)).tocsr()
    lap = csgraph.laplacian(links + links.T).tocsr()
    free = np.ones(count, dtype=bool)
    sources = (
        [f"{supply.reverse_fet}.{i}" for i in (1, 2, 3)] if net == "V12" else ["L1.2"]
    )
    for src in sources:
        free[contact(src)] = False
    inputs = loads(net, stress, supply)
    rhs = np.zeros((count, len(inputs)))
    for k, case in enumerate(inputs.values()):
        for pin, load in case.items():
            ends = contact(pin)
            rhs[ends, k] += load / len(ends)
    drop = np.zeros_like(rhs)
    drop[free] = splu(lap[free][:, free].tocsc(), permc_spec="MMD_AT_PLUS_A").solve(
        rhs[free]
    )
    residual = lap @ drop - rhs
    require(np.max(abs(residual[free])) < 1e-8, "Power solve residual")
    require(
        np.allclose(-residual[~free].sum(axis=0), rhs.sum(axis=0)),
        "Source current imbalance",
    )
    amps = (drop[lower] - drop[upper]) / rv[:, None]
    require(np.allclose(amps.sum(axis=0), 0, atol=1e-7), "L3 current imbalance")
    voltage = []
    for k, (name, case) in enumerate(inputs.items()):
        for pin, current in case.items():
            voltage.append(
                (
                    net,
                    temp,
                    name,
                    pin,
                    round(current, 5),
                    round(float(drop[contact(pin), k].mean()), 3),
                )
            )
    return voltage, amps, rv


def analyse(
    board: Board, plots: dict[str, BaseGeometry], checks: Path, step: float = 0.07
) -> dict[str, dict[str, float]]:
    copper = [plots["gtl"], plots["g2"]]
    vias, volts, results = [], [], {}
    supply = SUPPLIES[board.name]
    for net in ("V12", "V3V3"):
        pads = {
            f"{f.ref}.{p.number}": p.xy
            for f in board.footprints
            for p in f.pads
            if p.net == net
        }
        posts = [
            (*point_value(v, "at"), values(v, "drill")[0], "via")
            for v in children(board.tree, "via")
            if values(v, "net")[0] == net
        ]
        posts.extend(
            (*p.xy, p.drill[0], f.ref)
            for f in board.footprints
            for p in f.pads
            if p.net == net and p.kind == "thru_hole"
        )
        posts.sort(key=lambda t: (t[1], t[0]))
        holes = np.array([p[:3] for p in posts])
        mesh = grid(copper, holes, step)
        active, normal, r = solve(net, mesh, holes, pads, False, supply)
        corner, high, rh = solve(net, mesh, holes, pads, True, supply)
        volts.extend(active + corner)
        for (x, y, d, kind), i, peak, rv, hot in zip(
            posts, normal[:, 0], abs(high).max(axis=1), r, rh, strict=True
        ):
            near = min(pads, key=lambda p: dist(pads[p], (x, y)))
            vias.append(
                (
                    net,
                    kind,
                    x,
                    y,
                    d,
                    near,
                    round(i, 4) or 0.0,
                    round(rv * i * i, 4),
                    round(peak, 4),
                    round(hot * peak * peak, 4),
                )
            )
        results[net] = {
            "nominal_max_drop_mV": max(v[-1] for v in active),
            "stress_max_drop_mV": max(v[-1] for v in corner),
            "nominal_max_barrel_A": round(float(abs(normal).max()), 4),
            "stress_max_barrel_A": round(float(abs(high).max()), 4),
            "stress_max_barrel_mW": round(
                float((rh * abs(high).max(axis=1) ** 2).max()), 4
            ),
        }
    write_csv(
        checks / "power-vias.csv",
        (
            "Net",
            "Type",
            "X_mm",
            "Y_mm",
            "Drill_mm",
            "Nearest_pad",
            "L1_to_L3_A",
            "Barrel_mW",
            "Stress_abs_A",
            "Stress_barrel_mW",
        ),
        vias,
    )
    write_csv(
        checks / "power-drops.csv",
        ("Net", "Copper_C", "Loads", "Pin", "Load_A", "Drop_mV"),
        volts,
    )
    return results
