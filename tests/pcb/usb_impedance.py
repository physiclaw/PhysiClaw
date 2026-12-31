"""2-D quasi-static impedance of coated USB traces on JLC04161H-7628.

Dimensions in mm. See pcb/README.md for the measured sections and model limits.
"""

from functools import cache
from itertools import pairwise

import numpy as np
from scipy.sparse import coo_matrix  # type: ignore[import-untyped]
from scipy.sparse.linalg import spsolve  # type: ignore[import-untyped]

from pcb.tools.board_data import require
from pcb.tools.kicad_board import Board, children, values

DIELECTRIC_MM = 0.2104
DIELECTRIC_ER = 4.4
MASK_MM = 0.01524


def check_stackup(board: Board, side: str) -> None:
    """The impedance model assumes the same 7628 prepreg on either outer layer."""
    (stack,) = children(children(board.tree, "setup")[0], "stackup")
    layers = {layer[1]: layer for layer in children(stack, "layer")}
    dielectric = layers[{"F": "dielectric 1", "B": "dielectric 3"}[side]]
    require(
        values(dielectric, "thickness") == [DIELECTRIC_MM]
        and values(dielectric, "epsilon_r") == [DIELECTRIC_ER]
        and values(dielectric, "material") == ["FR4 (7628)"]
        and values(layers[side + ".Cu"], "thickness") == [0.035]
        and values(layers[side + ".Mask"], "thickness") == [MASK_MM],
        f"Update the USB impedance model for {board.name} {side}.Cu",
    )


def _mesh(edges, step, rate):
    """Grade the spacing outwards from every material interface."""
    points = []
    for a, b in pairwise(edges):
        n = max(
            1, int(np.ceil(np.log1p((b - a) * (rate - 1) / (2 * step)) / np.log(rate)))
        )
        t = rate ** np.arange(n + 1) - 1
        d = (b - a) * t / (2 * t[-1])
        points.extend([a + d[:-1], b - d[:0:-1]])
    return np.r_[np.concatenate(points), edges[-1]]


@cache
def impedance(
    width: float,
    pitch: float,
    ground_gap: float,
    *,
    center_ground: bool = False,
    height: float = DIELECTRIC_MM,
    er: float = DIELECTRIC_ER,
    step: float = 0.0003,
    rate: float = 1.145,
) -> float:
    """Return differential ohms, or single-ended ohms at zero pitch."""
    thickness = 0.04064  # 1 oz finished outer copper, including plating
    inset = 0.01778 / 2  # etch taper per side
    base, coat = 0.03048, MASK_MM  # mask in the gaps and on copper
    a = (pitch - width) / 2 if pitch else 0.0
    b = (pitch + width) / 2
    assert width > 2 * inset and ground_gap > 2 * coat
    assert not pitch or a > coat
    limit = b + 4.4
    strips = [(a, b), (b + ground_gap, limit)]
    if center_ground:
        assert a > ground_gap + inset
        strips.append((0.0, a - ground_gap))

    # Warp a rectangular mesh so that elements meet the sloped copper edges.
    offsets = {0.0: 0.0, limit: 0.0}
    for left, right in strips:
        if left > 0:
            offsets[left] = offsets[left - coat] = inset
        if right < limit:
            offsets[right] = offsets[right + coat] = -inset
    edges = sorted(offsets)
    x = _mesh(edges, step, rate)
    z = _mesh([-height, 0.0, base, thickness, thickness + coat, 4.4], step, rate)
    horizontal, vertical = np.meshgrid(x, z)
    taper = np.interp(horizontal, edges, [offsets[k] for k in edges])
    warped = horizontal + np.clip(vertical / thickness, 0.0, 1.0) * taper

    def copper(left, right):
        return (
            (horizontal >= left - 1e-9)
            & (horizontal <= right + 1e-9)
            & (vertical >= -1e-9)
            & (vertical <= thickness + 1e-9)
        )

    # Odd mode has a virtual ground between the traces. For a single line
    # the mirror plane bisects the signal and has zero normal electric flux.
    fixed = vertical == -height
    if pitch:
        fixed |= horizontal == 0
    for left, right in strips:
        fixed |= copper(left, right)
    voltage = copper(a, b).ravel().astype(float)
    free = (~fixed).ravel()

    # Split each cell into two linear triangles with constant field gradients.
    n = len(x)
    start = np.arange(horizontal.size).reshape(horizontal.shape)[:-1, :-1].ravel()
    triangles = np.vstack(
        (start[:, None] + [0, 1, n + 1], start[:, None] + [0, n + 1, n])
    )
    xc = horizontal.ravel()[triangles].mean(1)
    zc = vertical.ravel()[triangles].mean(1)
    masked = zc < base
    for left, right in strips:
        masked |= (zc < thickness + coat) & (xc > left - coat) & (xc < right + coat)
    dielectric = np.where(zc < 0, er, np.where(masked, 3.8, 1.0))
    points = np.stack((warped.ravel()[triangles], vertical.ravel()[triangles]), axis=2)
    d = np.roll(points, -1, axis=1) - np.roll(points, 1, axis=1)
    area2 = d[:, 0, 0] * d[:, 1, 1] - d[:, 0, 1] * d[:, 1, 0]
    assert area2.min() > 0
    stiffness = (d @ d.transpose(0, 2, 1)) / (2 * area2[:, None, None])
    i, j = np.broadcast_arrays(triangles[:, :, None], triangles[:, None, :])

    def capacitance(epsilon):
        matrix = coo_matrix(
            ((stiffness * epsilon).ravel(), (i.ravel(), j.ravel())),
            shape=(voltage.size, voltage.size),
        ).tocsr()
        potential = voltage.copy()
        potential[free] = spsolve(matrix[free][:, free], -(matrix @ voltage)[free])
        return potential @ (matrix @ potential)

    # Capacitances are normalized by epsilon_0. The factor two converts odd
    # mode to differential, or restores the missing half of a single strip.
    factor = 2.0 if pitch else 0.5
    return float(
        factor
        * 376.73031366
        / np.sqrt(capacitance(1.0) * capacitance(dielectric[:, None, None]))
    )
