"""Trace closed 1020 and 2040 section outlines from the CAD profile dimensions."""

from collections.abc import Callable, Iterable, Sequence

from hardware.documents import BuildError
from hardware.parts.standard import extrusion_spec as spec

Point = tuple[float, float]
type Symmetry = tuple[Callable[[float, float], Point], bool]

# The square's eight symmetries in order round the profile, each with
# whether it reverses the traversal direction (the reflections do). The
# 2020 cell's eighth-wedge chain runs from the +X slot floor to the
# top-right corner; its images under these, joined in this order, are the
# cell's boundary.
SYMMETRIES: tuple[Symmetry, ...] = (
    (lambda x, y: (x, y), False),
    (lambda x, y: (y, x), True),
    (lambda x, y: (-y, x), False),
    (lambda x, y: (-x, y), True),
    (lambda x, y: (-x, -y), False),
    (lambda x, y: (-y, -x), True),
    (lambda x, y: (y, -x), False),
    (lambda x, y: (x, -y), True),
)


def _trace(
    chain: Sequence[Point],
    groups: Iterable[tuple[Symmetry, Point]],
) -> list[Point]:
    """Join the images of ``chain`` under ``groups`` — (symmetry, offset)
    pairs, in order — into one closed polygon. Each image continues from
    the last (a shared seam vertex is dropped), as is the closing vertex."""
    pts: list[Point] = []
    for (fn, reverse), (dx, dy) in groups:
        image = [fn(x, y) for x, y in chain]
        if reverse:
            image.reverse()
        image = [(x + dx, y + dy) for x, y in image]
        if pts and _same(image[0], pts[-1]):
            image = image[1:]
        pts.extend(image)
    if _same(pts[0], pts[-1]):
        pts.pop()
    return pts


def _same(a: Point, b: Point) -> bool:
    return abs(a[0] - b[0]) < 1e-9 and abs(a[1] - b[1]) < 1e-9


def outline_2040() -> list[Point]:
    """The 2040's outer boundary: two 2020 cells at ±cell_offset, joined
    where their facing slots meet. The right cell contributes its six
    outward chains (from the bottom seam round to the top seam), the left
    cell its six; the facing-slot chains become the channel."""
    chain = spec.wedge_vertices[1:]  # the centre point is interior
    right = [(SYMMETRIES[k], (spec.cell_offset, 0.0)) for k in (5, 6, 7, 0, 1, 2)]
    left = [(SYMMETRIES[k], (-spec.cell_offset, 0.0)) for k in (1, 2, 3, 4, 5, 6)]
    return _trace(chain, right + left)


def channel_2040() -> list[Point]:
    """The 2040's central channel: the two facing T-slot voids merged with
    the rectangular through-channel the model subtracts. The rectangle's
    sides must fall on the voids' flat cavity tops and its height must stay
    inside the cell, which is what makes this a sixteen-vertex polygon; the
    spec is checked for that rather than trusted."""
    w1, w2, w3, w4 = spec.wedge_vertices[1:5]
    floor = spec.cell_offset - w1[0]  # slot floor, from the profile centre
    belly = spec.cell_offset - w3[0]  # where the rib meets the cavity top
    inner = spec.cell_offset - w4[0]  # where the cavity top ends
    hx, hy = spec.slot_w / 2, spec.slot_h / 2
    if not (inner < hx < belly and w3[1] < hy < spec.leg):
        raise BuildError(
            "the 2040 channel rectangle no longer meets the T-slot voids where "
            "this drawing traces it — extrusion_spec changed; revisit channel_2040()"
        )
    top = w3[1]
    return [
        (-floor, -w2[1]),
        (-floor, w2[1]),
        (-belly, top),
        (-hx, top),
        (-hx, hy),
        (hx, hy),
        (hx, top),
        (belly, top),
        (floor, w2[1]),
        (floor, -w2[1]),
        (belly, -top),
        (hx, -top),
        (hx, -hy),
        (-hx, -hy),
        (-hx, -top),
        (-belly, -top),
    ]


def outline_1020() -> list[Point]:
    """The 1020's boundary, centred like the 2040's: the right half-profile
    and its mirror, shifted down by half the height (the CAD's native Y=0
    is the bottom face)."""
    half = spec.half_vertices_1020
    dy = spec.half_x_1020 / 2
    right = [(x, y - dy) for x, y in half]
    return right + [(-x, y) for x, y in reversed(right[1:-1])]
