"""Bake flexible parts into native Blender curves, modifiers and shape keys.

These channels in the part list need more than a rigid transform. Keep the
same order as the original part library when adding objects to each scene.
"""

from collections.abc import Sequence
from typing import Any

from numpy.typing import NDArray

from hardware.blender.bake import belts, tube, wires
from hardware.blender.scene import tools

LOWER_BELT, UPPER_BELT = 334, 335
DYNAMIC = frozenset((LOWER_BELT, UPPER_BELT, tube.SUPPORT, tube.WRAP, *wires.LEADS))


def build(objects: Sequence[Any], states: NDArray[Any], times: NDArray[Any]) -> None:
    """Bake only the flexible parts present in the current chapter."""
    for ident in sorted(DYNAMIC):
        obj = objects[ident] if ident < len(objects) else None
        if obj is None:
            continue
        rows = states[:, ident]
        tools.visibility(obj, rows[:, 4] <= 0)
        if ident in (LOWER_BELT, UPPER_BELT):
            belts.build(obj, ident == UPPER_BELT, rows)
        elif ident in (tube.SUPPORT, tube.WRAP):
            tube.build(obj, ident, states, times)
        else:
            wires.build(obj, ident, states, times)
