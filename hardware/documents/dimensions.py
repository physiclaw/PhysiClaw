"""Resolve authored document fields from the same dimensions as CAD.

Only named uppercase tokens are substituted; prose such as {inquiry} is
left for its own renderer. No expressions or code are evaluated.
"""

import re
from typing import cast

from hardware.assembly import travel_ranges as travel
from hardware.documents import BuildError
from hardware.parts.standard import extrusion_spec
from hardware.parts.standard.mgn9h_spec import rail_hole_count

_TOKEN = re.compile(r"\{([A-Z][A-Z0-9_]*)\}")


def dimension_values() -> dict[str, float]:
    x_holes = rail_hole_count(travel.X_RAIL_LENGTH)
    y_fasteners = 2 * rail_hole_count(travel.Y_RAIL_LENGTH)
    return {
        "X_TRAVEL": travel.X_TRAVEL,
        "Y_TRAVEL": travel.Y_TRAVEL,
        "X_RAIL_LENGTH": travel.X_RAIL_LENGTH,
        "Y_RAIL_LENGTH": travel.Y_RAIL_LENGTH,
        "X_BEAM_LENGTH": travel.X_BEAM_LENGTH,
        "X_EXTRUSION_LENGTH": travel.X_EXTRUSION_LENGTH,
        "Y_EXTRUSION_LENGTH": travel.Y_EXTRUSION_LENGTH,
        "PHONE_BED_BEAM_LENGTH": travel.PHONE_BED_BEAM_LENGTH,
        "X_RAIL_FASTENERS": x_holes,
        "Y_RAIL_FASTENERS": y_fasteners,
        # The authored BOM also includes eight fixed M3x8 screws (belt clamp
        # and solenoid mount) and four fixed M3 drop-in nuts (phone bed).
        "BHCS_M3X8_QTY": x_holes + y_fasteners + 8,
        "TNUT_DROPIN_M3_QTY": x_holes + y_fasteners + 4,
        "Y_EXTRUSION_FAR_HOLE": travel.Y_EXTRUSION_LENGTH
        - extrusion_spec.cb_end_offset,
        "PHONE_BED_FAR_HOLE": travel.PHONE_BED_BEAM_LENGTH
        - extrusion_spec.end_hole_offset,
    }


def resolve_dimensions[T](data: T, *, source: str) -> T:
    """Expand dimensions in plain JSON data. Keep part IDs literal for BOM joins."""
    values = dimension_values()

    def replace(match: re.Match[str]) -> str:
        name = match[1]
        if name not in values:
            raise BuildError(f"{source}: unknown hardware dimension {{{name}}}")
        return f"{values[name]:g}"

    def walk(value: object) -> object:
        if isinstance(value, str):
            return _TOKEN.sub(replace, value)
        if isinstance(value, list):
            return [walk(item) for item in value]
        if isinstance(value, dict):
            return {
                key: item if key == "part_id" else walk(item)
                for key, item in value.items()
            }
        return value

    return cast(T, walk(data))
