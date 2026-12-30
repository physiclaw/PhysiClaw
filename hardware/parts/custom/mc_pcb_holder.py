"""PCW-MC-01 and PCW-MC-R5 mounting rail. Print two and rotate one 180° about Z."""

import math

from build123d import (
    MM,
    Align,
    Box,
    BuildPart,
    BuildSketch,
    Circle,
    Cylinder,
    Hole,
    Locations,
    Mode,
    Part,
    Plane,
    Rectangle,
    RectangleRounded,
    extrude,
    fillet,
)

from hardware.parts.base import BaseCustomPart, built_part
from hardware.parts.standard.extrusion_spec import cell_offset
from hardware.parts.standard.nut import SPECS as NUT_SPECS

# ── Rail and M5 mounting tab ─────────────────────────────────────────────────
rail_width = 9.5 * MM
thickness = 4 * MM  # M5×10 seats directly on the tab and enters the slot 6 mm
corner_r = 2 * MM
tab_x = 13 * MM
tab_y = -cell_offset  # the other rail uses the opposite 2040 slot
tab_r = 6.4 * MM
tab_bore_d = 6 * MM
neck_width = 9 * MM
neck_fillet = 1.5 * MM

# ── PCB supports ─────────────────────────────────────────────────────────────
# Midway between the 42 and 42.5 mm rows. Each screw shifts 0.125 mm.
post_pitch = 42.25 * MM
post_y = post_pitch / 2
block_centers = [(0, -post_y), (0, post_y)]
block_top_z = 7 * MM
post_height = 3 * MM
post_top_z = block_top_z + post_height  # PCB underside
post_x = -0.2 * MM  # shift post and bore together to clear the MC-R5 USB plug
post_d = 7 * MM
post_bore_d = 4.2 * MM

# ── Side pockets for the M3 square nuts ──────────────────────────────────────
# The nut slides level under a 1 mm roof. The M3×10 screw pulls it up.
nut = NUT_SPECS["square"]["M3"]
nut_travel = 0.65 * MM  # adjustment in either direction along the rail
pocket_width = nut["af"] + 2 * nut_travel
pocket_height = nut["thickness"] + 0.6 * MM
pocket_top_z = block_top_z - 1 * MM
pocket_stop_x = nut["af"] / 2 + 0.5 * MM
pocket_depth = rail_width / 2 + pocket_stop_x

# ── Lightening windows ───────────────────────────────────────────────────────
# Keep both ends solid and leave a crossbar in line with the M5 screw.
rib_width = 2 * MM
window_width = rail_width - 2 * rib_width
bridge_width = 2.5 * MM
window_r = 1.8 * MM
window_end_y = post_y - rail_width / 2 - 0.5 * MM
window_spans = (
    (-window_end_y, tab_y - bridge_width / 2),
    (tab_y + bridge_width / 2, window_end_y),
)


class McPcbHolder(BaseCustomPart):
    def _build(self) -> Part:
        with BuildPart() as my_part:
            with BuildSketch() as base:
                RectangleRounded(rail_width, post_pitch + rail_width, corner_r)
                with Locations((tab_x / 2, tab_y)):
                    Rectangle(tab_x, neck_width)
                with Locations((tab_x, tab_y)):
                    Circle(tab_r)
                    Circle(tab_bore_d / 2, mode=Mode.SUBTRACT)

                neck_corners = [
                    v
                    for v in base.vertices()
                    if math.isclose(abs(v.Y - tab_y), neck_width / 2)
                ]
                fillet(neck_corners, radius=neck_fillet)
                for start, end in window_spans:
                    with Locations((0, (start + end) / 2)):
                        RectangleRounded(
                            window_width, end - start, window_r, mode=Mode.SUBTRACT
                        )
            extrude(amount=thickness)

            with BuildSketch(Plane.XY.offset(thickness)):
                with Locations(*block_centers):
                    RectangleRounded(rail_width, rail_width, corner_r)
            extrude(amount=block_top_z - thickness)

            with Locations(*block_centers):
                with Locations((post_x, 0, post_top_z)):
                    Cylinder(
                        post_d / 2,
                        post_height,
                        align=(Align.CENTER, Align.CENTER, Align.MAX),
                    )
                    Hole(radius=post_bore_d / 2)

                # Cut from the blind stop back to the open edge at -X.
                with Locations((pocket_stop_x, 0, pocket_top_z)):
                    Box(
                        pocket_depth,
                        pocket_width,
                        pocket_height,
                        align=(Align.MAX, Align.CENTER, Align.MAX),
                        mode=Mode.SUBTRACT,
                    )
        return built_part(my_part)


if __name__ == "__main__":
    McPcbHolder(qty=2).export()
