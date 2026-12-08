"""Prepare the X rail with its slider centered and a fastener in every mount hole.

The Y-rail procedure supplies the screw and hammer T-nut placements.
The X rail uses X_RAIL_LENGTH and its midpoint aligns with world X = 0
when mounted on the crossbeam.
"""

from hardware.assembly.procedures.linear_10_y import LI10Y
from hardware.assembly.travel_ranges import X_RAIL_LENGTH


class LI32X(LI10Y):
    compound_label = "linear_32_x"
    rail_length = X_RAIL_LENGTH  # mm — see assembly/travel_ranges.py
    slider_position = 0.5  # slider centered along the rail
