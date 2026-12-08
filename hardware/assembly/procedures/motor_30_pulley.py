"""Seat a 20-tooth GT2 drive pulley on each motor shaft.

Each motor supplies a placement plane aligned with its shaft and D-flat.
The motor standoffs and pulley gaps together put motor A on the lower belt
plane and motor B on the upper plane.
"""

from build123d import Compound, Location

from hardware.assembly.base import ASSEMBLED_CAM0, EXPLODED_CAM1, BaseAssembly
from hardware.assembly.procedures.motor_21_frame import MO21Frame
from hardware.assembly.projection import MAIN_FRAME_VIEW, Camera
from hardware.parts.standard.pulley import Pulley2GT20T

# Gaps are measured from the bracket seat along the shaft. The 4 mm
# difference in motor standoffs and the 5 mm difference here place the
# pulley bands 9 mm apart, matching the two idler planes.
LEFT_PULLEY_GAP = 0  # mm, hub flush with the seat
RIGHT_PULLEY_GAP = 5  # mm
PULLEY_EXPLODE = 30  # mm along world -Y


class MO30Pulley(BaseAssembly):
    camera = [MAIN_FRAME_VIEW, Camera(-64.27, 40.48, -110.78)]
    views = [EXPLODED_CAM1, ASSEMBLED_CAM0]

    def _build(self) -> Compound:
        # Build the prior step and keep the instance so we can read
        # the pulley_plane hooks for both motors. The base is always
        # assembled — only the pulleys themselves move in exploded
        # mode (PULLEY_EXPLODE below).
        frame = MO21Frame(exploded=False)
        frame_compound = frame.build()

        pulleys = []
        for plane, gap in (
            (frame.base.pulley_plane, LEFT_PULLEY_GAP),
            (frame.pulley_plane, RIGHT_PULLEY_GAP),
        ):
            pulley = Pulley2GT20T(kind="pulley").build()
            # Lift the pulley along its native +Z (the shaft axis)
            # FIRST, then apply the plane so the gap maps to the
            # shaft direction in world coords.
            pulley.move(Location((0, 0, gap)))
            pulley.move(Location(plane))
            # Exploded: pull the pulley outboard along world -Y (the
            # shaft axis) — applied AFTER the plane, so the translation
            # is in world coords.
            if self.exploded:
                pulley.move(Location((0, -PULLEY_EXPLODE, 0)))
            pulleys.append(pulley)

        return Compound(
            label="motor_30_pulley",
            children=[
                frame_compound,
                *pulleys,
            ],
        )
