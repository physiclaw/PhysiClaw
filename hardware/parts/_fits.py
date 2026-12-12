"""ISO 273 metric screw clearance hole diameters, and the other fastener
tables the parts share. Plain millimetre floats, standard-library only, so
the sourcing drawing can read them without the CAD kernel.

Three fit classes:
  CLOSE  — tight; better alignment, harder assembly.
  NORMAL — general purpose; default for most mounting.
  LOOSE  — extra clearance; tolerates misalignment.

For FDM-printed parts, real holes print 0.1-0.3 mm undersized. Bump up
by ~0.2 mm above NORMAL, or use LOOSE, when the target is FDM rather
than machined. Test-print a tolerance gauge if unsure.
"""

import math


def positive_mm(name: str, value: float) -> float:
    """Validate a dimension before it reaches a CAD operation or parts list."""
    if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
        raise ValueError(f"{name} must be finite and positive, got {value!r} mm")
    return value


#                              CLOSE     NORMAL    LOOSE
M3_CLOSE, M3_NORMAL, M3_LOOSE = 3.2, 3.4, 3.6
M4_CLOSE, M4_NORMAL, M4_LOOSE = 4.3, 4.5, 4.8
M5_CLOSE, M5_NORMAL, M5_LOOSE = 5.3, 5.5, 5.8
M6_CLOSE, M6_NORMAL, M6_LOOSE = 6.4, 6.6, 7.0


# ── Countersunk flat-head screw heads (ISO 10642 / DIN 7991, 90° included) ────
# Max head Ø = top diameter of the conical recess so an FHCS head seats flush;
# CSK_ANGLE is the included angle (metric flat heads are 90°, not the 82° of
# inch screws). Cut a CounterSinkHole with counter_sink_radius = head/2 and
# counter_sink_angle = CSK_ANGLE.
M3_CSK_HEAD, M4_CSK_HEAD, M5_CSK_HEAD = 6.0, 8.0, 10.0
CSK_ANGLE = 90


# Square nut pockets. W is the width across flats and T is the depth
# along the screw axis. See standard/nut.py for the nut dimensions.
#                    W         T
M3_NUT_W, M3_NUT_T = 5.7, 2.7
M4_NUT_W, M4_NUT_T = 7.3, 3.3
M5_NUT_W, M5_NUT_T = 8.3, 4.0


# The controller board and holder share a centered four-hole pattern.
PCB_HOLE_PITCH = (82.0, 62.0)

# The carrier pins and board sockets use the same header layout.
HDR_PITCH = 2.54
DRIVER_PINS_PER_ROW = 8
DRIVER_ROW_PITCH = 12.7
# The plastic spacer rests on the socket. Only the exposed pin length enters it.
DRIVER_PIN_PROTRUSION = 8.0
DRIVER_SPACER_HEIGHT = 2.5
DRIVER_PIN_INSERTION = DRIVER_PIN_PROTRUSION - DRIVER_SPACER_HEIGHT
