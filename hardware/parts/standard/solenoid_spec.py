"""Return spring dimensions shared by the CAD model and Blender, in mm."""

import math

wire_radius = 0.24
base_radius = 6.06
top_radius = 3.48
turns = 4.5
seat_turns = 0.625  # Flat turns at each end keep the coils clear at full stroke.
active_turns = turns - 2 * seat_turns


def winding(samples_per_turn: int) -> list[tuple[float, float, float]]:
    """Angle, wire center radius and fractional lift from housing to retaining clip."""
    profile = []
    for i in range(round(turns * samples_per_turn) + 1):
        turn = i / samples_per_turn
        lift = min(1.0, max(0.0, (turn - seat_turns) / active_turns))
        radius = base_radius + (top_radius - base_radius) * lift
        profile.append((math.tau * turn, radius, lift))
    return profile
