from build123d import Part, Plane

from hardware.parts.base import BaseCustomPart
from hardware.parts.custom.xy_joint_left import _build_shape


class XyJointRight(BaseCustomPart):
    """Mirror the left joint across its local YZ plane, including its idler nut pockets."""

    def _build(self) -> Part:
        return _build_shape().mirror(Plane.YZ)


if __name__ == "__main__":
    XyJointRight().export()
