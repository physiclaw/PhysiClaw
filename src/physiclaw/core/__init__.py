"""Control a phone through a camera, a stylus and a phone-side bridge.

Start with ``PhysiClaw`` for Python actions or ``server.app.build_server`` to
see how the MCP tools, HTTP routes and devices are connected.

* ``server`` exposes the control API and the phone's LAN routes.
* ``setup`` connects devices, runs calibration steps and records diagnostics.
* ``orchestration`` serializes gestures and annotated views. Plain previews can run concurrently.
* ``hardware`` controls the camera, arm and stylus.
* ``calibration`` measures and saves coordinate mappings.
* ``geometry`` defines coordinate transforms and on-screen target positions.
* ``bridge`` tracks phone-page state, clipboard transfers and screenshot uploads.
* ``vision`` detects screen elements and measures image quality and change.
"""

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from physiclaw.core.orchestration import PhysiClaw

__all__ = ["PhysiClaw"]


def _load_attribute(name: str) -> "type[PhysiClaw]":
    # Defer the camera and serial imports until a caller requests the action API.
    if name == "PhysiClaw":
        from physiclaw.core.orchestration import PhysiClaw as _P

        return _P
    raise AttributeError(f"module 'physiclaw.core' has no attribute {name!r}")


if not TYPE_CHECKING:
    __getattr__ = _load_attribute
