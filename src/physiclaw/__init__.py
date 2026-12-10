"""Expose the PhysiClaw controller and installed package version.

Loading the controller on first access keeps metadata-only imports independent of
the hardware and vision libraries.
"""

from importlib.metadata import PackageNotFoundError, version
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from physiclaw.core.orchestration import PhysiClaw

try:
    __version__ = version("physiclaw")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0+local"

__all__ = ["PhysiClaw", "__version__"]


def _load_attribute(name: str) -> "type[PhysiClaw]":
    if name == "PhysiClaw":
        from physiclaw.core import PhysiClaw as _P

        return _P
    raise AttributeError(f"module 'physiclaw' has no attribute {name!r}")


# Hide the fallback from type checkers so they reject misspelled imports.
if not TYPE_CHECKING:
    __getattr__ = _load_attribute
