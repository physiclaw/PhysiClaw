"""Expose the PhysiClaw controller and installed package version.

Loading the controller on first access keeps metadata-only imports independent of
the hardware and vision libraries.
"""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("physiclaw")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "0.0.0+local"

__all__ = ["PhysiClaw", "__version__"]


def __getattr__(name: str):
    if name == "PhysiClaw":
        from physiclaw.core import PhysiClaw as _P

        return _P
    raise AttributeError(f"module 'physiclaw' has no attribute {name!r}")
