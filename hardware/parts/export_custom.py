"""Export each custom part as a STEP file.

From the repository root, run uv run --locked --group cad python -m hardware parts --custom.
"""

from hardware.parts.catalog import CUSTOM_PARTS
from hardware.parts.export import export_all as export_all
from hardware.parts.export import export_main

ALL_PARTS = [part(qty=qty) for part, qty, _, _ in CUSTOM_PARTS]


if __name__ == "__main__":
    export_main(ALL_PARTS, __doc__)
