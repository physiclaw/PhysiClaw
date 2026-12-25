# PhysiClaw motion controllers

Both four-layer boards drive two stepper motors and a 12 V solenoid.
Each board has its own KiCad project, libraries and parts catalog.

| Board | Size | Controller | USB | Firmware |
| --- | --- | --- | --- | --- |
| [PCW-MC-01](PCW-MC-01/README.md) | 70 × 50 mm | ESP32-WROOM-32UE-N4 | CP2102N | [Paw](../firmware/README.md#flash-a-board) with `--board pcw` |
| [PCW-MC-R5](PCW-MC-R5/README.md) | 50 × 50 mm | ESP32-C3FH4X | Native Serial/JTAG | [ESP32-C3 port required](PCW-MC-R5/README.md#firmware) |

## Shared build

Install Make, [uv](https://docs.astral.sh/uv/) and [KiCad 10 or later](https://www.kicad.org/download/)
with the standard 3D models. Run from the repository root.

| Command | Result |
| --- | --- |
| `make pcb-build` | Check and export both boards with 3D views |
| `make pcb-build ARGS="--board PCW-MC-01"` | Build MC-01 only |
| `make pcb-build ARGS="--board PCW-MC-R5"` | Build R5 only |
| `make pcb-build ARGS=--no-3d` | Build both boards without 3D views and remove old renders |
| `make pcb-build ARGS=--check` | Run ERC, DRC and schematic parity checks without replacing outputs |
| `make pcb-check` | Run the [design tests](../tests/pcb/) without KiCad |

Set `KICAD_CLI` to the executable path if [build.py](build.py) cannot find
`kicad-cli`. On headless Linux, use `xvfb-run -a make pcb-build`.

## Outputs

Each board writes to `pcb/<board>/output/`. Use `jlc/` for [orders](#order-at-jlcpcb)
and `review/` for design checks.

| Path under `review/` | Contents |
| --- | --- |
| `schematic.html` | Select a reference to locate the part on the PCB |
| `schematic.pdf` | All nine schematic sheets |
| `pcb-routing.en.html`, `pcb-routing.zh.html` | Interactive routing and parts list |
| `view/` | Layer plots, routing, component and probe maps, drills, mask, paste and 3D views |
| `assembly/` | Assembly drawing, parts lists, placement review and probe coordinates |
| `checks/` | KiCad ERC and DRC reports |
| `manifest.json` | Board, revision, KiCad version, part counts and checksums |

Keep both routing pages beside `schematic.html`.

## Verify both orders

After `make pcb-build`, run `make pcb-check EXPECTED_KICAD=10.0.8`
using the KiCad version printed by the build. The [manufacturing tests](../tests/pcb/test_orders.py)
used in [CI](../.github/workflows/pcb.yml) check filenames, checksums, placement,
copper connectivity and ground returns. They also estimate DC voltage drops.

## Order at JLCPCB

Verify the board and revision in `review/manifest.json`. Upload the three
`jlc/` files for your board as a single-board design.

| Upload | PCW-MC-01 | PCW-MC-R5 |
| --- | --- | --- |
| Gerbers and drills | `PHYSICLAW-PCW-MC-01-Gerbers.zip` | `PHYSICLAW-PCW-MC-R5-Gerbers.zip` |
| Bill of materials | `PHYSICLAW-PCW-MC-01-BOM.csv` | `PHYSICLAW-PCW-MC-R5-BOM.csv` |
| Placement (mm, degrees) | `PHYSICLAW-PCW-MC-01-CPL-mm.csv` | `PHYSICLAW-PCW-MC-R5-CPL-mm.csv` |

`*-panel.jpg` shows the proposed 70 × 70 mm panel. The via-fill coordinates
and IPC-D-356 netlist are in `jlc/fabrication/`.

1. Use the [MC-01](PCW-MC-01/README.md#order-at-jlcpcb)
   or [R5](PCW-MC-R5/README.md#order-at-jlcpcb) stackup and impedance settings.
   Specify IPC-4761 Type VII epoxy fill, planarization and copper caps on
   both faces for the Ø0.32 mm vias in `sk.gbr`.
2. Check stock by LCSC code and allow for assembly losses. Select top-side
   SMT and wave soldering for the seven through-hole parts. Specify how to
   solder all four J1 shell tabs.
3. Compare [JLC’s DFM drawing](https://www.jlc.com/portal/server_guide_53182.html)
   with `review/assembly/top-assembly.pdf` and the top silkscreen. Check
   centers, pin 1 and polarity. JLC and the catalog can use different 0° orientations.

## Changing parts

1. Update the schematic value, footprint, manufacturer, MPN, LCSC code and
   datasheet. Check notes that mention the designator.
2. Keep one row per fitted LCSC code in the board’s `jlc-parts.csv`.
   Match the schematic MPN and omit the library prefix from the footprint name.
3. Record the catalog footprint ID. In its 0° view, measure the angle from
   `From pad` to `To pad` counterclockwise from +X. Enter 0, 90, 180 or 270
   in `Catalog axis CCW deg`.
4. Enter the placement center relative to the unrotated KiCad footprint
   origin in `CPL offset X mm` and `CPL offset Y mm`. Positive X points
   right and positive Y points down. The exported CPL uses Y up.
5. In KiCad, run **Update PCB from Schematic**, route, refill zones and save.
   Rebuild and check `review/assembly/placement-review.csv`.
