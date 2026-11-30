# PhysiClaw motion controller PCB

PCW-MC-01 v1.0 is a 70 × 50 mm, four-layer ESP32 board that controls two stepper
motors and a 12 V solenoid. Factory and bench qualification are pending.

## Edit the board

Open [PCW-MC-01.kicad_pro](kicad/PCW-MC-01.kicad_pro) in
[KiCad 10](https://www.kicad.org/download/). The project includes its
[symbols](kicad/libraries/Physiclaw.kicad_sym) and
[footprints](kicad/libraries/Physiclaw.pretty/).

1. Edit the schematic. For each new or replacement part, set the value,
   footprint, manufacturer, `MPN`, `LCSC` and datasheet.
2. Update [jlc-parts.csv](jlc-parts.csv). Keep one row per fitted LCSC code.
   Copy the `MPN` from the schematic and enter the footprint name after the
   library prefix in `KiCad footprint`. For surface-mount parts, record the
   catalog footprint ID and two pad numbers (`From pad`, `To pad`). In the
   catalog’s zero-rotation view, measure the angle counterclockwise from +X to the
   line pointing from the first pad to the second. Enter 0, 90, 180 or 270 in
   `Catalog axis CCW deg`.
3. In the PCB Editor, run **Update PCB from Schematic**, route the board,
   refill copper zones and save.

If the outline, stackup or thermal vias change, review the fabrication checks
in [build.py](build.py) and [board_data.py](tools/board_data.py), the
[geometry tests](../tests/pcb/test_board.py) and the order settings below.

## Build

Run the build from the repository root.

```sh
make pcb-build
```

The build runs electrical and design-rule checks, compares the PCB with the
schematic and writes order files and review drawings to `pcb/output/`. For a
custom KiCad installation, set `KICAD_CLI` to the path to `kicad-cli`.

- `make pcb-check` tests board geometry and the routing viewer. It runs without KiCad.
- `make pcb-build ARGS=--3d` also renders populated assembly, top and underside
  views. Install KiCad’s standard 3D model library for this build. Additional
  models are downloaded, verified and cached in `pcb/output/models/`.
  On headless Linux, run `xvfb-run -a make pcb-build ARGS=--3d`.

## Review the design

Open `schematic.html` in `pcb/output/review/`. Select a component reference
to find its footprint in `pcb-routing.html`. Keep the two files together if
you copy them. In the routing viewer, select a trace to highlight its
connections. To find a part in the BOM, select its footprint, then choose
**Bill of materials**.

| In `pcb/output/review/` | Use |
| --- | --- |
| `schematic.pdf` | Print the schematic with KiCad’s page layout. |
| `view/` | Inspect copper layers, USB routing, mask, paste, drills and probe points. Populated 3D images appear here with `--3d`. |
| `assembly/top-assembly.pdf` and `assembly/placement-review.csv` | Check component positions and rotations against JLCPCB’s placement preview. |
| `checks/` and `manifest.json` | Read the rule-check reports, part counts and file checksums. |

## Order at JLCPCB

Use files from the same build in `pcb/output/jlc/`.

| File | Purpose |
| --- | --- |
| `PHYSICLAW-JLC-Gerbers.zip` | Bare-board fabrication, including drills. |
| `PHYSICLAW-JLC-BOM.csv` and `PHYSICLAW-JLC-CPL-mm.csv` | Top-side assembly bill of materials and placements. |
| `PHYSICLAW-JLC-panel.jpg` | Proposed assembly panel for CAM review. |
| `fabrication/PHYSICLAW-JLC-fill-and-cap.csv` | Thermal via locations for filling and capping. |
| `fabrication/PHYSICLAW-JLC.d356` | Netlist for bare-board electrical testing. |

Confirm the **v1.0** requirements with JLCPCB’s CAM team before fabrication.

- **Stackup and impedance.** Specify 1.6 mm FR-4, JLC04161H-7628 (Nan Ya
  NP-155F), with 1 oz outer and 0.5 oz inner copper. Request impedance coupons
  for the L1 USB differential pair (90 Ω ±10%) and the L4 single-ended D−
  crossover (45 Ω ±10%).
- **Vias and slots.** Specify IPC-4761 Type VII epoxy fill, planarization and
  copper caps on both faces for the 44 thermal vias marked in `sk.gbr` in the
  Gerber archive and listed in the fill-and-cap CSV. Tent the two D− signal
  vias near J2 on both faces. Preserve the supplied mask, paste and plated slots.
- **Assembly.** Select top-side Standard SMT assembly and confirm the proposed
  70 × 70 mm panel. The Gerbers and placements use single-board coordinates.
  Check all 100 placements in the preview. The seven through-hole parts are
  listed in `pcb/output/review/assembly/tht-bom.csv`.

## Build tools

| File in `tools/` | Purpose |
| --- | --- |
| [kicad_board.py](tools/kicad_board.py) | Reads KiCad board and schematic files, extracts board geometry and writes board copies for plotting. |
| [board_data.py](tools/board_data.py) | Writes BOMs, placements and via-fill data. Checks drills and stencil apertures. |
| [inspection_views.py](tools/inspection_views.py) | Draws the assembly panel and inspection views for routing, drills, mask, paste and probe points. |
| [board_routes.py](tools/board_routes.py) | Groups copper segments into selectable connections. |
| [routing_labels.py](tools/routing_labels.py) | Positions footprint labels and defines connector and module captions. |
| [board_explorer.py](tools/board_explorer.py) | Generates the schematic and routing HTML viewers. |
| [explorer/page.html](tools/explorer/page.html) | Shared HTML template for both viewers. |
| [explorer/explorer.css](tools/explorer/explorer.css) | Styles the viewers, routing selections and bill of materials. |
| [explorer/schematic.css](tools/explorer/schematic.css) | Sizes schematic sheets on screen and prints one per A4 landscape page. |
| [explorer/routing.js](tools/explorer/routing.js) | Handles mouse and keyboard selection of traces, components and BOM entries. |

## License

Board design and build tools © 2026 QiaoQian. [MIT license](../LICENSE).
See the [library and model sources](kicad/libraries/sources.json) and
[KiCad library license](kicad/libraries/KICAD-LICENSE.md).
