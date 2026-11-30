# PhysiClaw motion controller PCB

PCW-MC-01 v1.0 is a 70 × 50 mm, four-layer ESP32 controller for two stepper
motors and a 12 V solenoid. Factory and bench qualification are pending.

## Edit the board

Open [PCW-MC-01.kicad_pro](kicad/PCW-MC-01.kicad_pro) in KiCad 10. The project
loads its [symbols](kicad/libraries/Physiclaw.kicad_sym) and
[footprints](kicad/libraries/Physiclaw.pretty/) automatically.

1. Edit the schematic. For a new or replacement part, set its value,
   footprint, manufacturer, `MPN`, `LCSC` and datasheet.
2. Keep one row per fitted LCSC code in [jlc-parts.csv](jlc-parts.csv).
   For surface-mount parts, enter the catalog footprint ID and two pad numbers
   (`From pad`, `To pad`). In the catalog’s zero-rotation view, measure the
   direction from the first pad to the second, counterclockwise from +X.
   Enter it in `Catalog axis CCW deg` for the placement export.
3. In the PCB Editor, run **Update PCB from Schematic**, route the board,
   refill the copper zones and save.

If you change the outline, layer stack or thermal pads, update the fabrication
checks in [build.py](build.py) and [board_data.py](tools/board_data.py) and
revise the order settings below. If you rename USB nets or connector
references, check the labels in the generated views.

## Build

Install [KiCad 10](https://www.kicad.org/download/) and Poppler. Make sure
`pdftocairo` is on your `PATH`. If KiCad is in a custom location, set
`KICAD_CLI` to the path to `kicad-cli`.

Run from the repository root.

```sh
make pcb-build
```

The build runs electrical and design-rule checks, compares the PCB with the
schematic, and verifies Gerbers, drills, stencil apertures and placements.

For populated 3D views, install KiCad’s standard 3D model library and run
`make pcb-build ARGS=--3d`. On headless Linux, use
`xvfb-run -a make pcb-build ARGS=--3d`. The first 3D build downloads six
additional models to `pcb/output/models/`. Later builds verify and reuse them.

## Review the design

Open the files in `pcb/output/review/` locally. Keep the two HTML files
together so their links work offline.

| File | What to check |
| --- | --- |
| `schematic.html` | Browse the nine sheets. Click a component reference to find its footprint on the board. |
| `pcb-routing.html` | Click a trace to highlight its connections, or a component to find it in the bill of materials. |
| `view/` | Inspect copper layers, USB routing, mask and paste, drills and probe locations. Populated views appear here with `--3d`. |
| `assembly/top-assembly.pdf` and `assembly/placement-review.csv` | Compare component positions and rotations with JLCPCB’s placement preview. |
| `checks/` and `manifest.json` | Check the electrical and design-rule reports, part counts and file checksums. |

## Order at JLCPCB

Use files from the same build in `pcb/output/jlc/`.

| Purpose | File |
| --- | --- |
| Bare-board fabrication, including drills | `PHYSICLAW-JLC-Gerbers.zip` |
| Top-side assembly BOM and placements | `PHYSICLAW-JLC-BOM.csv` and `PHYSICLAW-JLC-CPL-mm.csv` |
| Proposed assembly panel | `PHYSICLAW-JLC-panel.jpg` |
| Thermal via locations | `fabrication/PHYSICLAW-JLC-fill-and-cap.csv` |
| Bare-board electrical test | `fabrication/PHYSICLAW-JLC.d356` |

Confirm these **v1.0** settings with JLCPCB’s CAM team before fabrication.

- **Stackup.** Specify 1.6 mm FR-4, JLC04161H-7628 (Nan Ya NP-155F), with
  1 oz outer copper and 0.5 oz inner copper. Request USB impedance coupons
  for the L1 differential pair (90 Ω ±10%) and the L4 single-ended D−
  crossover (45 Ω ±10%).
- **Vias and slots.** Specify IPC-4761 Type VII epoxy fill, planarization and
  copper caps on both faces for the 44 thermal holes identified in `sk.gbr`
  and the fill-and-cap CSV. Tent the two D− signal vias by J2 on both sides.
  Preserve the supplied mask, paste and plated slots.
- **Assembly.** Select top-side Standard SMT assembly. The Gerbers and
  placements use single-board coordinates. Confirm the proposed 70 × 70 mm
  panel and check all 100 placements in the preview. The seven through-hole
  parts are listed in `pcb/output/review/assembly/tht-bom.csv`.

## Build tools

[build.py](build.py) uses the following files to generate the order files and design views.

| File in `tools/` | Purpose |
| --- | --- |
| [kicad_board.py](tools/kicad_board.py) | Reads footprints, pads and vias from the KiCad board and writes temporary board copies for assembly and layer drawings. |
| [board_data.py](tools/board_data.py) | Builds JLCPCB bills of materials and placement files, checks drills and stencil apertures, and identifies vias for filling and capping. |
| [inspection_views.py](tools/inspection_views.py) | Draws the assembly panel and static inspection views for USB routing, drills, mask, paste, component references and probe points. |
| [board_routes.py](tools/board_routes.py) | Groups top and bottom copper segments into the physical connections that the routing viewer can highlight. |
| [routing_labels.py](tools/routing_labels.py) | Defines connector and module captions and positions component labels around footprints in the routing viewer. |
| [board_explorer.py](tools/board_explorer.py) | Generates `schematic.html` and `pcb-routing.html` from KiCad plots, board geometry and the bill of materials. |
| [explorer/page.html](tools/explorer/page.html) | Provides the HTML template used to embed each viewer’s content, styles and optional script. |
| [explorer/explorer.css](tools/explorer/explorer.css) | Sets shared page styles and controls the routing diagram, selection colors and responsive bill of materials. |
| [explorer/schematic.css](tools/explorer/schematic.css) | Sizes schematic sheets on screen and prints one sheet per A4 landscape page. |
| [explorer/routing.js](tools/explorer/routing.js) | Handles pointer and keyboard selection, highlights connected copper and links components to their bill-of-materials entries. |

## License

Board design and build tools © 2026 QiaoQian. [MIT license](../LICENSE).
For library attributions and 3D model sources, see the
[source list](kicad/libraries/sources.json) and [KiCad library license](kicad/libraries/KICAD-LICENSE.md).
