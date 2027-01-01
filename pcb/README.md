# PhysiClaw motion controllers

[Design guide](pcb-design.md) · [Build](#shared-build) · [Outputs](#outputs) · [Order](#order-at-jlcpcb) · [Change parts](#changing-parts) · [Add a controller](#adding-a-controller) · [Releases](#pcb-releases)

Each four-layer board has two TMC2209 drivers and a switched 12 V solenoid
output. Select a board for its pinout, order settings and bench tests.

| Board | Size | Controller | USB | Firmware |
| --- | --- | --- | --- | --- |
| [PCW-MC-01](PCW-MC-01/README.md) | 70 × 50 mm | ESP32-WROOM-32UE-N4 | CP2102N | [Paw](../firmware/README.md#flash-a-board) with `--board pcw` |
| [PCW-MC-C3](PCW-MC-C3/README.md) | 50 × 50 mm PCB with 5.4 mm antenna overhang at the top | ESP32-C3-MINI-1-N4 | Native Serial/JTAG | [ESP32-C3 port required](PCW-MC-C3/README.md#firmware) |
| [PCW-MC-R5](PCW-MC-R5/README.md) | 50 × 50 mm | ESP32-C3FH4X | Native Serial/JTAG | [ESP32-C3 port required](PCW-MC-R5/README.md#firmware) |
| [PCW-MC-S3](PCW-MC-S3/README.md) | 60 × 50 mm | ESP32-S3-WROOM-1U-N16R8 | Native Serial/JTAG | [ESP32-S3 port required](PCW-MC-S3/README.md#firmware) |

## Shared build

Run commands from the repository root with Make and [uv](https://docs.astral.sh/uv/).
Install [KiCad 10 or later](https://www.kicad.org/download/) for builds
and the standard models for 3D views.

| Task | Command |
| --- | --- |
| Run [design tests](../tests/pcb/) without KiCad | `make pcb-check` |
| Check one board without replacing outputs | `make pcb-build ARGS="--board PCW-MC-S3 --check"` |
| Check and export one board | `make pcb-build ARGS="--board PCW-MC-S3"` |
| Check and export all boards | `make pcb-build` |
| Export all boards and remove previous 3D views | `make pcb-build ARGS=--no-3d` |

Every `pcb-build` runs ERC, DRC and schematic parity checks. The `--board`
option accepts any board listed above. If the build cannot find `kicad-cli`,
set `KICAD_CLI` to its path. On headless Linux, use `xvfb-run -a make pcb-build`.

## Manufacturing tests

Use current exports for **all boards** from one KiCad version. Substitute
the `kicad` value from `output/review/manifest.json` for `10.0.8`.

```sh
make pcb-check EXPECTED_KICAD=10.0.8
```

The [order tests](../tests/pcb/test_orders.py) verify hashes, designators,
placement, connectivity and ground returns. They also estimate voltage drop
and USB impedance.

### USB impedance

The [Gerber checks](../tests/pcb/copper.py) measure trace widths, gaps,
mask coverage and ground continuity at selected cross-sections. The
[solver](../tests/pcb/usb_impedance.py) uses the JLC04161H-7628 stackup.

| Section | Reference | Trace width / edge gap | Target | Estimate |
| --- | --- | --- | --- | --- |
| All boards, coupled L1 pair | L2 GND | 0.28 / 0.22 mm | 90 Ω ±10% differential | 89.6 Ω |
| PCW-MC-S3, L1 at R9/R10 | L2 GND | 0.36 / 1.34 mm with ground between traces | 90 Ω ±10% differential | 90.3 Ω |
| PCW-MC-01, L4 D− crossover | L3 GND | 0.364 mm wide, 0.20 mm to ground | 45 Ω ±10% single-ended | 45.1 Ω |

Estimates exclude pads, connector bridges, vias and short fanouts, including
R11/R12 on PCW-MC-C3 and R14/R15 on PCW-MC-R5. Specify 0.20 mm nominal
clearance to adjacent ground pours and request impedance coupon measurements.

## Outputs

Each export replaces [`jlc/`](#order-at-jlcpcb) and
[`review/`](pcb-design.md#8-verify-manufacturing-files) under
`pcb/<board>/output/`. Keep the three HTML files together.

| In `review/` | Contents |
| --- | --- |
| `schematic.html`, `schematic.pdf` | Select a designator in the HTML to locate the part on the PCB. |
| `pcb-routing.en.html`, `pcb-routing.zh.html` | Interactive routing and parts list |
| `view/routing-reference.png`, `view/routing-reference.svg` | Designators and nets by function. Solid lines show L1, dashed centers show L4. |
| `view/probe-map.svg`, `assembly/probe-points.csv` | Probe nets and coordinates in mm |
| `view/` | Layer plots, drill map, mask, paste and optional 3D views |
| `assembly/` | Assembly drawing, parts lists and placement review |
| `checks/` | ERC and DRC reports |
| `manifest.json` | Board revision, KiCad version, counts and checksums |

## Order at JLCPCB

Use one board’s `jlc/` files from a single build or [release](#pcb-releases).
Upload `*-Gerbers.zip` intact to [JLCPCB](https://cart.jlcpcb.com/quote).
For assembly, add `*-BOM.csv` and `*-CPL-mm.csv`. Use `*-panel.jpg` to
check the proposed panel.

### Fabrication

The Gerbers describe one board. Choose **Panel by JLCPCB**. Follow the
linked board settings for stackup, impedance and stencil details.

| Board settings | Panel | Rails | Separation |
| --- | --- | --- | --- |
| [PCW-MC-01](PCW-MC-01/README.md#order-at-jlcpcb) | 70 × 70 mm | 10 mm top and bottom only | V-cut |
| [PCW-MC-C3](PCW-MC-C3/README.md#order-at-jlcpcb) | 70 × 75 mm proposed | 15 mm top, 10 mm on the other three sides | Routed tabs only. Confirm with CAM that the U3, J1 and J3 windows will be milled before SMT. |
| [PCW-MC-R5](PCW-MC-R5/README.md#order-at-jlcpcb) | 70 × 70 mm | 10 mm all around | V-cut |
| [PCW-MC-S3](PCW-MC-S3/README.md#order-at-jlcpcb) | 70 × 70 mm | 10 mm top and bottom, 5 mm sides | Confirm with JLCPCB after rail review |

Specify IPC-4761 Type VII epoxy fill, planarization and copper caps on both
faces for the Ø0.32 mm vias in `sk.gbr`. Build locally for the fill coordinates
and IPC-D-356 netlist in `output/jlc/fabrication/`.

### Assembly

Choose **Standard PCBA**, top-side SMT and wave soldering for the seven
through-hole parts. Allow for assembly losses. Use the board README for
J1 shell instructions and part counts. Follow the [SMT checklist](pcb-design.md#jlc-smt-trial-order)
through the placement preview.

### Production orders only

- Select manual [production file confirmation](https://jlcpcb.com/help/article/how-to-confirm-the-production-file).
  Compare factory Gerbers and panel drawings with the originals and `*-panel.jpg`.
  Check holes, via fill, cuts and clearance around the USB-C and DC jacks.
- For assembly, enable **Confirm Parts Placement**. Compare the factory
  [DFM drawing](https://www.jlc.com/portal/server_guide_53182.html) with
  the silkscreen and routing view.

## Changing parts

1. Update the schematic value, footprint, manufacturer, MPN, LCSC code and
   datasheet. Check notes that reference the part.
2. In `jlc-parts.csv`, keep one row per fitted LCSC code. Match the MPN,
   omit the footprint library prefix and record the catalog footprint ID.
3. In the catalog’s 0° view, measure `From pad` to `To pad` counterclockwise
   from +X. Enter 0, 90, 180 or 270 in `Catalog axis CCW deg`.
4. Measure `CPL offset X mm` and `CPL offset Y mm` from the unrotated
   footprint origin to the placement center. Use X right and Y down.
   The exported CPL uses Y up.
5. Run **Update PCB from Schematic** and [reroute](pcb-design.md#layout-and-routing)
   as needed. [Rebuild the board](pcb-design.md#8-verify-manufacturing-files),
   then check `output/review/assembly/placement-review.csv`.

## Adding a controller

Track only `README.md`, [`jlc-parts.csv`](#changing-parts) and `kicad/` at
the root of `pcb/PCW-MC-XX/`. Put board notes in the README and footprints
in `kicad/libraries/Physiclaw.pretty/`. Name the KiCad project, schematic,
PCB and rules files after the board. Keep temporary files outside this directory.

The [shared build](#shared-build) expects four copper layers and a rectangular
outline 50 mm high with its top left at (100, 50) mm. For other outlines,
adapt the outline check, panel drawing and tests.

Follow the [shared tool checks](#changing-shared-tools) when extending the build.

1. Register width and thermal via counts by designator in [`BOARDS`](build.py).
2. Configure [signal paths](tools/route_flow.py), [assembly labels](tools/kicad_board.py),
   [routing labels](tools/routing_reference.py) and [inspection views](tools/inspection_views.py).
3. Extend the [project tests](../tests/pcb/test_projects.py) and [load model](../tests/pcb/power.py).

## Changing shared tools

Save each board’s `output/jlc/` outside the project before editing.
Rebuild all boards and run the [manufacturing tests](#manufacturing-tests).
Compare each unchanged board’s order files and ZIP contents with its saved
copies. Ignore only known timestamp fields.

## PCB releases

1. After the tests pass, run `make pcb-bundle`. It verifies all builds and
   writes `release-bundle/pcb/<board>.zip`. Each ZIP contains the four
   [order files](#order-at-jlcpcb) in `jlc/` and the three HTML files and
   schematic PDF in `design/`.
2. Tag the build commit `physiclaw-pcb-vX.Y`. Attach approved ZIPs to that
   release. Pass `--latest=false` to `gh release create`.

### Board photos

Replace `physiclaw_pcb_gallery.zip` on the `physiclaw-pcb-gallery` release.
Use lowercase folders at the ZIP root, such as `pcw-mc-r5/`. The gallery
shows `top.jpg`, `bottom.jpg`, then other JPGs alphabetically.

### Update the docs

Before publishing a new board, check the [site audit’s board list](../scripts/check_site_assets.py).
After publishing boards or photos, run `make docs-deploy` to deploy and audit.
Use `make check-site-assets` to repeat the audit without redeploying.

[docs-site](https://github.com/physiclaw/docs-site) uses the highest published
PCB version for [English](https://docs.physiclaw.ai/en/hardware/pcb/) and
[Chinese](https://docs.physiclaw.ai/zh/hardware/pcb/). It links to the tagged
projects, serves the HTML and packages `jlc/` as `<board>-JLC.zip`.
