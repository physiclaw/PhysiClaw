# PhysiClaw motion controllers

Each four-layer board has two TMC2209 stepper drivers and one switched 12 V solenoid output.

| Board | Size | Controller | USB | Firmware |
| --- | --- | --- | --- | --- |
| [PCW-MC-01](PCW-MC-01/README.md) | 70 × 50 mm | ESP32-WROOM-32UE-N4 | CP2102N | [Paw](../firmware/README.md#flash-a-board) with `--board pcw` |
| [PCW-MC-R5](PCW-MC-R5/README.md) | 50 × 50 mm | ESP32-C3FH4X | Native Serial/JTAG | [ESP32-C3 port required](PCW-MC-R5/README.md#firmware) |
| [PCW-MC-S3](PCW-MC-S3/README.md) | 60 × 50 mm | ESP32-S3-WROOM-1U-N16R8 | Native Serial/JTAG | [ESP32-S3 port required](PCW-MC-S3/README.md#firmware) |

## Shared build

Install Make, [uv](https://docs.astral.sh/uv/) and [KiCad 10 or later](https://www.kicad.org/download/)
with the standard 3D models. Run the commands from the repository root.

| Command | Result |
| --- | --- |
| `make pcb-build` | Check and export all three boards, including 3D views |
| `make pcb-build ARGS="--board PCW-MC-S3"` | Build one board using any name from the table above |
| `make pcb-build ARGS=--no-3d` | Export all boards and remove previous 3D views |
| `make pcb-build ARGS=--check` | Run ERC, DRC and schematic parity checks without replacing outputs |
| `make pcb-check` | Run the [design tests](../tests/pcb/) without KiCad |

Set `KICAD_CLI` if [build.py](build.py) cannot find `kicad-cli`. On headless
Linux, use `xvfb-run -a make pcb-build`. The build reuses verified 3D views
when the rendering inputs and KiCad version are unchanged.

## Outputs

Each build writes [JLCPCB order files](#order-at-jlcpcb) to
`pcb/<board>/output/jlc/` and the following files to `pcb/<board>/output/review/`.

| Path | Contents |
| --- | --- |
| `schematic.html`, `schematic.pdf` | Nine schematic sheets. Select a reference in the HTML to locate the part on the PCB. |
| `pcb-routing.en.html`, `pcb-routing.zh.html` | Interactive routing and parts list. Keep both files beside `schematic.html`. |
| `view/routing-reference.svg`, `view/routing-reference.png` | Component-side map with designators and nets colored by function. Solid lines show L1, dashed centers show L4. |
| `view/probe-map.svg`, `assembly/probe-points.csv` | Test pad locations, nets and coordinates in mm |
| `view/` | Layer plots, drill map, mask, paste and optional 3D views |
| `assembly/` | Assembly drawing, parts lists and placement review |
| `checks/` | ERC and DRC reports |
| `manifest.json` | Board revision, KiCad version, part counts and checksums |

## Manufacturing tests

After building all three boards, run `make pcb-check EXPECTED_KICAD=10.0.8`
with the KiCad version printed by the build. The [order tests](../tests/pcb/test_orders.py)
verify file hashes, designators, placement, copper connectivity and ground
returns. They also estimate DC voltage drop and USB impedance. The tests
work with or without 3D views.

### USB impedance

The [Gerber checks](../tests/pcb/copper.py) measure trace widths, gaps,
mask coverage and ground continuity at selected cross sections. The
[2D solver](../tests/pcb/usb_impedance.py) assumes the JLC04161H-7628 stackup.

| Section | Reference | Trace width / edge gap | Target | Estimate |
| --- | --- | --- | --- | --- |
| All boards, coupled L1 pair | L2 GND | 0.28 / 0.22 mm | 90 Ω ±10% differential | 89.6 Ω |
| PCW-MC-S3, L1 at R9/R10 | L2 GND | 0.36 / 1.34 mm with ground between traces | 90 Ω ±10% differential | 90.3 Ω |
| PCW-MC-01, L4 D− crossover | L3 GND | 0.364 mm wide, 0.20 mm to ground | 45 Ω ±10% single-ended | 45.1 Ω |

The model excludes pads, connector bridges, via transitions and short fanouts,
including R14/R15 on PCW-MC-R5. Specify 0.20 mm nominal clearance to adjacent
ground pours and ask the fabricator for impedance coupon measurements.

## PCB releases

After the tests pass, run `make pcb-bundle`. It verifies the sources and
packaged files against each build manifest and writes
`release-bundle/pcb/<board>.zip`.

| Folder | Files |
| --- | --- |
| `jlc/` | `*-Gerbers.zip`, `*-BOM.csv`, `*-CPL-mm.csv`, `*-panel.jpg` |
| `design/` | `schematic.html`, `schematic.pdf`, `pcb-routing.en.html`, `pcb-routing.zh.html` |

Tag the commit used for the build as `physiclaw-pcb-vX.Y`. Attach the ZIPs
for the approved boards to the same GitHub release. Pass
`--latest=false` to `gh release create` to keep the current Latest release.

[docs-site](https://github.com/physiclaw/docs-site) uses the highest published
PCB version for both the [English](https://docs.physiclaw.ai/en/hardware/pcb/)
and [Chinese](https://docs.physiclaw.ai/zh/hardware/pcb/) chapters. It links
to the KiCad projects at that tag, serves the HTML pages from `design/` and
packages the four files in `jlc/` as `<board>-JLC.zip`.

### Board photos

In `physiclaw_pcb_gallery.zip`, put each board’s JPGs in a lowercase folder
at the ZIP root, for example `pcw-mc-r5/`. The gallery shows `top.jpg` first,
then `bottom.jpg`, then the remaining photos in alphabetical order.
To update the photos, replace the ZIP on the `physiclaw-pcb-gallery` release.

### Update the docs

Run `make docs-deploy` after publishing boards or photos.
Use `make check-site-assets` to test the deployed site.

## Order at JLCPCB

Upload `PHYSICLAW-<board>-Gerbers.zip` intact on the
[JLCPCB order page](https://cart.jlcpcb.com/quote). For assembly, upload
`PHYSICLAW-<board>-BOM.csv` and `PHYSICLAW-<board>-CPL-mm.csv` from the same
build. Use the full board name, for example `PCW-MC-S3`.

### Fabrication

The Gerbers describe one board. Choose **Panel by JLCPCB**. For a 70 × 70 mm
panel, use 10 mm top and bottom rails. Check `*-panel.jpg` and confirm
clearance for the USB-C and DC jacks before approving cuts or tabs.

| Board settings | Side rails | Separation |
| --- | --- | --- |
| [PCW-MC-01](PCW-MC-01/README.md#order-at-jlcpcb) | None | V-cut |
| [PCW-MC-R5](PCW-MC-R5/README.md#order-at-jlcpcb) | 10 mm each | V-cut |
| [PCW-MC-S3](PCW-MC-S3/README.md#order-at-jlcpcb) | 5 mm each | Confirm with JLCPCB after rail review |

Use the stackup and impedance settings in the board’s ordering instructions.
Specify IPC-4761 Type VII epoxy fill, planarization and copper caps on both
faces for the Ø0.32 mm vias in `sk.gbr`. Local builds include the fill
coordinates and an IPC-D-356 netlist in `output/jlc/fabrication/`.

Select [Confirm Production File](https://jlcpcb.com/help/article/how-to-confirm-the-production-file)
and choose manual confirmation. Before approval, compare the production
Gerbers with the originals. Check the outline, holes and rails, and confirm
the via-fill locations with JLCPCB.

### Assembly

Select **Standard PCBA** with top-side SMT and wave soldering for the seven
through-hole parts. Specify how to solder all four J1 shell tabs. Check stock
by LCSC code and allow for assembly losses.

Enable **Confirm Parts Placement**. Compare the [DFM drawing](https://www.jlc.com/portal/server_guide_53182.html)
with the top silkscreen and routing view. Check component centers, rotation,
pin 1 and polarity. JLCPCB and the parts catalog can use different 0° orientations.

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
