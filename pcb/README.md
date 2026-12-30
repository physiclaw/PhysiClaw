# PhysiClaw motion controllers

Each four-layer board has two TMC2209 stepper motor drivers and one 12 V
solenoid output. The boards have separate KiCad projects, libraries and parts catalogs.

| Board | Size | Controller | USB | Firmware |
| --- | --- | --- | --- | --- |
| [PCW-MC-01](PCW-MC-01/README.md) | 70 × 50 mm | ESP32-WROOM-32UE-N4 | CP2102N | [Paw](../firmware/README.md#flash-a-board) with `--board pcw` |
| [PCW-MC-R5](PCW-MC-R5/README.md) | 50 × 50 mm | ESP32-C3FH4X | Native Serial/JTAG | [ESP32-C3 firmware requirements](PCW-MC-R5/README.md#firmware) |

## Shared build

Install Make, [uv](https://docs.astral.sh/uv/) and [KiCad 10 or later](https://www.kicad.org/download/)
with the standard 3D models. Run these commands from the repository root.

| Command | Result |
| --- | --- |
| `make pcb-build` | Check and export both boards with 3D views |
| `make pcb-build ARGS="--board PCW-MC-01"` | Build PCW-MC-01 only |
| `make pcb-build ARGS="--board PCW-MC-R5"` | Build PCW-MC-R5 only |
| `make pcb-build ARGS=--no-3d` | Build both boards without 3D views and remove old renders |
| `make pcb-build ARGS=--check` | Run ERC, DRC and schematic parity checks without replacing outputs |
| `make pcb-check` | Run the [design tests](../tests/pcb/) without KiCad |
| `make pcb-bundle` | Verify and package both existing builds in `release-bundle/pcb/` |

Set `KICAD_CLI` to the executable path if [build.py](build.py) cannot find
`kicad-cli`. On headless Linux, use `xvfb-run -a make pcb-build`.

## Outputs

Under `pcb/<board>/output/`, use `jlc/` for [JLCPCB orders](#order-at-jlcpcb)
and `review/` for design files and reports.

| Path under `review/` | Contents |
| --- | --- |
| `schematic.html` | Select a reference to locate the part on the PCB |
| `schematic.pdf` | All nine schematic sheets |
| `pcb-routing.en.html`, `pcb-routing.zh.html` | Interactive routing and parts list |
| `view/` | Layer plots, routing, component and probe maps, drills, mask, paste and 3D views |
| `assembly/` | Assembly drawing, parts lists, placement review and probe coordinates |
| `checks/` | KiCad ERC and DRC reports |
| `manifest.json` | Board, revision, KiCad version, part counts and checksums |

Keep both routing pages beside `schematic.html` so the links between them work.

## Manufacturing tests

After building both boards, run `make pcb-check EXPECTED_KICAD=10.0.8`.
Use the KiCad version printed by the build in place of `10.0.8`.
The [tests](../tests/pcb/test_orders.py) run in [CI](../.github/workflows/pcb.yml)
and check filenames, checksums, placement, copper connectivity and ground
returns. They also estimate DC voltage drops.

## PCB releases

After the tests pass, run `make pcb-bundle`. It compares both boards’ sources
and outputs with their build manifests before writing one ZIP per board to
`release-bundle/pcb/`.

| Folder | Files |
| --- | --- |
| `jlc/` | `*-Gerbers.zip`, `*-BOM.csv`, `*-CPL-mm.csv`, `*-panel.jpg` |
| `design/` | `schematic.html`, `schematic.pdf`, `pcb-routing.en.html`, `pcb-routing.zh.html` |

Tag the commit used for the build as `physiclaw-pcb-vX.Y`. Attach
`PCW-MC-01.zip` and `PCW-MC-R5.zip` to the same GitHub release. Pass
`--latest=false` to `gh release create` to keep the current Latest release.

[docs-site](https://github.com/physiclaw/docs-site) uses the highest published
PCB version for both the [English](https://docs.physiclaw.ai/en/hardware/pcb/)
and [Chinese](https://docs.physiclaw.ai/zh/hardware/pcb/) chapters. It links
to the KiCad projects at that tag, serves the HTML pages from `design/` and
packages the four files in `jlc/` as `<board>-JLC.zip`.

### Board photos

In `physiclaw_pcb_gallery.zip`, place each board’s JPGs directly in
`pcw-mc-01/` or `pcw-mc-r5/` at the ZIP root. Each gallery shows `top.jpg`
first, then `bottom.jpg`, then the remaining photos in alphabetical order.
To update the photos, replace the ZIP on the `physiclaw-pcb-gallery` release.

### Update the docs

Run `make docs-deploy` after publishing boards or photos.
Use `make check-site-assets` to test the deployed site.

## Order at JLCPCB

Use the three files for your board from the same build. Upload the Gerber
ZIP intact on the [JLCPCB order page](https://cart.jlcpcb.com/quote).

| Upload | PCW-MC-01 | PCW-MC-R5 |
| --- | --- | --- |
| Gerbers and drills | `PHYSICLAW-PCW-MC-01-Gerbers.zip` | `PHYSICLAW-PCW-MC-R5-Gerbers.zip` |
| Bill of materials | `PHYSICLAW-PCW-MC-01-BOM.csv` | `PHYSICLAW-PCW-MC-R5-BOM.csv` |
| Placement (mm, degrees) | `PHYSICLAW-PCW-MC-01-CPL-mm.csv` | `PHYSICLAW-PCW-MC-R5-CPL-mm.csv` |

### Fabrication

The Gerbers describe one board. Choose **Panel by JLCPCB** with V-cut scoring.
Add 10 mm rails at the top and bottom for PCW-MC-01 or on all four sides for
PCW-MC-R5. Both panels measure 70 × 70 mm, as shown in `*-panel.jpg`.

Use the stackup and impedance settings for [PCW-MC-01](PCW-MC-01/README.md#order-at-jlcpcb)
or [PCW-MC-R5](PCW-MC-R5/README.md#order-at-jlcpcb). Specify IPC-4761 Type VII
epoxy fill, planarization and copper caps on both faces for the Ø0.32 mm
vias in `sk.gbr`. Local builds also include via-fill coordinates and an
IPC-D-356 netlist in `output/jlc/fabrication/`.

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
