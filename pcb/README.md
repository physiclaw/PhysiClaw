# PhysiClaw motion controller PCB

PCW-MC-01 v1.0 is a 70 × 50 mm, four-layer ESP32 controller for two
stepper motors and a 12 V, 0.8 A solenoid. Factory review and first-article
testing are pending.

- **Power.** Connect a short-circuit-protected 12 V, 3 A supply to J3.
  Use a center-positive plug that fits the 2.5 mm center pin. The design
  target is 2.5 A continuous input current. USB-C provides data only.
- **Firmware.** The [bundled FluidNC configuration](../firmware/config.yaml)
  targets the MKS DLC32 V2.1. Its I²S pin assignments conflict with this
  board’s driver UART and Y step signal. Use a PCW-MC-01 configuration
  and [verify both drivers](#motor-drivers-and-interlock) before enabling motion.

## Build

Run these commands from the repository root with Make and
[uv](https://docs.astral.sh/uv/). Generating board files requires
[KiCad 10](https://www.kicad.org/download/) or later. If the build cannot
find `kicad-cli`, set `KICAD_CLI` to the executable’s full path.

| Command | Result |
| --- | --- |
| `make pcb-check` | Runs the PCB geometry and viewer tests without KiCad. |
| `make pcb-build` | Checks electrical rules, PCB design rules and schematic consistency, then generates order files, review drawings and three 3D views. |
| `make pcb-build ARGS=--no-3d` | Skips 3D rendering and removes previous renders from the output directory. |

For 3D views, install KiCad’s standard 3D model library. The build caches
supplier models and generated details in `pcb/output/models/`. On headless
Linux, run `xvfb-run -a make pcb-build`.

## Review the design

Open `pcb/output/review/schematic.html` and select a reference to locate
the part in `pcb-routing.en.html`. Keep these two files together when
sharing them. Open `pcb-routing.zh.html` for the Simplified Chinese viewer
and links to the Chinese assembly catalog.

In either routing viewer, select a trace or via to highlight its connections.
Select U1 to see its input supply path. To find a component in the bill of
materials (BOM), select its footprint, then choose **Bill of materials** or
**物料清单**.

| File under `pcb/output/review/` | What to check |
| --- | --- |
| `schematic.pdf` | All nine sheets in KiCad’s print layout. |
| `view/` | Copper layers, USB routing, mask, paste, drills, reference designators and test points. |
| `view/3d-assembly.png`, `view/3d-top.png` and `view/3d-underside.png` | Angled, top and bottom views of the assembled board. |
| `assembly/top-assembly.pdf` and `assembly/placement-review.csv` | Positions, polarity and rotation against the assembly preview. |
| `assembly/probe-points.csv` | Test point nets and coordinates in millimeters, with Y increasing downward. |
| `checks/` and `manifest.json` | Rule-check results, part counts and file checksums. |

## Edit the board

Open [PCW-MC-01.kicad_pro](kicad/PCW-MC-01.kicad_pro). The project includes
its [symbols](kicad/libraries/Physiclaw.kicad_sym) and
[footprints](kicad/libraries/Physiclaw.pretty/).

Number each reference prefix separately in the component-side view.
Read functional areas from left to right across each band, then move down.
Within each area, group parts whose centers are within 1 mm of the topmost
remaining center, then number that row from left to right.

- **Top** — 3.3 V regulator, reset supervisor, enable pull-up and test points,
  ESP32, automatic programming, power indicator, USB-C and serial bridge.
- **Middle** — solenoid driver, actuator interlock, status indicators,
  12 V input and protection.
- **Bottom** — X driver, shared driver control, Y driver.

After renumbering, update the reference-based checks and regenerate the
assembly files and probe map together.

1. Edit the schematic. For each new or replacement part, update the value,
   footprint, manufacturer, `MPN`, `LCSC` and datasheet. Check any notes
   that refer to a changed designator.
2. Update [jlc-parts.csv](jlc-parts.csv). Keep one row per fitted LCSC code.
   Match the schematic’s `MPN` and omit the library prefix from the KiCad
   footprint name.
3. Record the catalog footprint ID and orientation pads. In the catalog’s
   0° view, measure the direction from `From pad` to `To pad` counterclockwise
   from +X. Enter 0, 90, 180 or 270 in `Catalog axis CCW deg`.
4. If the placement origins differ, enter the catalog origin relative to the
   unrotated KiCad footprint in `CPL offset X mm` and `CPL offset Y mm`.
   Positive X points right and positive Y points down. For C22, C29 and C36
   (C107639), pin 1 is positive and the catalog origin lies midway between
   the leads, 1.75 mm to the right of pin 1.
5. In the PCB Editor, run **Update PCB from Schematic**, route the board,
   refill copper zones and save. Run `make pcb-check` and `make pcb-build`.

If the outline, stackup or thermal vias change, review the fabrication checks
in [build.py](build.py) and [board_data.py](tools/board_data.py), the
[geometry tests](../tests/pcb/test_board.py) and the order settings below.

## Order at JLCPCB

Use files from the same build in `pcb/output/jlc/`. The Gerbers and
placement file use single-board coordinates.

| File | Purpose |
| --- | --- |
| `PHYSICLAW-JLC-Gerbers.zip` | Bare-board fabrication and drilling. |
| `PHYSICLAW-JLC-BOM.csv` | Part numbers, reference designators and quantities per board. |
| `PHYSICLAW-JLC-CPL-mm.csv` | Top-side placement coordinates and rotations. |
| `PHYSICLAW-JLC-panel.jpg` | Proposed 70 × 70 mm panel for CAM review. |
| `fabrication/PHYSICLAW-JLC-fill-and-cap.csv` | Thermal vias to fill and cap. |
| `fabrication/PHYSICLAW-JLC.d356` | Netlist for bare-board electrical testing. |

### Check stock and placements

Select top-side **Standard PCBA**. Check stock in the ordering region for
the full build quantity, including assembly losses. Compare the placement
preview with the assembly drawing, especially pin 1 and polarity.

For v1.0, expect 49 BOM lines and 104 placements per board. Of these,
97 are surface-mount parts. Request wave soldering for the seven
through-hole parts (C22, C29, C36 and J2–J5).

### Confirm fabrication details with CAM

- **Panel and stackup.** Confirm the proposed panel and specify 1.6 mm FR-4,
  JLC04161H-7628 (Nan Ya NP-155F), with 1 oz outer and 0.5 oz inner copper.
- **USB impedance.** Request coupons for the top-layer differential pair
  (90 Ω ±10%) and the bottom-layer single-ended D− crossover (45 Ω ±10%).
- **Vias and slots.** Specify IPC-4761 Type VII epoxy fill, planarization
  and copper caps on both faces for the 44 thermal vias identified in
  `sk.gbr` and the fill-and-cap CSV. Tent both D− vias near J1 on both
  faces. Preserve the supplied solder mask and plated slots.
- **USB-C stencil.** Use the supplied paste layer for the SMT contacts.
  Ask CAM to add component-side stencil openings for all four shell tabs
  on J1 (C165948). Verify the openings on the production stencil.

## First-article checks

### Input protection

- Capture inrush at J3 and compare its I²t with the
  [Littelfuse 466 series data](https://www.littelfuse.com/assetdocs/littelfuse_fuse_466_datasheet?assetguid=dbe9bcd7-6072-4adf-bf5b-d33e52a6b90f).
  F1 is a 5 A backup fuse. A 3 A current limit can keep F1 from blowing.
  Verify that the adapter itself limits or shuts off fault current.
- Probe V12 at the VS pins of U9 and U10 during hot-plug, simultaneous
  motor starts, rapid deceleration and driver shutdown. Record peak voltage
  and check that the slew rate stays below **1 V/µs** on both edges
  ([TMC2209, §3.1](https://www.analog.com/media/en/technical-documentation/data-sheets/TMC2209_datasheet_rev1.09.pdf#page=11)).
  Check the clamping voltage at D7 during the same events.
- Measure ripple current and case temperature at C22, C29 and C36 under
  sustained load. Each 35 V, 220 µF capacitor is rated for 945 mA RMS at
  100 kHz and 105 °C. Apply the [Rubycon ZLH frequency correction factors](https://www.rubycon.co.jp/wp-content/uploads/catalog-aluminum/ZLH.pdf)
  at other frequencies.

### 3.3 V regulator

- At 12 V input, the [TPS54302](https://www.ti.com/lit/ds/symlink/tps54302.pdf)
  sets a nominal output of `0.596 V × (1 + R2/R1) ≈ 3.347 V`
  (R2 = 18 kΩ, R1 = 3.9 kΩ). Measure startup overshoot and settling time.
  Check the rail at U3 during motor starts, solenoid switching and radio bursts.
- Check C5 at 12 V bias against TI’s recommendation of more than 10 µF
  of input decoupling. Check C8 at 3.3 V bias. Record effective capacitance
  at each operating voltage.
- Measure L1 peak current at startup and full load. Check for saturation
  at the highest operating temperature. U1’s high-side current limit can
  reach 6 A. The [FXL0630-6R8-M datasheet](https://datasheet.lcsc.com/datasheet/pdf/cdeaf11c37761d852f97ebb5746bffdf.pdf?productCode=C167221)
  lists 5.2 A for a 30% drop in inductance at 25 °C. The 6 A saturation
  current is a typical value.

### Motor drivers and interlock

The address pins also select the initial microstep resolution. With the
[TMC2209 pin defaults](https://www.analog.com/media/en/technical-documentation/data-sheets/TMC2209_datasheet_rev1.09.pdf#page=9),
32 STEP pulses command four full steps on U9 and one on U10.

| Axis | Driver | UART address | MS2 / MS1 | Microsteps per full step |
| --- | --- | ---: | --- | ---: |
| X | U9 | 0 | Low / Low | 8 |
| Y | U10 | 1 | Low / High | 32 |

1. Hold `ACTUATOR_ARM` (GPIO27) low. Set `DRV_DISABLE_CMD` (GPIO13) high
   and `SOL_CMD` (GPIO32) low. Verify that `DRIVERS_DISABLE` is high and
   J2 is off during reset and startup.
2. Use GPIO16 (RX) and GPIO17 (TX) to configure both drivers over UART.
   Set `mstep_reg_select = 1`, program the same `MRES` on both axes and
   set run and hold currents for the fitted motors and 0.100 Ω shunts.
3. Read back `GCONF` and `CHOPCONF` at each address. Compare `IFCNT`
   before and after configuration with the number of writes sent to each driver. Keep ARM low if either driver fails
   verification.
4. Raise ARM with both commands still inactive. Verify that the outputs
   stay off until commanded. Under sustained motion, measure phase current
   and the temperature of R32, R33, R37 and R38.

### USB-C

Inspect solder wetting on all four J1 shell tabs and check retention.
With 12 V connected at J3, verify USB enumeration and ESP32 programming
in both plug orientations.

## Build tools

| Task | Source |
| --- | --- |
| Run KiCad and read board geometry | [kicad_cli.py](tools/kicad_cli.py), [kicad_board.py](tools/kicad_board.py) |
| Generate assembly files and check drills and stencil apertures | [board_data.py](tools/board_data.py) |
| Draw the panel and inspection views | [inspection_views.py](tools/inspection_views.py) |
| Add detail to 3D models | [model_details.py](tools/model_details.py) |
| Group traces and place labels | [board_routes.py](tools/board_routes.py), [routing_labels.py](tools/routing_labels.py) |
| Generate the viewers and translate the parts list | [board_explorer.py](tools/board_explorer.py), [routing_zh.py](tools/routing_zh.py) |
| Style the pages and handle selections | [Viewer template, styles and JavaScript](tools/explorer/) |

## License

Board design and build tools © 2026 QiaoQian. [MIT license](../LICENSE).
See the [library and model sources](kicad/libraries/sources.json) and
[KiCad library license](kicad/libraries/KICAD-LICENSE.md).
