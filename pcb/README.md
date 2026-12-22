# PCW-MC-01 v1.0 motion controller

PhysiClaw’s motion controller uses an ESP32, two TMC2209 stepper drivers
and a separate output for a 12 V, 0.8 A solenoid. The four-layer board
measures 70 × 50 mm.

**Factory review and first-article approval are pending.**

## Connections and firmware

| Connector | Connection |
| --- | --- |
| J1 | USB-C serial connection. The board requires power at J3. |
| J2 | Solenoid. Pin 1 is switched +12 V and pin 2 is ground. |
| J3 | 12 V, 3 A supply with short-circuit protection and a center-positive plug for a 2.5 mm pin. |
| J4 (X), J5 (Y) | Stepper motors. See [motor wiring and interlock checks](#motor-drivers-and-interlock). |

The board targets 2.5 A continuous input current. The MKS kit’s 2 A adapter
has a 2.1 mm plug that does not fit J3.

[Flash Paw](../firmware/README.md#flash-a-board) with `--board pcw` to select
[pcw-mc-01.yaml](../firmware/config/pcw-mc-01.yaml). The MKS-DLC32 profile
would drive I²S signals on the driver UART pins (GPIO16 and GPIO17) and
the Y STEP pin (GPIO21).

## Build

Run from the repository root with Make and [uv](https://docs.astral.sh/uv/).

| Command | Result |
| --- | --- |
| `make pcb-check` | Runs the [Python tests for the PCB](../tests/pcb/) without KiCad. |
| `make test-ui` | Tests the schematic viewer and other web interfaces. Requires Node.js 22 or later. |
| `make pcb-build` | Runs ERC and DRC, checks the PCB against the schematic, then generates order files, drawings and 3D views. |
| `make pcb-build ARGS=--no-3d` | Skips 3D rendering and removes previous renders. |

`make pcb-build` requires [KiCad 10 or later](https://www.kicad.org/download/).
If the build cannot find `kicad-cli`, set `KICAD_CLI` to its full path.
Each successful build replaces the contents of `pcb/output/jlc/` and
`pcb/output/review/` and leaves inventory reports unchanged.

For 3D views, install KiCad’s standard 3D model library. The build downloads
missing [project models](kicad/libraries/sources.json), verifies their
checksums and caches them in `pcb/output/models/`. On headless Linux, use
`xvfb-run -a make pcb-build`.

## Review the design

Open `pcb/output/review/schematic.html` and click a component reference to
locate it in `pcb-routing.en.html`. For Simplified Chinese, open
`pcb-routing.zh.html`. In either routing viewer, select U1 to trace the
regulator’s input supply. Keep the three HTML files together so the links work.

| File under `pcb/output/review/` | Contents |
| --- | --- |
| `schematic.pdf` | All nine sheets in KiCad’s print layout. |
| `view/` | Copper layers, USB routing, mask, paste, drills, reference designators and test points. |
| `view/3d-assembly.png`, `view/3d-top.png` and `view/3d-underside.png` | Angled, top and bottom views of the assembled board. |
| `assembly/assembly.csv` and `assembly/purchase.csv` | Parts by reference and quantities by part number. |
| `assembly/top-assembly.pdf` and `assembly/placement-review.csv` | Assembly drawing and placement coordinates for comparison with the JLCPCB preview. |
| `assembly/tht-bom.csv` | Through-hole parts. |
| `assembly/probe-points.csv` | Test point nets and coordinates in millimeters, with Y increasing downward. |
| `checks/` and `manifest.json` | Rule-check results, part counts and file checksums. |

## Edit the board

Open [PCW-MC-01.kicad_pro](kicad/PCW-MC-01.kicad_pro). The project includes
its [symbols](kicad/libraries/Physiclaw.kicad_sym) and
[footprints](kicad/libraries/Physiclaw.pretty/).

### Reference numbering

View the board from the component side. Number each prefix separately.
Work across each band from left to right, starting at the top.

| Band | Functional areas in order |
| --- | --- |
| Top | 3.3 V regulator, reset supervisor, enable pull-up and test points, ESP32, automatic programming, power indicator, USB-C and serial bridge |
| Middle | Solenoid driver, actuator interlock, status indicators, 12 V input and protection |
| Bottom | X driver, shared driver control, Y driver |

Within each area, start a row at the topmost unnumbered center. Include
centers up to 1 mm below it, number the row from left to right, then repeat.
After renumbering, update the reference-based tests and regenerate the
assembly files and probe map together.

### Part changes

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

Select top-side **Standard PCBA**. For v1.0, expect 49 BOM lines and 104
placements per board. Of these, 97 are surface-mount parts. Request wave
soldering for the seven through-hole parts (C22, C29, C36 and J2–J5).

Check regional stock for the full order, including assembly losses. Compare
the placement preview with `pcb/output/review/assembly/top-assembly.pdf`.
Check position, rotation, pin 1 and polarity.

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
- **U4 solder mask.** Confirm that 0.02 mm expansion per side keeps the
  lands clear of mask. The [CP2102N minimum of 0.06 mm](https://www.silabs.com/documents/public/data-sheets/cp2102n-datasheet.pdf#page=40)
  would narrow the corner bridges from 0.137 to 0.057 mm, below
  [JLCPCB’s 0.10 mm minimum](https://jlcpcb.com/capabilities/Capabilities?type=1)
  for green mask on 1 oz copper.

## First-article checks

### Input protection

- Measure inrush current at J3 and compare its I²t with the
  [Littelfuse 466 series data](https://datasheet.lcsc.com/datasheet/pdf/0bcfbc78ab5946639ddffe2b4625af7e.pdf?productCode=C57525).
  F1 is a 5 A backup fuse. It may stay intact if the adapter limits current
  to 3 A. Verify that the adapter limits current or shuts down during a fault.
- Probe V12 at the VS pins of U9 and U10 during hot-plug, simultaneous
  motor starts, rapid deceleration and driver shutdown. Record peak voltage
  and check that the slew rate stays below **1 V/µs** on both edges
  ([TMC2209, §3.1](https://www.analog.com/media/en/technical-documentation/data-sheets/TMC2209_datasheet_rev1.09.pdf#page=11)).
  Check the clamping voltage at D7 during the same events.
- Check that Q5’s gate-to-source voltage stays within ±25 V during hot-plug.
  D6’s 12 V rating assumes 5 mA. R30 (100 kΩ) draws far less in steady state.
- Measure ripple current and case temperature at C22, C29 and C36 under
  sustained load. Each 35 V, 220 µF capacitor is rated for 945 mA RMS at
  100 kHz and 105 °C. Apply the [Rubycon ZLH frequency correction factors](https://www.rubycon.co.jp/wp-content/uploads/catalog-aluminum/ZLH.pdf)
  at other frequencies.

### 3.3 V regulator

R2 (22 kΩ) and R1 (4.7 kΩ) set the [TPS54302](https://www.ti.com/lit/ds/symlink/tps54302.pdf)
to 3.386 V nominal. Feedback limits and ±0.1% resistors give 3.295–3.477 V
before drift, trace losses and transients. C2 (220 pF) across R2 sets
the feedforward zero at 32.9 kHz.

- At U3, measure startup overshoot and settling time. Record the minimum
  `V3V3` when both motors start while the solenoid switches. Repeat with
  test firmware that transmits over Wi-Fi during the same sequence.
- Capture `V3V3` and `ESP_EN` together during slow power ramps, brief
  interruptions and rapid restarts. Check [ESP32 reset timing](https://docs.espressif.com/projects/esp-hardware-design-guidelines/en/latest/esp32/schematic-checklist.html).
  Both drivers and J2 must stay off through reset and rearming.
- On power loss, monitor `V3V3` (TP1), `ESP_EN` (TP3), `ACT_OE_N` (TP10),
  `DRIVERS_DISABLE` (TP14) and J2. Both drivers and the solenoid must turn
  off before the logic supply falls below its operating range.
- Account for DC bias and tolerance when checking effective capacitance.
  TI recommends more than 10 µF at the regulator input (C5 at 12 V).
  Espressif recommends 10 µF at the ESP32 supply (C8 at 3.3 V).
- Measure L1 peak current at startup and full load. Check for saturation
  at the highest operating temperature. U1’s high-side current limit can
  reach 6 A. The [FXL0630-6R8-M datasheet](https://datasheet.lcsc.com/datasheet/pdf/cdeaf11c37761d852f97ebb5746bffdf.pdf?productCode=C167221)
  lists 5.2 A for a 30% drop in inductance at 25 °C. The 6 A saturation
  current is a typical value.

### Motor drivers and interlock

J4 (X) and J5 (Y) use 2.50 mm JST XH headers. With power disconnected,
check continuity through the motor cable. Pins 1–2 must connect to one
winding and pins 3–4 to the other. Verify the motor’s rated phase current.
[TMC2209 §20.1](https://www.analog.com/media/en/technical-documentation/data-sheets/TMC2209_datasheet_rev1.09.pdf#page=75)
gives 1.4 A RMS per coil as a design guideline. The 2 A RMS rating applies
only at limited duty. Verify temperatures under the intended load.

The [MS2 and MS1 pins](https://www.analog.com/media/en/technical-documentation/data-sheets/TMC2209_datasheet_rev1.09.pdf#page=9)
set each driver’s UART address and initial microstep resolution.

| Motor | Driver | MS2 / MS1 | UART address | Microsteps per full step at reset |
| --- | --- | --- | ---: | ---: |
| J4 (X) | U9 | Low / Low | 0 | 8 |
| J5 (Y) | U10 | Low / High | 1 | 32 |

Paw [configures both drivers](../firmware/esp32/src/tmc2209.rs) over UART1
on GPIO16 (RX) and GPIO17 (TX). The PCW profile specifies 16 microsteps
per full step, 0.40 A run current and 0.15 A hold current for both motors.
The drivers use their internal references and external 0.100 Ω shunts.

Paw keeps `ACTUATOR_ARM` (GPIO27) low until it verifies each driver’s pin
states, configuration registers and write count (`IFCNT`). When Paw raises
ARM, `DRV_DISABLE_CMD` (GPIO13) must be high and `SOL_CMD` (GPIO32) low.

**Check the interlock with the motors and solenoid disconnected.**

During a cold start, probe `ACT_OE_N` (TP10). It should go low only when
both `ESP_EN` and `ACTUATOR_ARM` are high. Throughout reset and startup,
`DRIVERS_DISABLE` (TP14) must stay high, `SOL_ENABLE` (TP7) must stay low
and J2 must remain off.

Send each query over USB at 115200 baud and wait for its reply.

| Query | Expected reply after a cold start |
| --- | --- |
| `$/board` | `$/board=PCW-MC-01 v1.0` |
| `?` | `Idle` with `FS:0,0` |
| `$GD` | `27 GPIO27 O1` |

Disconnect power before wiring the motors and solenoid. Complete the
[hardware checks](../firmware/esp32/README.md#before-running-hardware)
before moving the gantry. During sustained motion, measure phase current
and the temperature of R32, R33, R37 and R38.

### USB-C

- Inspect U4 for solder bridges and open joints. Check solder wetting on
  all four J1 shell tabs and verify that the connector is secure.
- With USB alone, measure `V3V3` at TP1. The ESP32 must stay off.
- For each plug orientation, connect USB before and after applying 12 V.
  Verify enumeration and ESP32 programming in each case, then repeat
  after cycling 12 V with USB attached.
- At the lowest VBUS in the test range, power the board through J3 and
  measure U4 pins 5 (VIO) and 8 (VBUS sense). Pin 8 must read at least
  [VIO − 0.6 V](https://www.silabs.com/documents/public/data-sheets/cp2102n-datasheet.pdf#page=13).
- U5 protects D+, D− and VBUS. CC1 and CC2 have only 5.1 kΩ pull-downs.
  Include both CC pins in ESD testing and record any reset, USB disconnect
  or unintended actuator operation.

## Build tools

| Task | Source |
| --- | --- |
| Build and verify the manufacturing files | [build.py](build.py) |
| Run KiCad and read board geometry | [kicad_cli.py](tools/kicad_cli.py), [kicad_board.py](tools/kicad_board.py) |
| Generate assembly files and check drills and stencil apertures | [board_data.py](tools/board_data.py) |
| Draw the panel and inspection views | [inspection_views.py](tools/inspection_views.py) |
| Add detail to 3D models | [model_details.py](tools/model_details.py) |
| Group traces, show signal direction and place labels | [board_routes.py](tools/board_routes.py), [route_flow.py](tools/route_flow.py), [routing_labels.py](tools/routing_labels.py) |
| Generate the viewers and translate the parts list | [board_explorer.py](tools/board_explorer.py), [routing_zh.py](tools/routing_zh.py) |
| Style the pages and handle selections | [Viewer template, styles and JavaScript](tools/explorer/) |

## License

Board design and build tools © 2026 QiaoQian. [MIT license](../LICENSE).
See the [library and model sources](kicad/libraries/sources.json) and
[KiCad library license](kicad/libraries/KICAD-LICENSE.md).
