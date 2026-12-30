# PCW-MC-01 v1.0

70 × 50 mm · ESP32-WROOM-32UE-N4 · CP2102N USB bridge

[KiCad project](kicad/PCW-MC-01.kicad_pro) · [Parts catalog](jlc-parts.csv) · [Build](../README.md#shared-build) · [Review files](../README.md#outputs)

## Connections

Connect 12 V to J3 even when flashing over USB. On first power-up, leave
the solenoid (J2) and motors (J4 and J5) disconnected.

| Connector | Function | Wiring and interface |
| --- | --- | --- |
| J1 | USB-C | CP2102N serial bridge |
| J2 | 12 V, 0.8 A solenoid | Screw terminal. Pin 1 is switched +12 V and pin 2 is ground. |
| J3 | 12 V DC, 3 A supply | 5.5 × 2.5 mm center-positive plug |
| J4 | X motor | TMC2209 U9, UART address 0 |
| J5 | Y motor | TMC2209 U10, UART address 1 |

Use a supply with short-circuit protection. The board is designed for
2.5 A continuous input. The MKS kit’s 2 A adapter has a 2.1 mm plug
that does not fit J3.

J4 and J5 use 4-pin JST XH headers with a 2.5 mm pitch. With power off,
check continuity across each motor winding. Pins 1–2 (A1/A2) connect to
one winding and pins 3–4 (B1/B2) to the other.

The four Ø3.2 mm mounting holes accept M3 screws on a 62 × 42 mm pattern.
Use the [PCW-MC board holder](../../hardware/README.md#pcw-mc-board-holder).

## Firmware

[Flash Paw](../../firmware/README.md#flash-a-board) with `--board pcw` to load
[pcw-mc-01.yaml](../../firmware/config/pcw-mc-01.yaml). The MKS-DLC32 profile
uses the driver UART pins (GPIO16 and GPIO17) and Y STEP (GPIO21) for I²S.
Test the [interlock](#motor-drivers-and-interlock) before connecting the
motors or solenoid.

## Order at JLCPCB

Follow the [JLCPCB ordering instructions](../README.md#order-at-jlcpcb)
using the files in `pcb/PCW-MC-01/output/jlc/`.

| BOM lines | Placements | SMT | Through-hole | Filled vias |
| ---: | ---: | ---: | --- | --- |
| 49 | 104 | 97 | 7 (C22, C29, C36 and J2–J5) | 44 (U3 × 12, U9 × 16, U10 × 16) |

| Item | Specification |
| --- | --- |
| Edge rails | 10 mm each at the top and bottom |
| Stackup | 1.6 mm JLC04161H-7628 (Nan Ya NP-155F FR-4), 1 oz outer and 0.5 oz inner copper |
| USB impedance | Request coupons for the L1 pair (90 Ω ±10%) and L4 D− crossover (45 Ω ±10%). |
| Vias and slots | Tent both D− vias near J1 on both faces. Preserve the supplied mask and plated slots. |
| J1 stencil | Use the supplied paste layer for the SMT contacts. Specify top-side stencil openings for all four shell tabs. |

U4 uses a solder mask expansion of 0.02 mm per side. Inspect each pad for
full exposure. Increasing the expansion to the [CP2102N minimum of 0.06 mm](https://www.silabs.com/documents/public/data-sheets/cp2102n-datasheet.pdf#page=40)
would narrow the mask between corner pads from 0.137 to 0.057 mm, below
[JLCPCB’s 0.10 mm minimum](https://jlcpcb.com/capabilities/Capabilities?type=1)
for green mask on 1 oz copper.

## Electrical tests

### Input protection

- Compare J3 inrush I²t with the [Littelfuse 466 rating](https://datasheet.lcsc.com/datasheet/pdf/0bcfbc78ab5946639ddffe2b4625af7e.pdf?productCode=C57525).
  The adapter must limit current or shut down during a fault. Its 3 A
  current limit can keep the 5 A fuse (F1) from blowing.
- Probe V12 at U9 and U10 during hot-plug, simultaneous motor starts,
  rapid deceleration and shutdown. Record peak voltage and D7 clamping.
  Keep the rise and fall rates below [1 V/µs](https://www.analog.com/media/en/technical-documentation/data-sheets/TMC2209_datasheet_rev1.09.pdf#page=11).
- During hot-plug, check that Q5 gate-to-source voltage stays within ±25 V.
  D6’s 12 V rating assumes 5 mA. R30 (100 kΩ) draws far less in steady state.
- Measure ripple current and case temperature at C22, C29 and C36 under
  sustained load. Each 35 V, 220 µF capacitor is rated for 945 mA RMS at
  100 kHz and 105 °C. Apply the [Rubycon ZLH correction factors](https://www.rubycon.co.jp/wp-content/uploads/catalog-aluminum/ZLH.pdf)
  at other frequencies.

### 3.3 V regulator

R2 (22 kΩ) and R1 (4.7 kΩ) set the [TPS54302](https://www.ti.com/lit/ds/symlink/tps54302.pdf)
to 3.386 V nominal. Feedback limits and ±0.1% resistors give 3.295–3.477 V
before drift, trace losses and transients. C2 (220 pF) across R2 sets
the feedforward zero at 32.9 kHz.

- Measure startup overshoot and settling time at U3. Record the minimum `V3V3`
  when both motors start and the solenoid switches. Repeat during Wi-Fi transmission.
- Capture `V3V3` and `ESP_EN` during slow ramps, brief interruptions and
  rapid restarts. Check [ESP32 reset timing](https://docs.espressif.com/projects/esp-hardware-design-guidelines/en/latest/esp32/schematic-checklist.html).
  Both drivers and J2 must stay off through reset and rearming.
- On power loss, monitor TP1 (`V3V3`), TP3 (`ESP_EN`), TP10 (`ACT_OE_N`),
  TP14 (`DRIVERS_DISABLE`) and J2. Both drivers and the solenoid must turn
  off before the logic supply falls below its operating range.
- Check effective capacitance after DC bias and tolerance. TI recommends
  more than 10 µF at the regulator input (C5 at 12 V). Espressif recommends
  10 µF at the ESP32 supply (C8 at 3.3 V).
- At maximum operating temperature, measure L1 peak current at startup and under full load.
  U1’s high-side current limit can reach 6 A. The [FXL0630-6R8-M datasheet](https://datasheet.lcsc.com/datasheet/pdf/cdeaf11c37761d852f97ebb5746bffdf.pdf?productCode=C167221)
  lists 5.2 A for a 30% drop in inductance at 25 °C and 6 A typical saturation current.

### Motor drivers and interlock

Check the motor’s rated phase current. [TMC2209 §20.1](https://www.analog.com/media/en/technical-documentation/data-sheets/TMC2209_datasheet_rev1.09.pdf#page=75)
gives 1.4 A RMS per coil as a design guideline. The 2 A RMS rating applies
only at limited duty.

[MS2 and MS1](https://www.analog.com/media/en/technical-documentation/data-sheets/TMC2209_datasheet_rev1.09.pdf#page=9)
set the UART address and microstep resolution at reset.

| Motor | Driver | MS2 / MS1 | UART address | Microsteps at reset |
| --- | --- | --- | ---: | ---: |
| J4 (X) | U9 | Low / Low | 0 | 8 |
| J5 (Y) | U10 | Low / High | 1 | 32 |

Paw [configures both drivers](../../firmware/esp32/src/tmc2209.rs) over UART1
on GPIO16 (RX) and GPIO17 (TX). The PCW-MC-01 profile sets 16 microsteps
per full step, 0.40 A run current and 0.15 A hold current. Both drivers
use internal references and external 0.100 Ω shunts.

Keep J2, J4 and J5 disconnected during the interlock test. Paw holds
`ACTUATOR_ARM` (GPIO27) low until it verifies both drivers’ pin states,
registers and write counts (`IFCNT`). When it raises `ACTUATOR_ARM`,
`DRV_DISABLE_CMD` (GPIO13) must be high and `SOL_CMD` (GPIO32) low.

| Probe | Expected state during reset and startup |
| --- | --- |
| TP10 · `ACT_OE_N` | Low only when `ESP_EN` and `ACTUATOR_ARM` are both high |
| TP14 · `DRIVERS_DISABLE` | High |
| TP7 · `SOL_ENABLE` | Low |
| J2 | Off |

Send each query over USB at 115200 baud and wait for its reply.

| Query | Expected reply after a cold start |
| --- | --- |
| `$/board` | `$/board=PCW-MC-01 v1.0` |
| `?` | `Idle` with `FS:0,0` |
| `$GD` | `27 GPIO27 O1` |

Disconnect power before wiring the motors and solenoid. Complete the
[hardware checks](../../firmware/esp32/README.md#before-running-hardware)
before moving the gantry. During sustained motion, measure phase current
and the temperature of R32, R33, R37 and R38.

### USB-C

- Inspect U4 for bridges and open joints. Check solder wetting on all four
  J1 shell tabs and verify that the connector is secure.
- With USB alone, measure `V3V3` at TP1. The ESP32 must stay off.
- Test USB enumeration and flashing in both plug orientations. Connect USB
  first, then repeat with 12 V connected first. Cycle 12 V with USB attached
  and repeat the tests.
- With J3 powered, set VBUS to the lowest voltage in the test range.
  Measure U4 pins 5 (VIO) and 8 (VBUS sense). Pin 8 must read at least
  [VIO − 0.6 V](https://www.silabs.com/documents/public/data-sheets/cp2102n-datasheet.pdf#page=13).
- U5 protects D+, D− and VBUS. CC1 and CC2 have only 5.1 kΩ pull-downs.
  Include both in ESD testing and record any reset, USB disconnect or
  unintended actuator operation.

## Editing the board

Follow the [part change procedure](../README.md#changing-parts).
For outline, stackup or thermal via changes, review the [build](../build.py),
[geometry checks](../tools/board_data.py), [tests](../../tests/pcb/test_board.py)
and [order settings](#order-at-jlcpcb).

### Reference numbering

Number each prefix separately from the component side, working down the
board and left to right within each band.

| Band | Functional areas in order |
| --- | --- |
| Top | 3.3 V regulator, reset supervisor, enable pull-up and test points, ESP32, automatic programming, power indicator, USB-C and serial bridge |
| Middle | Solenoid driver, actuator interlock, status indicators, 12 V input and protection |
| Bottom | X driver, shared driver control, Y driver |

In each area, start with the topmost unnumbered component. Include any
component whose center lies within 1 mm below its center. Number that row
from left to right and repeat for the next row. Update tests that use
those references, then rebuild the assembly files and probe map.

## License

© 2026 QiaoQian. [MIT license](../../LICENSE).
See the [library and model sources](kicad/libraries/sources.json) and
[KiCad library license](kicad/libraries/KICAD-LICENSE.md).
