# PCW-MC-C3 v1.0

50 × 50 mm PCB · ESP32-C3-MINI-1-N4 · 4 MB flash · USB Serial/JTAG

[KiCad project](kicad/PCW-MC-C3.kicad_pro) · [Parts catalog](jlc-parts.csv) · [GPIO assignments](#gpio-assignments) · [Test points](#test-points) · [Order at JLCPCB](#order-at-jlcpcb)

PCW-MC-C3 drives two stepper motors and a 12 V solenoid. It shares the
[PCW-MC-R5](../PCW-MC-R5/README.md) connector layout. The antenna extends
**5.4 mm past the top edge**.

**Prototype.** [Paw](../../firmware/README.md) requires an ESP32-C3 port.
Factory review and [first-board tests](#first-board-tests) are pending.

## Connections

**Connect 12 V at J3 even when programming over USB.** Disconnect power
before changing load wiring. Leave J2, J4 and J5 unplugged for first
power-up and recovery.

| Connector | Location on component side | Wiring |
| --- | --- | --- |
| J1 | Right, above J3 | USB-C data and VBUS detection only. |
| J2 | Left | 12 V solenoid, 0.8 A target. Pin 1 is switched positive and pin 2 is GND. Use 22 AWG leads. |
| J3 | Right, below J1 | Regulated 12 V, 3 A supply with short-circuit protection. Use a 5.5 × 2.5 mm center-positive plug. |
| J4 | Bottom left | X motor, TMC2209 U8 at UART address 0. |
| J5 | Bottom right | Y motor, TMC2209 U9 at UART address 1. |

J4 and J5 are vertical 2.5 mm pitch JST XH headers. Use the underside
labels to match one winding to pins 1–2 (A1/A2) and the other to pins
3–4 (B1/B2). Check each winding for continuity before connecting it.

Limit total continuous input to **2.5 A** pending thermal tests. J2 has
no separate current limit. A current-limited supply can sustain a short
without opening the 5 A backup fuse F1.

### Mechanical fit

- The four Ø3.2 mm holes match the [R5 mounting pattern](../../hardware/README.md#pcw-mc-board-holder)
  on 42.5 mm centers in both directions. Use M3 screws and supports up to Ø7 mm.
- Allow 14 mm above the PCB and 4 mm below for an initial fit check.
  Leave extra room for the vertical plugs, wire bends and access to SW1.
  J1 and J3 are 21.8 mm apart center to center. Check both plugs together.
- Reserve 15 mm around the projecting antenna for the enclosure trial.
  Keep metal and wiring clear and verify installed range before using the radio.
  See [Espressif’s antenna placement guidance](https://docs.espressif.com/projects/esp-hardware-design-guidelines/en/latest/esp32c3/pcb-layout-design.html).

## Firmware

The `--board pcw` profile is for PCW-MC-01. It uses GPIO1 and GPIO3 for
the host UART. On PCW-MC-C3 those pins control X direction and the solenoid.
Target ESP32-C3 with 4 MB quad flash and no PSRAM. Update the
[host identity and arming checks](../../src/physiclaw/core/hardware/grbl.py)
when adding the C3 profile.

Use [USB Serial/JTAG](https://docs.espressif.com/projects/esp-idf/en/stable/esp32c3/api-guides/usb-serial-jtag-console.html)
for commands. Keep logs off the command stream. Leave the external 32 kHz
oscillator and pad JTAG disabled because GPIO0–1 and GPIO4–7 are in use.

**Do not program eFuses from the onboard regulator.** Its nominal 3.386 V
exceeds the [3.3 V limit for eFuse writes](https://documentation.espressif.com/esp32-c3_datasheet_en.pdf#page=55).

### GPIO assignments

ARM, X DIR, X STEP, Y STEP and TMC TX differ from the [R5 pin map](../PCW-MC-R5/README.md#gpio-assignments).
All 15 GPIOs use V3V3. GPIO0–5 use the RTC domain and the rest use the CPU domain.

Pad numbers follow the [module datasheet](https://documentation.espressif.com/esp32-c3-mini-1_datasheet_en.pdf#page=11).
The [reset states](https://documentation.espressif.com/esp32-c3_datasheet_en.pdf#page=16)
precede ROM activity. Z means no drive or pull specified, IN means input
and PU means a weak internal pull-up. External pulls are 10 kΩ to V3V3
(up) or GND (down) unless specified.

| GPIO | U3 pad | Net | Reset → after reset | Board connection and firmware |
| --- | --- | --- | --- | --- |
| 0 | 12 | ACTUATOR_ARM | Z → Z | R25 down. Output low until both drivers pass configuration checks. |
| 1 | 13 | X_DIR | Z → Z | U8 pulls down internally. Set direction before stepping. |
| 2 | 5 | DRV_DISABLE_CMD | IN → IN | R28 up. Keep high at boot. Drive high to disable both motors. |
| 3 | 6 | SOL_CMD | IN → IN | R27 down. Active-high PWM output, initially low. |
| 4 | 18 | TMC_TX | Z → IN | UART1 TX through R5 (1 kΩ) to the bus. Idle high. |
| 5 | 19 | Y_DIR | Z → IN | U9 pulls down internally. Set direction before stepping. |
| 6 | 20 | TMC_BUS | Z → IN + PU | UART1 RX. The pull depends on `DIS_PAD_JTAG`. Disable it after setup. |
| 7 | 21 | Y_STEP | Z → IN | R34 down. RMT output, idle low. |
| 8 | 22 | STATUS_ALARM_N | IN → IN | R19 up. Keep high at boot. Drive low to light D4 through R20 (2.2 kΩ). |
| 9 | 23 | BOOT_N | IN + PU → IN + PU | R6 up. Leave as input for recovery. |
| 10 | 16 | X_STEP | Z → IN | R31 down. RMT output, idle low. |
| 18 | 26 | USB_DM | USB → USB | Bidirectional D− through R12 (22 Ω). |
| 19 | 27 | USB_DP | USB → D+ pull-up | Bidirectional D+ through R11 (22 Ω). USB controls the pull-up. |
| 20 | 30 | STATUS_IDLE_N | Z → IN + PU | R15 up. Release UART0 RX. Drive low to light D1 through R16 (2.2 kΩ). |
| 21 | 31 | USB_PRESENT_N | Z → UART0 TX + PU | ROM logs can drive this pin. Release TX and select input without pulls. Low indicates VBUS. |

U3 pad 3 is V3V3 and pad 8 is EN. Pads 1, 2, 11, 14 and 36–53 are
grounded. Pads 4, 7, 9, 10, 15, 17, 24, 25, 28, 29 and 32–35 are open.
At power-up, GPIO6, 7, 10 and 20 can pulse low for about 5 ns and GPIO18
can pulse high for about 50 µs.

### Startup sequence

1. For normal boot, keep GPIO2, GPIO8 and GPIO9 high for at least 3 ms
   after EN rises. Before enabling outputs, set `ACTUATOR_ARM`, both STEP
   lines and `SOL_CMD` low. Set `DRV_DISABLE_CMD` high.
2. Use UART1 at 115200 baud without flow control. Discard the transmit
   echo. Set `SENDDELAY` to at least 2 on **both** drivers before reading
   either one. Follow the [TMC2209 register definitions](https://www.analog.com/media/en/technical-documentation/data-sheets/TMC2209_datasheet_rev1.09.pdf#page=22).
3. In `GCONF`, clear `I_scale_analog` and `internal_Rsense` for the internal
   reference and external 0.100 Ω shunts. VREF is open. Set `pdn_disable`
   and `mstep_reg_select` so the MS1 address strap does not determine the
   microstep resolution. Program current and microsteps for each axis.
   Verify the settings and `IFCNT`.
4. Raise `ACTUATOR_ARM` with both motors disabled and PWM off. Enable each
   load only on a valid command. Use separate RMT channels with 1 µs DIR
   setup and 4 µs STEP high time. Check [RMT-897](https://docs.espressif.com/projects/esp-chip-errata/en/latest/esp32c3/03-errata-description/shared/rmt-false-memory-empty-or-full-status.html)
   if the RMT and APB clocks are asynchronous.

On a fault, lower `ACTUATOR_ARM`, drive `DRV_DISABLE_CMD` high and stop PWM.
Repeat setup after either driver resets. A CPU stall or lost host connection
can leave the outputs armed. There is no independent watchdog on the
interlock. Provide a separate power disconnect for hazardous motion.

## Test points

All eight Ø1 mm pads are on top. With the antenna at the top edge, read
the first two pairs from top to bottom and the last two from left to right.

| Location | Pads | Legends | Measurement |
| --- | --- | --- | --- |
| Beside C5 | TP1, TP2 | 3V3, GND | Regulator output and local ground |
| Below U3, beside R6 | TP3, TP4 | GND, BOOT | Ground and GPIO9 for recovery |
| Below U6 and U7 | TP5, TP6 | GND, TMC | Ground and shared UART bus |
| Above the motor headers | TP7, TP8 | ENN, 12V | Common driver disable and protected 12 V supply |

TP7 is where U7 pin 4 branches to both drivers. High disables both axes.
To check EN, probe SW1 pin 1 against C7 pin 2 (GND). For a fixture, use
`output/review/assembly/probe-points.csv` and allow for the 2 mm minimum pitch.

### Manual USB recovery

1. Disconnect J1–J5. Connect **TP4 (BOOT)** to **TP3 (GND)** through
   1 kΩ. Do not bridge R6. Its other end connects to V3V3.
2. Apply 12 V at J3 and connect USB at J1. Press and release SW1. R28 and
   R19 hold GPIO2 and GPIO8 high. Keep GPIO9 low for at least 3 ms after EN rises.
3. Once USB enumerates, release the probe and flash a C3 image. If the
   resistor is soldered, disconnect both supplies before removing it.
   Reset with TP4 free for normal boot.

## Order at JLCPCB

From the repository root, run `make pcb-build ARGS="--board PCW-MC-C3"`.
Follow the [order procedure](../README.md#order-at-jlcpcb) using the files
in `pcb/PCW-MC-C3/output/jlc/`. Upload `*-Gerbers.zip` for fabrication,
`*-BOM.csv` and `*-CPL-mm.csv` for assembly. Send `*-panel.jpg` to CAM.

| Item | Specify or verify |
| --- | --- |
| Stackup | Four layers, JLC04161H-7628, 1.6 mm, 1 oz outer and 0.5 oz inner copper, ENIG, green mask, white silkscreen. |
| USB | 90 Ω differential ±10%. L1 traces are 0.28 mm wide with a 0.22 mm gap over L2. Request a TDR coupon. |
| Via treatment | Fill and cap only the 44 Ø0.32 mm holes in `sk.gbr` to IPC-4761 Type VII, 12 under U3 and 16 under each driver. Tent the other 163 vias on both sides. |
| Assembly | Standard PCBA, 44 BOM lines and 95 top-side placements. Use 0.10 mm foil with 343 distinct paste apertures for 88 SMT parts. |
| Soldering | Wave solder C17, C24, C31 and J2–J5. Solder all four J1 shell tabs separately. |

### Panel drawing

The Gerbers contain one 50 × 50 mm board. Ask CAM to confirm the proposed
**70 × 75 mm panel** with a 15 mm top rail and 10 mm on the other sides.
Use routed tabs only. Mill these windows in the rails **before SMT**.
Dimensions include the milling channel. Measure from the finished board’s
upper left corner, X right and **Y down**.

| Part | Rail | Window width × height | Center along edge |
| --- | --- | --- | --- |
| U3 antenna | Top | 19 × 7.5 mm | X = 26 mm |
| J1 USB-C | Right | 3 × 14 mm | Y = 13 mm |
| J3 DC jack | Right | 3 × 15 mm | Y = 34.8 mm |

Check the tab positions against all five connectors. Confirm the 0.30 mm
clearance from the U3 ground lands to the finished edge.

### Placement preview

Use the single-board Gerber and CPL coordinates in mm, X right and **Y up**.
Check these two parts before accepting any factory adjustment.

| Part | CPL center (X, Y) | Top rotation | Alignment |
| --- | --- | --- | --- |
| U3 · [C2838502](https://jlcpcb.com/partdetail/ESP32-C3-MINI-1-N4/C2838502) | (126.000, −55.600) | 0° | Antenna at the top. Pin 1 at (120.100, −51.600) and pin 11 at (120.100, −59.600). |
| J1 · [C165948](https://jlcpcb.com/partdetail/C165948) | (146.810, −63.000) | 90° | Opening to the right. Align all 12 contact lands, two locating holes and four shell slots. |

**U3’s placement center** is the center of the [pad array](https://documentation.espressif.com/esp32-c3-mini-1_datasheet_en.pdf#page=38),
2.70 mm below the center of the full module including the antenna.
The clipped ground land is at the upper left of the nine ground openings.
Request MSL 3 handling and X-ray inspection.

[Espressif](https://documentation.espressif.com/esp32-c3-mini-1_datasheet_en.pdf#page=3)
lists the N4 as **not recommended for new designs (NRND)** with chip
revision v0.4. Confirm stock, module marking and silicon revision for the
lot. Review any substitute against the footprint and firmware before approval.

J1’s locating holes share X = 144.210 at Y = −60.110 and −65.890. The
slots form two pairs at X = 143.710 and 147.890, each at Y = −58.675
and −67.325. Check D1–D7 and electrolytic polarity, J3 center contact,
J4/J5 latch direction and pin 1 on U8 and U9.

## First-board tests

Start at 20–30 °C ambient with the radio off. The board has no qualified
temperature range or continuous motor current rating yet.

1. **Power.** Inspect solder joints and X-rays. Check each rail for shorts
   with power off. Leave loads disconnected and use a current-limited supply.
   Record inrush, V12, V3V3 and EN during startup and rapid power loss.
   Verify 3.0–3.6 V at U3 in operation, including load steps.
2. **USB.** Test USB alone, 12 V alone, both connection orders, both plug
   orientations and hot removal. Check GPIO21, premature attachment and
   [back-voltage](https://usb.org/sites/default/files/USB-IFTestProc1_3.pdf#page=113).
   Test [recovery](#manual-usb-recovery) with blank flash and a faulty image.
3. **Interlock.** Use dummy loads. Monitor ARM, TP7, R21 and J2 during boot,
   reset, download, brownout, watchdog timeout, driver reset and USB loss.
   Require both motors disabled and the solenoid off until explicitly enabled.
4. **Motion and heat.** Verify both UART addresses. Power down to connect
   the motors. Start below 1 A RMS per phase and within the motor rating.
   Check direction, STEP counts, coil current,
   solenoid turn-off and rail transients during simultaneous motion and USB
   traffic. Measure component temperatures to equilibrium in the enclosure.
   Stop if any component exceeds its limits.

## Routing and power

After the [build](../README.md#shared-build), go to `output/review/` under
`pcb/PCW-MC-C3/`. Open `pcb-routing.en.html` or `pcb-routing.zh.html` to
trace a net and `view/L3-power.svg` to inspect the power pours.

- USB, STEP and DIR stay on L1 over continuous L2 ground. The solenoid
  signal crosses X DIR and X STEP on L4 at R23. Each of the 17 signal vias
  has a ground via within 1.39 mm center to center.
- V3V3 and V12 each form one connected region on L3. The L1 pour between
  C24 and C31 carries 12 V across the motor drivers. L3 retains ground
  beneath the L4 signals.

The [DC model](../../tests/pcb/power.py) estimates the largest drop in
the supply copper. It excludes the adapter, connectors, fuse, MOSFETs
and ground return. The stress case loads one VS pin per driver.
These currents are rail loads, separate from motor winding current.

| Rail | Nominal load, 20 °C copper | Stress load, 80 °C copper |
| --- | --- | --- |
| V12 | 2.5 A → 17.13 mV | 3.0 A → 31.39 mV |
| V3V3 | 0.55 A → 2.89 mV | 1.0 A → 6.73 mV |

<details>
<summary>Electrical calculations and bench checks</summary>

- **12 V input.** F1 and the reverse-polarity MOSFET Q4 feed V12.
  D6 clamps the rail and D7 limits Q4 gate voltage.
  C6, C17, C24 and C31 total 707 µF nominal, or 8.5 mC
  at 12 V. Check adapter startup and regenerative overshoot. At 18.5 mΩ
  and 2.5 A, Q4 would dissipate 116 mW before temperature rise.
- **Regulator.** At 12 V, the [TPS54302 feedback limits](https://www.ti.com/lit/ds/symlink/tps54302.pdf#page=5)
  and 1% tolerances on R2 (22 kΩ) and R1 (4.7 kΩ) give 3.247–3.529 V
  before bias current and ripple. Check loop stability and effective
  capacitance under load. Initial targets are ≥44 µF across C4/C5 and
  ≥10 µF at C9. Verify the [module supply](https://documentation.espressif.com/esp32-c3-mini-1_datasheet_en.pdf)
  can deliver at least 0.5 A and measure droop during radio bursts.
- **Reset.** [U2](https://www.ti.com/lit/ds/symlink/tlv803e.pdf) has a
  3.08 V threshold and a nominal 200 ms delay. R3 (10 kΩ) and C7 (1 µF)
  take about 14 ms to reach 75% of V3V3 from zero after release.
  With R4 at 820 Ω and a 0.30 V sink level, EN stays below 0.56 V at
  3.6 V. Check the discharge time during brownout.
- **Boot straps.** Use 0.75 VDD and 0.25 VDD as the high and low limits.
  At 10 µA leakage a 10.1 kΩ pull-up loses 101 mV. With 100 pF it reaches
  75% in 1.4 µs without leakage. The 1 kΩ recovery resistor gives about
  0.11 VDD on GPIO9 with a typical 45 kΩ internal pull-up. Verify all
  three straps at EN release and through the 3 ms hold time.
- **USB.** [U4](https://www.ti.com/lit/ds/symlink/tpd4e05u06.pdf) protects
  D+, D− and VBUS. R13 and R14 pull each CC pin to ground through 5.1 kΩ.
  Q1 senses VBUS through R8 (47.5 kΩ). R10 pulls its collector up to
  V3V3 through 10 kΩ. R9 (10 kΩ) limits contention with GPIO21 to
  0.37 mA at 3.6 V. VBUS sensing cannot gate the ROM D+ pull-up.
- **Outputs.** [U5](https://www.ti.com/lit/ds/symlink/sn74lvc1g132.pdf)
  enables [U6 and U7](https://www.ti.com/lit/ds/symlink/sn74lvc1g125.pdf)
  only when EN and ARM are both high. R26 pulls the active-low enable inputs to V3V3.
  With the outputs floating, R21 pulls the Q2 base to GND and R29 pulls ENN to V3V3.
  These three pulls are 10 kΩ. At 30 µA combined leakage, R29 drops up
  to 0.303 V. Verify flyback through D5 and heating in Q3 under PWM.
- **Drivers.** U8 and U9 have 132–200 kΩ internal DIR pull-downs. At
  1 A RMS, each 0.100 Ω shunt dissipates 0.10 W. Check both drivers,
  shunts, regulator, capacitors and MOSFETs at thermal equilibrium.

</details>

## License

[MIT license](../../LICENSE) · [Library and model sources](kicad/libraries/sources.json) · [KiCad library license](kicad/libraries/KICAD-LICENSE.md)
