# PCW-MC-S3 v1.0

60 × 50 mm · ESP32-S3-WROOM-1U-N16R8 · 16 MB flash · 8 MB octal PSRAM · USB Serial/JTAG

[KiCad project](kicad/PCW-MC-S3.kicad_pro) · [Parts catalog](jlc-parts.csv) · [Build](../README.md#shared-build) · [Review files](../README.md#outputs)

**Prototype.** Factory review, bench tests and the [ESP32-S3 firmware port](#firmware)
are pending. Paw’s `--board pcw` profile targets PCW-MC-01 only.

## Connections

Supply 12 V at **J2**, even when flashing over USB. Leave J3–J5 disconnected
during first power-up and [JTAG debugging](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-reference/system/wdts.html#jtag-watchdogs).
Halting the CPU can leave the outputs active.

| Connector | Function | Wiring and interface |
| --- | --- | --- |
| J1 | USB-C | Native USB Serial/JTAG |
| J2 | 12 V DC, 3 A supply | 5.5 × 2.5 mm center-positive plug |
| J3 | 12 V, 0.8 A solenoid | Pin 1 (lower) is switched +12 V. Pin 2 (upper) is ground. |
| J4 | X motor | TMC2209 U8, UART address 0 |
| J5 | Y motor | TMC2209 U9, UART address 1 |

View the component side with J4 and J5 at the bottom. Both JST XH headers
use pins 1–2 (A1/A2) for one winding and 3–4 (B1/B2) for the other.
Disconnect power before changing wiring. Use a supply with short-circuit
protection. The board is designed for 2.5 A continuous input.

The four Ø3.2 mm mounting holes are on a 52 × 42 mm pattern. Allow clearance
for the plugs, solder tails and antenna lead. Fit an external antenna before
enabling Wi-Fi or Bluetooth.

## Routing

USB and both STEP/DIR pairs run on L1 over L2 ground. The L1 12 V pour
links C23 and C30. L3 provides the ground return for L4 motor traces and
signal crossings. The [Gerber checks](../../tests/pcb/copper.py) verify
the return paths after drilling.

### 分区查线

构建后在 `output/review/pcb-routing.zh.html` 中点选走线或过孔。页码对应同目录下的 `schematic.html`。

| 原理图页 | 功能 | 走线与测量 |
| --- | --- | --- |
| 02 | 12 V 输入 | J2 → F1 → Q2。用 TP7（12V）和 TP8（GND）测量保护后的电压。 |
| 02 | 3.3 V 降压 | 在 C9 和 C10 之间用 TP5（3V3）和 TP6（GND）测量 U4 输出。 |
| 03 | 复位与下载 | 用 TP1（EN）和 TP2（GND）测量复位信号。下载时短接 TP4（IO0）与 TP3（GND）。 |
| 03 | 驱动串口 | GPIO13 经 R23 接入共用总线。用 TP10（TMC）和 TP9（GND）观察 GPIO14 上的信号。 |
| 04 | USB-C | J1 → U2 → R9、R10 → U3。Q1 检测 VBUS。 |
| 05、06 | 电机 | X 轴为 U3 → U8 → J4，Y 轴为 U3 → U9 → J5。 |
| 07 | 电磁铁 | U3 → U7 → Q3 → Q4 → J3。D6 用于续流。 |
| 08 | 指示灯 | D1 报警，D2 空闲，D3 指示 3.3 V 电源，D7 指示 J3 输出。 |
| 09 | 联锁 | 用 TP12（ENN）和 TP11（GND）测量 U6 输出。高电平禁用两路驱动。 |

## Firmware

Port the [device firmware](../../firmware/esp32/Cargo.toml) and
[host flasher](../../src/physiclaw/common/firmware.py) together. The current
PCW profile expects a CP2102N, a classic ESP32 image and a 4 MB flash layout.
Update [board identification and the arm check](../../src/physiclaw/core/hardware/grbl.py)
for PCW-MC-S3 and GPIO9. Use USB Serial/JTAG for commands and a separate
channel for logs. USB disconnects must leave step timing undisturbed.

### GPIO assignments

| GPIO | U3 pad | Signal | Firmware behavior |
| --- | --- | --- | --- |
| 0 | 27 | BOOT_N | R11 pulls high (10 kΩ). Use TP4 for [USB recovery](#manual-usb-recovery). |
| 1, 2 | 39, 38 | STATUS_ALARM, STATUS_IDLE | Active high. Red alarm and green idle LEDs. |
| 3 | 15 | JTAG_SEL | Leave as input. R12 pulls high for USB JTAG when strap selection is enabled. |
| 9 | 17 | ACTUATOR_ARM | Start low. High arms the interlock. |
| 10, 11 | 18, 19 | X_DIR, X_STEP | Set direction before stepping. Idle STEP low. |
| 12 | 20 | DRV_DISABLE_CMD | Hold high until motion is enabled. |
| 13, 14 | 21, 22 | TMC_TX, TMC_BUS | UART1 TX through R23 (1 kΩ), RX directly on the bus. |
| 16 | 9 | USB_PRESENT_N | Input without pulls. Low indicates VBUS. |
| 19, 20 | 13, 14 | USB_DM, USB_DP | Reserve for USB Serial/JTAG. |
| 21, 47 | 23, 24 | Y_DIR, Y_STEP | Same timing as X. STEP uses the upper GPIO bank. |
| 48 | 25 | SOL_CMD | Active-high PWM. Start low. |

Use a GPIO API or 64-bit masks for GPIO47 and GPIO48. Check simultaneous
X and Y steps across both GPIO banks. Disable the external 32 kHz oscillator
on GPIO15/16. Leave GPIO45/46 unloaded and reserve GPIO35–37 for octal PSRAM.
See the [ESP32-S3 hardware checklist](https://docs.espressif.com/projects/esp-hardware-design-guidelines/en/latest/esp32s3/schematic-checklist.html).

### Startup sequence

1. Hold `ACTUATOR_ARM`, `SOL_CMD` and both STEP lines low. Hold `DRV_DISABLE_CMD` high.
2. Configure UART1 at 115200 baud without flow control. Set `SENDDELAY` ≥ 2
   at both addresses before reading. Configure both drivers for 0.100 Ω
   external shunts and the internal reference. Set microstepping explicitly
   because the reset defaults differ.
3. Distinguish replies from TX echo. Verify registers and `IFCNT` before
   raising `ACTUATOR_ARM`. Keep PWM off and both drivers disabled while arming.
   Repeat after either driver resets.

U5 enables U6 and U7 only when EN and `ACTUATOR_ARM` are high. A CPU-only
reset or a firmware stall can leave EN high. Test shutdown on watchdog
reset and USB loss.

## Test points

Each signal has a nearby ground pad. All twelve pads are Ø1.0 mm.
See `output/review/view/probe-map.svg` and `output/review/assembly/probe-points.csv`.

| Pad | Marking | Signal | Function |
| --- | --- | --- | --- |
| TP1 | EN | ESP_EN | SW1 pulls low during reset |
| TP2 | GND | GND | Reset reference beside U1 |
| TP3 | GND | GND | Upper recovery pad |
| TP4 | IO0 | BOOT_N | Lower recovery pad |
| TP5 | 3V3 | V3V3 | Buck output between C9 and C10 |
| TP6 | GND | GND | Buck ripple reference below TP5 |
| TP7 | 12V | V12 | Protected supply between C11 and Q2 |
| TP8 | GND | GND | Ground below TP7 |
| TP9 | GND | GND | UART reference above TP10 |
| TP10 | TMC | TMC_BUS | Shared driver UART on the GPIO14 side of R23 |
| TP11 | GND | GND | Ground above and to the right of TP12 |
| TP12 | ENN | DRIVERS_DISABLE | U6 output to U8 and U9. High disables both drivers. |

## Manual USB recovery

1. Disconnect J3–J5. Apply 12 V at J2 and connect J1 to the host.
2. Bridge TP4 (IO0) to TP3 (GND) and tap SW1 (RST) to enter
   [download mode](https://docs.espressif.com/projects/esp-idf/en/stable/esp32s3/api-guides/usb-serial-jtag-console.html).
   **Do not bridge R11.** Pin 1 carries 3.3 V.
3. Remove the bridge after USB enumeration. Tap SW1 again to boot from flash.

## Order at JLCPCB

Follow the [JLCPCB ordering instructions](../README.md#order-at-jlcpcb)
using the files in `pcb/PCW-MC-S3/output/jlc/`.

| BOM lines | Placements | SMT | Through-hole | Filled vias |
| ---: | ---: | ---: | --- | --- |
| 44 | 95 | 88 | 7 (C11, C23, C30 and J2–J5) | 44 (U3 × 12, U8 × 16, U9 × 16) |

| Item | Specification |
| --- | --- |
| Edge rails | 10 mm top and bottom, 5 mm on each side. Confirm J1/J2 clearance before approving tabs or cuts. |
| Stackup | 1.6 mm JLC04161H-7628 with ENIG finish. 1 oz outer and 0.5 oz inner copper. L2 is solid ground. |
| USB impedance | [90 Ω ±10% differential](../README.md#usb-impedance) on L1 over L2. Request a TDR coupon report. |
| Vias | Fill and cap only the Ø0.32 mm thermal vias. Tent the other 161 vias on both faces. |
| Mask and legend | Green mask, white ink. Keep all twelve test pads exposed. |
| Stencil | 0.10 mm foil. Preserve the supplied paste apertures, especially at U2, U3, U8 and U9. Solder all four J1 shell tabs separately. |

Check U3 ([C3013946](https://jlcpcb.com/partdetail/ESP32-S3-WROOM-1U-N16R8/C3013946))
with J4 and J5 at the bottom. Pin 1 is at the upper left and the antenna
socket at the upper right. The CPL origin for U3 is 0.505 mm below the module
center. Verify that both rows of castellations line up with their pads in the
DFM drawing. The [land pattern](https://documentation.espressif.com/esp32-s3-wroom-1_wroom-1u_datasheet_en.pdf#page=46)
has a 3.7 × 3.7 mm ground pad with nine 0.9 mm square stencil openings.

Check the factory stencil at U2. Its 0.20 × 0.565 mm apertures have an
area ratio of 0.77 with 0.10 mm foil. At 0.12 mm the ratio falls to 0.64,
below [JLCPCB’s recommended 0.66](https://jlcpcb.com/blog/smt-stencil-design-tips-for-improving-solder-paste-deposition).

## Electrical tests

- **USB-C.** With USB alone, TP5 must stay off. Test both plug orientations
  and both power-up orders. Q1 senses VBUS on GPIO16, but the
  [GPIO20 pull-up](https://documentation.espressif.com/esp32-s3_datasheet_en.pdf#page=17)
  can drive D+ before firmware starts. With 12 V present, check VBUS, D+
  and D− before enumeration and after disconnect during reset, ROM download
  and normal operation. Follow the [USB-IF back-voltage procedure](https://usb.org/sites/default/files/USB-IFTestProc1_3.pdf#page=113).
- **Interlock.** Monitor TP5, TP1, R24.2, TP12, R26.2 and J3 during reset,
  download, brownout and rearming. With valid logic power and the board
  disarmed, R24.2 and TP12 must be high, R26.2 low and J3 off. Check for
  unintended pulses during transitions.
- **Power.** Check inrush at J2, Q2 gate voltage and D4 clamping. Measure
  startup overshoot at U3 and effective capacitance at C6 and C4 under bias.
- **Motors and solenoid.** Test solenoid turn-off with a dummy load. Check
  1 µs direction setup, 4 µs STEP high time, phase currents and temperatures
  during simultaneous USB traffic, motor motion and PWM.
- **Module temperature.** Measure ambient temperature beside U3 under load.
  The [module datasheet](https://documentation.espressif.com/esp32-s3-wroom-1_wroom-1u_datasheet_en.pdf#page=3)
  specifies 65 °C maximum by default and 85 °C with PSRAM ECC enabled.
  ECC uses 1/16 of the PSRAM.

## License

© 2026 QiaoQian. [MIT license](../../LICENSE).
See the [library and model sources](kicad/libraries/sources.json) and
[KiCad library license](kicad/libraries/KICAD-LICENSE.md).
