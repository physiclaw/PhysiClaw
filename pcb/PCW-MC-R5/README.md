# PCW-MC-R5 v1.0

50 × 50 mm · ESP32-C3FH4X · 4 MB flash · USB Serial/JTAG

[KiCad project](kicad/PCW-MC-R5.kicad_pro) · [Parts catalog](jlc-parts.csv) · [Build](../README.md#shared-build) · [Review files](../README.md#outputs)

**R5 requires an [ESP32-C3 firmware port](#firmware).** Paw’s `--board pcw`
profile targets MC-01.

## Connections

Power the board through J3, including during USB flashing. Leave J2, J4
and J5 disconnected for initial power-up. The continuous input target is 2.5 A.

| Connector | Function |
| --- | --- |
| J1 | USB-C Serial/JTAG |
| J2 | 12 V, 0.8 A solenoid. Pin 1 is switched +12 V and pin 2 is ground. |
| J3 | 12 V, 3 A supply with short-circuit protection and a center-positive plug for a 2.5 mm pin. |
| J4 | X motor · TMC2209 U8, UART address 0 |
| J5 | Y motor · TMC2209 U9, UART address 1 |

J4 and J5 use 2.50 mm JST XH headers. With power disconnected, check
continuity across each winding. The underside marks pins 1–2 as A1/A2
and pins 3–4 as B1/B2.

The four Ø3.2 mm mounting holes have a 42.5 × 42.5 mm pitch.
Use washers and standoffs up to 7 mm in diameter. The
[existing holder](../../hardware/parts/custom/pcb_holder.py) uses an
[82 × 62 mm pattern](../../hardware/parts/_fits.py) and will not fit.

## Firmware

[Paw](../../firmware/esp32/src/bin/esp32/main.rs) uses GPIO1 and GPIO3
for its host UART. R5 assigns them to the interlock and solenoid.
Use [USB Serial/JTAG](https://docs.espressif.com/projects/esp-idf/en/stable/esp32c3/api-guides/usb-serial-jtag-console.html)
for host traffic and keep logs separate.

- Disable Wi-Fi and Bluetooth. U3 has no antenna or RF matching network.
- Reserve GPIO11 for the flash supply. Disable the external 32 kHz oscillator
  to free GPIO0 and GPIO1.
- **Do not program eFuses from the onboard regulator.** Its nominal 3.386 V
  exceeds the [3.3 V limit during eFuse writes](https://documentation.espressif.com/esp32-c3_datasheet_en.pdf#page=55).

### GPIO assignments

| GPIO | U3 pad | Signal | Firmware behavior |
| --- | --- | --- | --- |
| 0, 10 | 4, 16 | X_STEP, Y_STEP | Use separate RMT transmit channels. Idle low. |
| 1 | 5 | ACTUATOR_ARM | High arms the interlock. |
| 2 | 6 | DRV_DISABLE_CMD | Hold high through reset and until motion is enabled. |
| 3 | 8 | SOL_CMD | Active-high PWM. |
| 4, 5 | 9, 10 | X_DIR, Y_DIR | Set direction before the first step. |
| 6, 7 | 12, 13 | TMC_BUS, TMC_TX | UART1 RX and TX. TX connects to the bus through R6 (1 kΩ). |
| 8 | 14 | STATUS_ALARM_N | Keep high during reset. Drive low for the red alarm LED. |
| 9 | 15 | BOOT_N | Leave as input. R7 pulls high for normal boot. |
| 18, 19 | 25, 26 | USB_DM, USB_DP | Reserve for USB Serial/JTAG. |
| 20 | 27 | STATUS_IDLE_N | Release UART0 RX, then drive low for the green idle LED. |
| 21 | 28 | USB_PRESENT_N | Release UART0 TX. Use an input without pulls. Low indicates VBUS. |

### Startup sequence

1. Hold `DRV_DISABLE_CMD` high and both STEP lines, `SOL_CMD` and `ACTUATOR_ARM` low.
2. Configure U8 and U9 over UART1. Distinguish each reply from the transmit
   echo. Verify both configurations before raising `ACTUATOR_ARM`.
3. Repeat after either driver resets.

If the RMT clock is asynchronous to APB, apply the
[RMT-897 workaround](https://docs.espressif.com/projects/esp-chip-errata/en/latest/esp32c3/03-errata-description/shared/rmt-false-memory-empty-or-full-status.html).

## Test points

See `output/review/view/probe-map.svg` for the top-side pad locations.

| Pad | Marking | Signal | Check |
| --- | --- | --- | --- |
| TP1 | 3V3 | V3V3 | Logic supply at C9 |
| TP2 | EN | ESP_EN | SW1 pulls low during reset |
| TP3 | GND | GND | Ground beside U1 |
| TP4 | Unmarked | BOOT_N | Ø0.50 mm pad for USB recovery |
| TP5 | 12V | V12 | Protected supply after F1 and Q4 |
| TP6 | GND | GND | Ground beside TP5 |
| TP7 | TMC | TMC_BUS | Shared driver UART |
| TP8 | DIS | DRIVERS_DISABLE | High disables both drivers |

## Manual USB recovery

1. Disconnect 12 V, USB and all loads. Connect TP4 to TP3 (GND) through
   a temporary 1 kΩ resistor. **Do not bridge R7.** Pad 1 carries 3.3 V.
2. Apply 12 V at J3. Wait for EN to rise, connect USB at J1, then press
   and release SW1. Keep GPIO2 and GPIO8 high and GPIO9 low through reset
   and for at least [3 ms after EN rises](https://documentation.espressif.com/esp32-c3_datasheet_en.pdf#page=30).
3. Release the probe once the host detects download mode. If using a soldered
   lead, finish flashing and disconnect both supplies before removing it.
   Reset with TP4 free for normal boot.

## Order at JLCPCB

Use the [shared order instructions](../README.md#order-at-jlcpcb) with
`pcb/PCW-MC-R5/output/jlc/`.

| BOM lines | Placements | SMT | Through-hole | Filled vias |
| ---: | ---: | ---: | --- | --- |
| 49 | 107 | 100 | 7 (C26, C30, C40 and J2–J5) | 41 (U3 × 9, U8 × 16, U9 × 16) |

| Item | Specification |
| --- | --- |
| Stackup | 1.6 mm JLC04161H-7628 with ENIG finish. L2 is ground. L3 carries 12 V and 3.3 V and provides the ground return for L4 signals. |
| USB impedance | 90 Ω ±10% differential. The coupled L1 traces are 0.28 mm wide with a 0.22 mm gap over L2. |
| Panel | 10 mm on each side. Ask JLC to keep breakaway tabs clear of J1–J5. |
| J1 shell | Arrange stencil openings or separate soldering for all four tabs. |

Check the top view with J4 and J5 at the bottom. U3 pin 1 is at the upper
left and Y1 pin 1 at the lower left. The cathodes of D1 and D2 face left,
toward the silkscreen bars.

## First-article checks

1. With the loads disconnected, check 3.3 V at U3, VDD_SPI (at least 3.0 V),
   the 40 MHz clock and boot straps. Monitor TP2, GPIO1, TP8 and J2 during
   power loss, reset and flashing. Both drivers and the solenoid must stay
   off until armed.
2. Test USB alone and 12 V alone. With both connected, test both plug
   orientations and connection orders. Check backfeed, GPIO21, enumeration,
   manual recovery and reconnection after cycling 12 V.
3. Verify both UART addresses and solenoid shutoff with a dummy load
   before connecting actuators. During motion with USB traffic and solenoid
   PWM, check pulse counts, 1 µs direction setup and 4 µs STEP high time.
4. Under load, measure supply transients at U1, U3, U8 and U9. Check driver,
   shunt, capacitor and regulator temperatures in the intended enclosure.

## License

© 2026 QiaoQian. [MIT license](../../LICENSE).
See the [library and model sources](kicad/libraries/sources.json) and
[KiCad library license](kicad/libraries/KICAD-LICENSE.md).
