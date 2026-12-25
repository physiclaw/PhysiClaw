# Paw for ESP32

Paw implements the subset of Grbl that PhysiClaw uses for XY motion and
solenoid control. One [Rust package](Cargo.toml) builds the
[ESP32 firmware](src/bin/esp32/main.rs) and the
[desktop simulator](src/bin/simulator.rs). Both use the same
[controller](src/controller.rs), planner and configuration parser.

See the [firmware guide](../README.md) to build and flash a board. Run all
commands below from the repository root.

## Run the simulator

Use stable Rust 1.89 or later. The simulator reads commands from standard
input and drives virtual pins. This example loads the PCW profile.

```sh
cargo run --locked --manifest-path firmware/esp32/Cargo.toml --bin simulator -- \
  firmware/config/pcw-mc-01.yaml
```

For MKS, use `firmware/config/mks-dlc32.yaml` as the last argument.
Wait for `Grbl 1.1 [Paw]`. Enter one line at a time and wait for each `ok`.

```gcode
G91 G1 F600
X1
Y0.5
X-1 Y-0.5
G4 P0
```

The first line selects relative motion at 600 mm/min. The three moves
return to the starting point. A move's `ok` confirms acceptance.
**The `ok` from `G4 P0` confirms completion.**

Now type `?` and press Enter. The first status report should show the origin.
The extra `ok` acknowledges the empty line sent by Enter.

```text
<Idle|MPos:0.000,0.000,0.000|FS:0,0|WCO:0.000,0.000,0.000>
ok
```

Send `G90` to resume absolute positioning. A serial client can send `?`
alone to get just the status report.

## Code layout

Follow a move from the serial port to the motor pins.

1. [`Controller::receive`](src/controller.rs) passes bytes to the
   [decoder](src/command.rs). The [parser](src/command/parser.rs) checks
   the line. [G-code state](src/gcode.rs) resolves omitted axes, feed,
   distance mode and work offsets.
2. The [planner](src/motion.rs) looks ahead up to eight moves. It computes
   [acceleration and step timing](src/motion/line.rs) for both motors.
   At low speeds, adaptive multi-axis step smoothing (AMASS) gives the
   slower motor finer timing within each step interval.
3. `Controller::tick` refills the [pulse queue](src/stepper.rs), aiming to
   keep 60 ms of motion ready when the planned path is long enough.
4. On the ESP32, the [timer interrupt](src/bin/esp32/step_timer.rs) launches
   each pulse through [RMT](src/bin/esp32/rmt.rs) or
   [I²S](src/bin/esp32/i2s_static.rs). The simulator advances the same
   queue from `tick`.

[Reported position](src/controller/report.rs) counts completed pulses.
There is no encoder feedback, so Paw cannot detect a missed mechanical step.
If the queue empties before a planned stop, the timer cuts power to the
motors and solenoid. The [controller](src/controller/recovery.rs) cancels
pending commands and preserves the last confirmed step count.

## Configuration

The installed `/config.yaml` selects the stepping engine and wiring.
PhysiClaw checks the `board` label and interlock when it connects.
Keep the shipped label and pin assignments for each board.

| Profile | `stepping.engine` | Motor hardware | ARM interlock |
| --- | --- | --- | --- |
| [MKS-DLC32](../config/mks-dlc32.yaml) | `I2S_STATIC` | Shift register and StepStick drivers | None |
| [PCW-MC-01](../config/pcw-mc-01.yaml) | `RMT` | Two TMC2209 drivers configured over UART1 | GPIO27 |

[`build.rs`](build.rs) reserves the PWM and ARM pins from both profiles so
the ESP32 can hold them low before reading LittleFS. At boot, the
[loader](src/storage.rs) reads up to 4,096 bytes of UTF-8. The
[parser](src/config/mod.rs) accepts the YAML mappings used in the profiles and
rejects duplicate keys, unknown settings and conflicting pins.

### Step timing

Both profiles request a 1 µs direction setup time (`stepping.dir_delay_us`)
and a 4 µs STEP pulse (`stepping.pulse_us`). Each setting accepts whole
microseconds from 1 through 10.

- **MKS** clocks the [shift register](src/i2so.rs) continuously at 8 MHz
  while the motors are enabled. Paw rounds each duration up to a whole
  32-bit frame. The shipped profile gives 4 µs of setup and a 4 µs pulse.
- **PCW** uses 1 µs RMT ticks, giving 1 µs of setup and a 4 µs pulse.

### XY motion

Both profiles use CoreXY with motor coordinates `A = X + Y` and
`B = X - Y`. The motors must use the same `steps_per_mm`.

For independent X and Y motors, remove the entire `kinematics` section,
including `x_scaler`, or replace it with the block below. Each axis can
then use its own `steps_per_mm`.

```yaml
kinematics:
  Cartesian:
```

For each axis, `steps_per_mm × max_rate_mm_per_min` must be at most 800,000.
The shipped profiles use `80 × 10000`, so increasing the step resolution
requires lowering the maximum rate.

### Motor idle time

Both profiles set `stepping.idle_ms` to `600000` (10 minutes). Read it with
`$/stepping/idle_ms`. The delay starts at the last pulse. A synchronized
dwell counts toward the delay and defers release until the dwell ends.

| `idle_ms` | Motor release |
| --- | --- |
| `0` | Release as soon as motion and any synchronized dwell finish. |
| `255` or omitted | Disable automatic release. Use `$MD` to release the motors while idle. |
| `1`–`254` or `256`–`4294967295` | Hold for that many milliseconds. For example, `86400000` holds for 24 hours. |

Use whole milliseconds. Paw rounds fractions, so `254.5` selects `255`.
At `255`, MKS enables the motors when Paw arms. PCW waits for the first
move. Status queries and moves too small to produce a step leave the idle
timer unchanged.

### Solenoid limits

Both profiles use the [default timeouts](src/config/mod.rs) and 1,000 Hz
PWM. Each timeout accepts whole milliseconds from `1` through `4294967295`.

```yaml
solenoid:
  max_strike_ms: 6000
  max_contact_ms: 30000
```

The [strike timer](src/coil.rs) runs above `S750`. The contact timer runs
above `S0` and includes the strike. Switching from `S1000` to `S500` keeps
the contact timer running. Each timer resets only after duty stays at or
below its threshold for a full PWM cycle. Repeating `M3` cannot extend a
deadline.

While PWM is active, the ESP32 timer checks the motor driver and any
configured interlock, even during a stationary press. It schedules the
next check at most 1 ms ahead. A detected driver fault or an expired
timeout stops motion, shuts off the solenoid and raises `ALARM:3`.

## Serial commands

UART0 uses 115200 baud, 8N1. Send up to 128 ASCII bytes per line, followed
by CR, LF or CRLF. Wait for `ok` or `error:n` before sending another line.
A second line while a command is pending triggers `ALARM:3`. Send real-time
commands such as `?` and Ctrl-X as single bytes without a line ending.

| Command | Effect |
| --- | --- |
| `$I`, `$/board` | Read the Paw version or installed profile label. |
| `$/stepping/idle_ms` | Read the motor idle delay in milliseconds. |
| `$/interlock/arm_pin`, `$GD` | Read the ARM pin or `NO_PIN`. Use `$GD` to read the level of a configured pin. |
| `G21`, `G94` | Select millimetres and feed in mm/min. |
| `G90`, `G91`, `G92` | Select absolute or relative moves, or assign work coordinates. |
| `G0`, `G1` | `G0` selects rapid motion. `G1` requires a positive feed. Plain `X` or `Y` words reuse the last motion mode. |
| `G4 P0`, `G4 P0.5` | Wait for motion to finish. `P0.5` adds a half-second dwell. Paw truncates to whole milliseconds. |
| `M3 S0` through `M3 S1000` | Set PWM duty in steps of 0.1%. Changes wait for motion to finish. |
| `M5` | Turn off the solenoid after queued motion finishes. |
| `?` | Report state, position, motor feed and PWM duty. |
| `$10=0`, `$10=1` | Report work position (`WPos`) or machine position (`MPos`). |
| `$MD` | Release both motors while idle. The solenoid and ARM state stay unchanged. |
| Ctrl-X (`0x18`), `$X` | Reset the controller or request recovery from `Alarm`. |

**`Idle` describes motion.** In `FS:0,500`, motor feed is zero and the
solenoid is still active at 50% duty. Send `M5`, wait for `ok`, then use
`?` to confirm `FS:0,0`.

### Stop and recovery

When idle and unlocked, Paw rejects `G2 X1` with `error:20` and `$H` with
`error:3`. If PWM is active, a rejected line also stops the machine and
locks the controller. Sending `!` during motion aborts the move. Paw cannot
resume it.

After Ctrl-X, stop sending bytes and wait for the startup banner. Paw
discards input until the line has been quiet for 2 ms. A reset during
motion, a dwell or solenoid activation leaves the controller locked.

After a reset, `ALARM:3` or an error during a press, send `?` to check
the controller state before issuing another command.

- **Alarm** — Check the rig and its position before reconnecting.
  `$X` rechecks the drivers and any configured interlock. With the shipped
  MKS profile, PhysiClaw sends `$X` automatically when it connects in this
  state. PCW requires an explicit unlock.
- **ConfigAlarm** — Correct the fault and cycle board power. `$X` cannot
  clear this state. Causes include invalid configuration, a failed driver
  check, a pulse with uncertain completion, a queue underrun or a warm
  ESP32 restart.

## Build and preview

Follow the [firmware guide](../README.md#build-and-preview) to install the
Xtensa toolchain, build `paw.zip` and preview the flash layout. To lint the
ESP32 binary, run Clippy from the package directory so Cargo reads the
[target settings](.cargo/config.toml).

```sh
. "$HOME/export-esp-198.sh"
(cd firmware/esp32 && cargo +esp-1.98 clippy --release --locked \
  --target xtensa-esp32-none-elf -Zbuild-std=core,alloc \
  --bin paw --features esp32 -- -D warnings)
```

## Tests

The native checks assume the shipped profiles. They require stable Rust
with rustfmt and Clippy, Make, uv and Python 3.12 or later.

```sh
make esp32-check
uv run --locked pytest -q tests/firmware/host_clients.py
```

`make esp32-check` runs rustfmt, Clippy, Rust tests and Python firmware tests.
The [interrupt tests](tests/interrupts.rs) simulate stalls, delayed pulses,
clock rollover and faults during motion and stationary presses. The
[serial tests](tests/test_serial.py) use a pseudo-terminal on POSIX.
The second command checks the PhysiClaw clients against the simulator.

### ESP32 emulation

The [emulation tests](tests/test_esp32.py) boot the packaged application.
Rebuild `paw.zip` after changing the firmware or profiles. Set `ESP32_QEMU`
to Espressif's Xtensa QEMU executable.

```sh
ESP32_QEMU=/path/to/qemu-system-xtensa uv run --locked \
  python -m pytest -q firmware/esp32/tests/test_esp32.py
```

QEMU lacks the I²S peripheral. Paw uses virtual GPIO for MKS motion only
when the emulated MAC address is zero. With a nonzero MAC, the missing
peripheral must trigger `ConfigAlarm`. The PCW tests verify that Paw stays
disarmed when the TMC2209 drivers fail to respond. Check physical pulse
timing on the board.

## Before running hardware

- Follow the [flash procedure](../README.md#flash-a-board). Verify the installed
  profile with `$/board` before enabling motion.
- Establish the starting position and check the full travel envelope.
  Position is open-loop. Paw reads `max_travel_mm` but does not enforce
  travel limits.
- Verify motor direction, enable polarity, step timing and PWM release
  before attaching loads. An MKS shift register can retain its last output
  across an MCU reset. For PCW, follow the
  [interlock checks](../../pcb/PCW-MC-01/README.md#motor-drivers-and-interlock).
- Check the [solenoid limits](#solenoid-limits) against the installed coil.
  Timeouts alone cannot establish a safe thermal rating.
