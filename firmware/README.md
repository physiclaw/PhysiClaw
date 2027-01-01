# Paw firmware

Paw controls XY motion and the solenoid. The MKS-DLC32 V2.1 and PCW-MC-01
run the same ESP32 application. At boot, Paw reads the board’s `/config.yaml`
from LittleFS to configure the motor drivers, pins and timing.

| Controller | Flash option | Profile |
| --- | --- | --- |
| MKS-DLC32 V2.1 | `--board mks` | [mks-dlc32.yaml](config/mks-dlc32.yaml) |
| [PCW-MC-01 v1.0](../pcb/PCW-MC-01/README.md) | `--board pcw` | [pcw-mc-01.yaml](config/pcw-mc-01.yaml) |

Use `--board pcw` only for PCW-MC-01. Paw does not yet support
[PCW-MC-C3](../pcb/PCW-MC-C3/README.md#gpio-assignments) or
[PCW-MC-R5](../pcb/PCW-MC-R5/README.md#gpio-assignments). Both need an
ESP32-C3 port. Their pin assignments differ for ARM, X DIR, X STEP,
Y STEP and TMC TX.

To try Paw without a board, [run the simulator](esp32/README.md#run-the-simulator).
To change a setting, edit the [board profile](esp32/README.md#configuration),
rebuild the bundle and flash it with `--bundle`. Keep the `board` label intact.

## Build and preview

Run these commands from the repository root. You need Make, uv, Python 3.12+
and stable Rust 1.89+ managed by rustup. Install the pinned Xtensa toolchain
once.

```sh
cargo install espup --locked --version 0.19.0
espup install --targets esp32 --name esp-1.98 --toolchain-version 1.98.1.0 \
  --export-file "$HOME/export-esp-198.sh"
```

Load the environment in each new shell, build `paw.zip` and preview it.

```sh
. "$HOME/export-esp-198.sh"
make firmware
uv run physiclaw flash --bundle firmware/esp32/target/paw.zip --dry-run
```

The [builder](esp32/bundle.py) downloads the pinned bootloader on first use,
verifies its SHA-256 checksum and caches it. It checks both filesystem
images with the same configuration loader Paw uses at boot.

The dry run checks the application identity, partition table, profile labels
and checksums without opening or verifying a serial port. It previews both
profiles unless you specify `--board`.

## Flash a board

**Flashing replaces the entire filesystem, including `/config.yaml`.** Back up
any files you need. This procedure assumes secure boot and flash encryption
are disabled.

Check the model printed on the board. The CLI infers the profile from the
USB adapter ID. Paw cannot detect a profile installed on the wrong board.
Connect USB and the 12 V supply, then close PhysiClaw and any serial monitor
using the port.

```sh
uv run physiclaw flash --bundle firmware/esp32/target/paw.zip
```

- If multiple ports appear, add `--port` followed by the board's serial port.
- If the adapter is unknown, add `--board mks` or `--board pcw`. The CLI
  rejects a choice that conflicts with a recognized adapter.
- Omit `--bundle` only if you want to download the published firmware.

Complete the [hardware checks](esp32/README.md#before-running-hardware)
before moving the gantry or energizing the solenoid.

## Flash layout

Each flash writes three shared images and **one** filesystem using the
[4 MiB layout](esp32/bundle.py). Both filesystem choices appear at the
same address in the default preview.

| Offset | Image |
| --- | --- |
| `0x1000` | `bootloader.bin` |
| `0x8000` | `partitions.bin` |
| `0x10000` | `firmware.bin` |
| `0x3d0000` | `<board>/littlefs.bin` (128 KiB) |

The last 64 KiB are reserved for core dumps. A normal flash preserves this
region. `--erase` erases the entire chip before writing the images.
