# FluidNC firmware

`make firmware` builds one bundle for both boards at `firmware/output/fluidnc.zip`.
Each board has its own pin assignments and motor driver settings.

| Controller | `--board` | Machine configuration |
| --- | --- | --- |
| PCW-MC-01 v1.0 | `pcw-mc-01` | [pcw-mc-01/config.yaml](pcw-mc-01/config.yaml) |
| MKS DLC32 V2.1 | `mks-dlc32` | [mks-dlc32/config.yaml](mks-dlc32/config.yaml) |

## Build and preview

Run the commands from the repository root with Make, [uv](https://docs.astral.sh/uv/)
and Python 3.12 or later. Each build clears `firmware/output/` except for
`.cache/`.

```bash
make firmware
uv run physiclaw flash --bundle firmware/output/fluidnc.zip --dry-run
```

The preview checks both profiles, image sizes, partition boundaries and
SHA-256 checksums without opening a serial port.

## Flash a board

Back up any custom files on the controller. Flashing replaces its filesystem.
Connect the board over USB and turn on its 12 V supply.

```bash
uv run physiclaw flash --bundle firmware/output/fluidnc.zip
```

The CLI identifies the board by its USB serial adapter. Use `--port` to
select among multiple adapters and `--board` if the adapter is unrecognized.
Without `--bundle`, the CLI downloads the published firmware.

## Flash layout

The CLI writes four shared images and one board-specific LittleFS image.
The ESP32 application targets 4 MiB of flash in DIO mode at 80 MHz.

| Offset | Bundle file | Source |
| --- | --- | --- |
| `0x1000` | `bootloader.bin` | `wifi/bootloader.bin` from the FluidNC POSIX ZIP |
| `0x8000` | `partitions.bin` | Adapted from `wifi/partitions.bin` |
| `0xe000` | `boot_app0.bin` | `common/boot_app0.bin` from the POSIX ZIP |
| `0x10000` | `firmware.bin` | Converted from `esp32-noradio-firmware.elf` |
| `0x3d0000` | `<board>/littlefs.bin` | 128 KiB filesystem containing `/config.yaml` |

The ZIP also includes both source configurations, the FluidNC release tag
in `fluidnc_version.txt` and the SHA-256 hashes in `checksums.json`.

The CLI requires 128 KiB for LittleFS and reserves the last 64 KiB at
`0x3f0000` for [ESP32 core dumps](https://docs.espressif.com/projects/esp-idf/en/v4.4.7/esp32/api-guides/core_dump.html).
Flashing preserves saved dumps unless you use `--erase` to clear the entire chip.

## Build options

The default release is **v4.1.1**. The builder checks the size and SHA-256
of both downloads against `PINNED_ASSETS` in [firmware.py](firmware.py).
Use `make firmware ARGS="--help"` for release and output options.

To use local files, supply the POSIX ZIP and ELF from the same release.
Keep them outside `firmware/output/` or in its `.cache/` directory.

```bash
uv run firmware/firmware.py --tag v4.1.1 \
  --posix-zip /path/to/fluidnc-v4.1.1-posix.zip \
  --elf /path/to/esp32-noradio-firmware.elf
```

## Test changes

Put YAML comments on their own lines. FluidNC does not support inline
comments. When changing the partition layout, update both the builder and
the [CLI validator](../src/physiclaw/cli/_flash_layout.py).

```bash
uv run pytest tests/firmware tests/cli/test_flash.py
```

## Publish

After verifying the bundle, replace the firmware release asset.

```bash
gh release upload firmware_fluidNC firmware/output/fluidnc.zip \
  --clobber -R physiclaw/PhysiClaw
```

Redeploy `PhysiClaw-site` to refresh the [firmware download](https://physiclaw.ai/downloads/firmware/fluidnc.zip)
used by `physiclaw flash`.
