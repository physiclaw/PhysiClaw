# Third-Party Notices

PhysiClaw is [MIT](LICENSE)-licensed. The following components have their
own licenses.

## Paw firmware

The [Paw builder](firmware/esp32/bundle.py) uses the
[ESP-IDF bootloader distributed with espflash 4.3.0](https://github.com/esp-rs/espflash/tree/117be8448ca9b55bfaefc45383158f7c4162446e/espflash/resources/bootloaders).
It sets the flash parameters to DIO, 80 MHz and 4 MiB and updates the image
digest. See the [Apache License 2.0](licenses/Apache-2.0.txt) and
[Espressif's copyright and license notices](https://docs.espressif.com/projects/esp-idf/en/v5.5.1/esp32/COPYRIGHT.html).

The [Cargo lockfile](firmware/esp32/Cargo.lock) records the Rust dependencies
used to build Paw.

## Local vision

[OmniParser `icon_detect` v2.0](https://huggingface.co/microsoft/OmniParser-v2.0)
is distributed under [AGPL-3.0](licenses/AGPL-3.0.txt).
Copyright © Microsoft. YOLOv8 copyright © Ultralytics.

`physiclaw setup local-vision-model` installs the same weights converted
from `.pt` to `.onnx`. The corresponding source is the upstream release linked
above. PhysiClaw does not use the separate `icon_caption` model.
