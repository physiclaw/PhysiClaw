"""Check FluidNC image boundaries before handing a bundle to esptool."""

import hashlib
import struct
from collections.abc import Mapping

FLASH_OFFSETS = {
    "bootloader.bin": 0x1000,
    "partitions.bin": 0x8000,
    "boot_app0.bin": 0xE000,
    "firmware.bin": 0x10000,
    "littlefs.bin": 0x3D0000,
}
FLASH_SIZE = 4 * 1024 * 1024
SECTOR_SIZE = 4096

# ESP-IDF partition (type, subtype) for each image written after the table.
_PARTITIONS = {
    (1, 0): "boot_app0.bin",
    (0, 0x10): "firmware.bin",
    (1, 0x82): "littlefs.bin",
}


def image_capacities(table: bytes) -> dict[str, int]:
    """Read the actual OTA slot sizes and require a compatible 4 MiB layout."""
    if len(table) > SECTOR_SIZE or len(table) % 32:
        raise ValueError("Invalid partitions.bin size.")

    capacities = {
        "bootloader.bin": FLASH_OFFSETS["partitions.bin"]
        - FLASH_OFFSETS["bootloader.bin"],
        "partitions.bin": SECTOR_SIZE,
    }
    regions = []
    for i in range(0, len(table), 32):
        record = table[i : i + 32]
        if record == b"\xff" * 32:
            break
        if record[:2] == b"\xeb\xeb":
            if record[16:] != hashlib.md5(table[:i], usedforsecurity=False).digest():
                raise ValueError("Invalid partitions.bin checksum.")
            break
        if record[:2] != b"\xaaP":
            raise ValueError("Invalid record in partitions.bin.")
        kind, subtype, offset, size = struct.unpack_from("<BBII", record, 2)
        alignment = 0x10000 if kind == 0 else SECTOR_SIZE
        if not size or size % SECTOR_SIZE or offset % alignment:
            raise ValueError(f"Invalid partition at {offset:#x} in partitions.bin.")
        regions.append((offset, offset + size))
        if name := _PARTITIONS.get((kind, subtype)):
            if name in capacities or offset != FLASH_OFFSETS[name]:
                raise ValueError(f"Invalid partition for {name} in partitions.bin.")
            capacities[name] = size

    end = FLASH_OFFSETS["partitions.bin"] + SECTOR_SIZE
    for start, stop in sorted(regions):
        if start < end or stop > FLASH_SIZE:
            raise ValueError(
                "Overlapping or out-of-bounds partition in partitions.bin."
            )
        end = stop
    if capacities.keys() != FLASH_OFFSETS.keys():
        raise ValueError("Missing required partition in partitions.bin.")
    if capacities["littlefs.bin"] != FLASH_SIZE - FLASH_OFFSETS["littlefs.bin"]:
        raise ValueError("Invalid LittleFS partition size in partitions.bin.")
    return capacities


def validate_images(images: Mapping[str, bytes]) -> None:
    capacities = image_capacities(images["partitions.bin"])
    for name, data in images.items():
        image = name.rsplit("/", 1)[-1]
        limit = capacities[image]
        if not 0 < len(data) <= limit or (
            image == "littlefs.bin" and len(data) != limit
        ):
            raise ValueError(f"{name} does not fit its {limit}-byte flash region.")
