"""Paw board identities and the image format accepted by the host."""

import hashlib
import re
import struct
from collections.abc import Mapping

MKS = "mks-dlc32"
PCW = "pcw-mc-01"
BOARD_NAMES = {MKS: "MKS-DLC32 V2.1", PCW: "PCW-MC-01 v1.0"}
BOARD_USB_IDS = {MKS: (0x1A86, 0x7523), PCW: (0x10C4, 0xEA60)}
USB_BOARDS = {usb_id: board for board, usb_id in BOARD_USB_IDS.items()}

FLASH_OFFSETS = {
    "bootloader.bin": 0x1000,
    "partitions.bin": 0x8000,
    "firmware.bin": 0x10000,
    "littlefs.bin": 0x3D0000,
}
FLASH_SIZE = 4 * 1024 * 1024
APP_SIZE = FLASH_OFFSETS["littlefs.bin"] - FLASH_OFFSETS["firmware.bin"]
LITTLEFS_SIZE = 128 * 1024
SECTOR_SIZE = 4096
MAX_CONFIG_BYTES = 4096

# The flasher accepts only the tested factory layout, including its checksum
# and padding. Update this pin only when supporting a new partition layout.
PARTITION_SHA256 = "e78d89433effe7232cd80a2ff4eaa2df9916379c38e18052185ba33f686d2361"


def validate_profile(config: bytes, board: str) -> None:
    """Check the selected board label before flashing the archive."""
    if len(config) > MAX_CONFIG_BYTES:
        raise ValueError(
            f"{board}/config.yaml exceeds Paw's {MAX_CONFIG_BYTES}-byte limit."
        )
    labels = [
        line
        for line in config.decode().replace("\r\n", "\n").split("\n")
        if line.partition(":")[0].rstrip().lower() in {"board", "'board'", '"board"'}
    ]
    if labels != [f"board: {BOARD_NAMES[board]}"]:
        raise ValueError(f"The {board} profile does not match {BOARD_NAMES[board]}.")


def validate_filesystem(image: bytes, config: bytes, board: str) -> None:
    """Read what Paw will boot. A sidecar and a valid checksum can still be paired wrong."""
    from littlefs import LittleFS, LittleFSError, UserContext

    # The default constructor reformats a failed mount. Never repair a bundle.
    fs = LittleFS(
        context=UserContext(buffer=bytearray(image)),
        block_size=SECTOR_SIZE,
        block_count=LITTLEFS_SIZE // SECTOR_SIZE,
        mount=False,
    )
    try:
        fs.mount()
        try:
            with fs.open("/config.yaml", "rb") as file:
                installed = file.read(MAX_CONFIG_BYTES + 1)
        finally:
            fs.unmount()
    except (LittleFSError, OSError) as error:
        raise ValueError(
            f"Cannot read /config.yaml in {board}/littlefs.bin."
        ) from error
    if installed != config:
        raise ValueError(f"{board}/littlefs.bin does not match {board}/config.yaml.")


def is_paw_version(version: str) -> bool:
    """Check the Paw identity shared by firmware bundles and serial replies."""
    return (
        re.fullmatch(
            r"Paw (?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*)){2}"
            r"(?:-[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?"
            r"(?:\+[0-9A-Za-z-]+(?:\.[0-9A-Za-z-]+)*)?",
            version,
        )
        is not None
    )


def validate_images(images: Mapping[str, bytes]) -> str:
    """Require the Paw layout and read the version from the app being flashed."""
    if hashlib.sha256(images["partitions.bin"]).hexdigest() != PARTITION_SHA256:
        raise ValueError("partitions.bin does not match the Paw flash layout.")
    for name, data in images.items():
        if name.endswith("/littlefs.bin") and len(data) != LITTLEFS_SIZE:
            raise ValueError(f"{name} does not fit its {LITTLEFS_SIZE}-byte partition.")
    boot_size = FLASH_OFFSETS["partitions.bin"] - FLASH_OFFSETS["bootloader.bin"]
    if not 0 < len(images["bootloader.bin"]) <= boot_size:
        raise ValueError("bootloader.bin does not fit before the partition table.")
    app = images["firmware.bin"]
    if not 0 < len(app) <= APP_SIZE:
        raise ValueError("firmware.bin does not fit the application partition.")

    # esp_app_desc_t starts after the image header and first segment header.
    # Its magic, version and project name are at offsets 0, 16 and 48.
    if len(app) < 0x70 or app[0] != 0xE9 or app[12:14] != b"\0\0":
        raise ValueError("Invalid ESP32 image or app descriptor in firmware.bin.")
    magic, version_raw, project_raw = struct.unpack_from("<I12x32s32s", app, 0x20)
    if magic != 0xABCD5432:
        raise ValueError("Missing ESP32 app descriptor in firmware.bin.")
    project = project_raw.partition(b"\0")[0]
    version = f"Paw {version_raw.partition(b'\0')[0].decode()}"
    if project != b"paw" or not is_paw_version(version):
        raise ValueError("Expected a versioned Paw application in firmware.bin.")
    return version
