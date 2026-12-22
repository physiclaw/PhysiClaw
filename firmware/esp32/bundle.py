# /// script
# requires-python = ">=3.12"
# dependencies = ["esptool>=4,<5", "littlefs-python>=0.18,<0.19"]
# ///
"""Build Paw and package both machine profiles for physiclaw flash."""

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import tomllib
import urllib.request
import zipfile
from collections.abc import Mapping
from pathlib import Path

ROOT = Path(__file__).resolve().parent
CHIP_TARGET = "xtensa-esp32-none-elf"
TARGET = ROOT / "target"
OUTPUT = TARGET / "paw.zip"

# ESP-IDF second-stage bootloader shipped by espflash 4.3.0 for classic ESP32.
BOOT_URL = (
    "https://raw.githubusercontent.com/esp-rs/espflash/"
    "117be8448ca9b55bfaefc45383158f7c4162446e/"
    "espflash/resources/bootloaders/esp32-bootloader.bin"
)
BOOT_SHA256 = "97a0ffc6b6de82286366a54b523e57c718e506eea96c78de5a395d4e01487d7b"

MKS = "mks-dlc32"
PCW = "pcw-mc-01"
BOARD_NAMES = {MKS: "MKS-DLC32 V2.1", PCW: "PCW-MC-01 v1.0"}

FLASH_OFFSETS = {
    "bootloader.bin": 0x1000,
    "partitions.bin": 0x8000,
    "firmware.bin": 0x10000,
    "littlefs.bin": 0x3D0000,
}
FLASH_SIZE = 4 * 1024 * 1024
SECTOR_SIZE = 4096
MAX_CONFIG_BYTES = 4096
COREDUMP_SIZE = 64 * 1024
COREDUMP_OFFSET = FLASH_SIZE - COREDUMP_SIZE
APP_SIZE = FLASH_OFFSETS["littlefs.bin"] - FLASH_OFFSETS["firmware.bin"]
LITTLEFS_SIZE = COREDUMP_OFFSET - FLASH_OFFSETS["littlefs.bin"]


def package_version() -> str:
    with (ROOT / "Cargo.toml").open("rb") as manifest:
        return str(tomllib.load(manifest)["package"]["version"])


def partition_table() -> bytes:
    """Build a single factory app layout. No OTA selection data is needed."""
    entries = [
        (1, 2, 0x9000, 0x6000, b"nvs"),
        (1, 1, 0xF000, 0x1000, b"phy_init"),
        (0, 0, FLASH_OFFSETS["firmware.bin"], APP_SIZE, b"factory"),
        (1, 0x83, FLASH_OFFSETS["littlefs.bin"], LITTLEFS_SIZE, b"littlefs"),
        (1, 3, COREDUMP_OFFSET, COREDUMP_SIZE, b"coredump"),
    ]
    records = b"".join(
        struct.pack("<HBBII16sI", 0x50AA, *entry, 0) for entry in entries
    )
    digest = hashlib.md5(records, usedforsecurity=False).digest()
    return (records + b"\xeb\xeb" + b"\xff" * 14 + digest).ljust(0xC00, b"\xff")


def config_path(board: str) -> Path:
    return ROOT.parent / "config" / f"{board}.yaml"


def read_config(board: str) -> bytes:
    # Normalize checkout line endings in both the ZIP and LittleFS.
    config = config_path(board).read_text(encoding="utf-8")
    data = config.encode()
    if len(data) > MAX_CONFIG_BYTES:
        raise ValueError(
            f"{board}/config.yaml exceeds Paw's {MAX_CONFIG_BYTES}-byte limit."
        )
    labels = [
        line
        for line in config.split("\n")
        if line.partition(":")[0].rstrip().lower() in {"board", "'board'", '"board"'}
    ]
    if labels != [f"board: {BOARD_NAMES[board]}"]:
        raise ValueError(f"The {board} profile does not match {BOARD_NAMES[board]}.")
    return data


def build_littlefs(config: bytes) -> bytes:
    from littlefs import LittleFS

    fs = LittleFS(block_size=SECTOR_SIZE, block_count=LITTLEFS_SIZE // SECTOR_SIZE)
    with fs.open("/config.yaml", "wb") as f:
        f.write(config)
    with fs.open("/config.yaml", "rb") as f:
        stored = f.read()
    fs.unmount()
    if stored != config:
        raise ValueError("LittleFS /config.yaml does not match the source profile.")
    return bytes(fs.context.buffer)


def build_simulator() -> Path:
    subprocess.run(
        ["cargo", "build", "--locked", "--bin", "simulator", "--target-dir", TARGET],
        cwd=ROOT,
        check=True,
    )
    return (
        TARGET / "debug" / ("simulator.exe" if sys.platform == "win32" else "simulator")
    )


def build_app() -> Path:
    # Other Xtensa compilers can reorder reset assembly and prevent startup.
    toolchain = "+esp-1.98"
    compiler = subprocess.check_output(["rustc", toolchain, "-V"], text=True).strip()
    if not compiler.endswith("(1.98.1.0)"):
        sys.exit("Expected Xtensa Rust 1.98.1.0. See firmware/esp32/README.md")
    subprocess.run(
        [
            "cargo",
            toolchain,
            "build",
            "--locked",
            "--release",
            "--bin",
            "paw",
            "--features",
            "esp32",
            "--target",
            CHIP_TARGET,
            "-Zbuild-std=core,alloc",
            "--target-dir",
            TARGET,
        ],
        cwd=ROOT,
        check=True,
    )
    return TARGET / CHIP_TARGET / "release" / "paw"


def bootloader() -> bytes:
    """Cache only verified bytes. A bad download cannot replace a good file."""
    cache = TARGET / "esp32-bootloader.bin"
    if cache.is_file() and not cache.is_symlink():
        data = cache.read_bytes()
        if hashlib.sha256(data).hexdigest() == BOOT_SHA256:
            return data
    with urllib.request.urlopen(BOOT_URL, timeout=30) as response:
        data = bytes(response.read(0x8000))
    if hashlib.sha256(data).hexdigest() != BOOT_SHA256:
        raise ValueError("ESP32 bootloader failed its SHA-256 check.")
    with tempfile.TemporaryDirectory(dir=TARGET) as tmp:
        pending = Path(tmp) / cache.name
        pending.write_bytes(data)
        pending.replace(cache)
    return data


def flash_images(elf: Path) -> dict[str, bytes]:
    """Set matching flash parameters and refresh the ESP32 image digests."""
    tool = [sys.executable, "-m", "esptool", "--chip", "esp32"]
    params = ["--flash_mode", "dio", "--flash_freq", "80m", "--flash_size", "4MB"]
    offset = hex(FLASH_OFFSETS["bootloader.bin"])
    with tempfile.TemporaryDirectory(dir=TARGET) as work:
        source = Path(work) / "boot.bin"
        source.write_bytes(bootloader())
        boot = Path(work) / "bootloader.bin"
        app = Path(work) / "firmware.bin"
        subprocess.run(
            [
                *tool,
                "merge_bin",
                *params,
                "--target-offset",
                offset,
                "-o",
                boot,
                offset,
                source,
            ],
            check=True,
        )
        subprocess.run([*tool, "elf2image", *params, "-o", app, elf], check=True)
        return {
            boot.name: boot.read_bytes(),
            "partitions.bin": partition_table(),
            app.name: app.read_bytes(),
        }


def check_build(images: Mapping[str, bytes], version: str) -> None:
    """Check the generated images against the build inputs before publishing."""
    if images["partitions.bin"] != partition_table():
        raise ValueError("Unexpected partition table.")
    boot_size = FLASH_OFFSETS["partitions.bin"] - FLASH_OFFSETS["bootloader.bin"]
    if not 0 < len(images["bootloader.bin"]) <= boot_size:
        raise ValueError("bootloader.bin does not fit before the partition table.")
    for board in BOARD_NAMES:
        if len(images[f"{board}/littlefs.bin"]) != LITTLEFS_SIZE:
            raise ValueError(f"{board}/littlefs.bin has the wrong size.")
    app = images["firmware.bin"]
    if not 0x70 <= len(app) <= APP_SIZE or app[0] != 0xE9 or app[12:14] != b"\0\0":
        raise ValueError("Invalid ESP32 image in firmware.bin.")
    # esp_app_desc_t follows the image and first segment headers.
    magic, build, project = struct.unpack_from("<I12x32s32s", app, 0x20)
    if magic != 0xABCD5432 or project.partition(b"\0")[0] != b"paw":
        raise ValueError("Expected a Paw application in firmware.bin.")
    if build.partition(b"\0")[0] != version.encode():
        raise ValueError("Firmware version does not match Cargo.toml.")


def write_bundle(files: Mapping[str, bytes], out: Path) -> None:
    """Replace the previous ZIP only after the full deterministic archive closes."""
    checksums = {name: hashlib.sha256(data).hexdigest() for name, data in files.items()}
    manifest = json.dumps(checksums, indent=2, sort_keys=True).encode() + b"\n"
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        pending = Path(tmp) / out.name
        with zipfile.ZipFile(pending, "w") as zf:
            for name, data in sorted({**files, "checksums.json": manifest}.items()):
                info = zipfile.ZipInfo(name)
                info.create_system = 3
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                zf.writestr(info, data)
        pending.replace(out)


def build() -> None:
    configs = {board: read_config(board) for board in BOARD_NAMES}
    files = flash_images(build_app())
    simulator = build_simulator()
    for board, config in configs.items():
        image = build_littlefs(config)
        # The same Rust reader runs on the chip at boot.
        subprocess.run(
            [simulator, config_path(board), "--check-image"], input=image, check=True
        )
        files[f"{board}/littlefs.bin"] = image
        files[f"{board}/config.yaml"] = config

    version = package_version()
    check_build(files, version)
    write_bundle(files, OUTPUT)
    print(f"Paw {version} built at {OUTPUT}")
    print(f"SHA-256 {hashlib.sha256(OUTPUT.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    try:
        build()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Paw build failed: {error}")
