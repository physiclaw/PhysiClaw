"""ESP32 partition fixtures for firmware builds and CLI previews."""

import hashlib
import struct
from functools import partial

LITTLEFS_SIZE = 128 * 1024


def partition(
    ptype=1, subtype=0x82, offset=0x3D0000, size=LITTLEFS_SIZE, label=b"data"
):
    return struct.pack("<HBBII16sI", 0x50AA, ptype, subtype, offset, size, label, 0)


COREDUMP = partition(1, 3, 0x3F0000, 0x10000, b"coredump")


def extra_partitions(count):
    """Fill unused sectors after a 4 KiB app slot for table capacity tests."""
    return b"".join(
        partition(1, 0x40, 0x11000 + i * 4096, 4096, f"extra{i}".encode())
        for i in range(count)
    )


def checksummed_table(records, *, after_md5=b""):
    digest = hashlib.md5(records, usedforsecurity=False).digest()
    checksum = b"\xeb\xeb" + b"\xff" * 14 + digest
    return (records + checksum + after_md5).ljust(0xC00, b"\xff")


def flash_table(
    *,
    app_offset=0x10000,
    app_size=0x1E0000,
    fs_size=LITTLEFS_SIZE,
    fs_label=b"spiffs",
    coredump=COREDUMP,
):
    return b"".join(
        [
            partition(1, 2, 0x9000, 0x5000, b"nvs"),
            partition(1, 0, 0xE000, 0x2000, b"otadata"),
            partition(0, 0x10, app_offset, app_size, b"app0"),
            partition(0, 0x11, 0x1F0000, 0x1E0000, b"app1"),
            partition(size=fs_size, label=fs_label),
            coredump,
        ]
    )


upstream_table = partial(flash_table, fs_size=0x30000, coredump=b"")
