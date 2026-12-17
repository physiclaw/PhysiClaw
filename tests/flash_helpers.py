"""ESP32 partition fixtures for firmware builds and CLI previews."""

import struct


def partition(ptype=1, subtype=0x82, offset=0x3D0000, size=0x30000):
    return struct.pack("<HBBII16sI", 0x50AA, ptype, subtype, offset, size, b"data", 0)


def flash_table(app_offset=0x10000, app_size=0x1E0000, fs_size=0x30000):
    return b"".join(
        [
            partition(1, 2, 0x9000, 0x5000),
            partition(1, 0, 0xE000, 0x2000),
            partition(0, 0x10, app_offset, app_size),
            partition(0, 0x11, 0x1F0000, 0x1E0000),
            partition(size=fs_size),
        ]
    )
