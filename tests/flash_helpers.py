"""ESP32 application fixture for firmware builds and CLI previews."""

import struct


def paw_image(version: bytes = b"9.9.9", project: bytes = b"paw") -> bytes:
    """Place the descriptor magic, version and project after the 32-byte headers."""
    return struct.pack("<B31xI12x32s32s", 0xE9, 0xABCD5432, version, project)
