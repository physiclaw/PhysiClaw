"""Exercise the Paw builder without an Xtensa compiler or network access."""

import hashlib
import io
import json
import struct
import subprocess
import urllib.request
import zipfile
from types import SimpleNamespace

import pytest
from littlefs import LittleFS

from firmware.esp32 import bundle
from physiclaw.cli.flash import _read_bundle
from physiclaw.common.firmware import (
    APP_SIZE,
    BOARD_NAMES,
    FLASH_OFFSETS,
    FLASH_SIZE,
    LITTLEFS_SIZE,
    MAX_CONFIG_BYTES,
    MKS,
    PCW,
    SECTOR_SIZE,
    validate_filesystem,
    validate_images,
    validate_profile,
)
from tests.flash_helpers import paw_image


def test_builder_and_flash_cli_agree_on_the_bundle_format():
    assert bundle.BOARD_NAMES == BOARD_NAMES
    assert bundle.FLASH_OFFSETS == FLASH_OFFSETS
    assert bundle.FLASH_SIZE == FLASH_SIZE
    assert bundle.APP_SIZE == APP_SIZE
    assert bundle.LITTLEFS_SIZE == LITTLEFS_SIZE
    assert bundle.SECTOR_SIZE == SECTOR_SIZE
    assert bundle.MAX_CONFIG_BYTES == MAX_CONFIG_BYTES


def test_partition_table_covers_one_application_and_preserves_the_dump_region():
    table = bundle.partition_table()
    assert len(table) == 0xC00
    entries = []
    for offset in range(0, len(table), 32):
        record = table[offset : offset + 32]
        if record.startswith(b"\xeb\xeb"):
            assert record[2:16] == b"\xff" * 14
            assert (
                record[16:]
                == hashlib.md5(table[:offset], usedforsecurity=False).digest()
            )
            assert not table[offset + 32 :].rstrip(b"\xff")
            break
        magic, kind, subtype, start, size, name, flags = struct.unpack(
            "<HBBII16sI", record
        )
        assert magic == 0x50AA and flags == 0
        entries.append((kind, subtype, start, size, name.rstrip(b"\0")))
    else:
        pytest.fail("Missing partition table checksum")
    assert entries == [
        (1, 2, 0x9000, 0x6000, b"nvs"),
        (1, 1, 0xF000, 0x1000, b"phy_init"),
        (0, 0, 0x10000, 0x3C0000, b"factory"),
        (1, 0x83, 0x3D0000, 0x20000, b"littlefs"),
        (1, 3, 0x3F0000, 0x10000, b"coredump"),
    ]
    assert entries[-1][2] + entries[-1][3] == FLASH_SIZE


@pytest.mark.parametrize("cached", [None, b"corrupt", b"verified"])
def test_bootloader_reuses_only_verified_input(mocker, tmp_path, cached):
    target = tmp_path / "target"
    target.mkdir()
    mocker.patch.object(bundle, "TARGET", target)
    mocker.patch.object(bundle, "BOOT_SHA256", hashlib.sha256(b"verified").hexdigest())
    fetch = mocker.patch.object(
        urllib.request, "urlopen", return_value=io.BytesIO(b"verified")
    )
    cache = target / "esp32-bootloader.bin"
    if cached is not None:
        cache.write_bytes(cached)
    assert bundle.bootloader() == b"verified"
    assert bundle.bootloader() == b"verified"
    assert cache.read_bytes() == b"verified"
    assert fetch.call_count == int(cached != b"verified")


def test_wrong_bootloader_is_never_used_or_cached(mocker, tmp_path):
    target = tmp_path / "target"
    target.mkdir()
    mocker.patch.object(bundle, "TARGET", target)
    mocker.patch.object(
        urllib.request, "urlopen", return_value=io.BytesIO(b"wrong chip")
    )
    with pytest.raises(ValueError, match="SHA-256"):
        bundle.bootloader()
    assert not list(target.iterdir())


def test_filesystem_is_closed_read_back_and_unmounted(mocker):
    opened = mocker.spy(LittleFS, "open")
    unmount = mocker.spy(LittleFS, "unmount")
    config = bundle.read_config(PCW)
    image = bundle.build_littlefs(config)
    assert [call.args[1:] for call in opened.call_args_list] == [
        ("/config.yaml", "wb"),
        ("/config.yaml", "rb"),
    ]
    unmount.assert_called_once()
    assert len(image) == LITTLEFS_SIZE
    validate_filesystem(image, config, PCW)


@pytest.fixture
def build(mocker, tmp_path):
    version = bundle.package_version()
    output = tmp_path / "target" / "paw.zip"
    output.parent.mkdir()
    output.write_bytes(b"previous bundle")
    mocker.patch.object(bundle, "OUTPUT", output)
    mocker.patch.object(bundle, "build_app", return_value=tmp_path / "paw")
    mocker.patch.object(bundle, "build_simulator", return_value=tmp_path / "simulator")
    files = {
        "bootloader.bin": b"boot",
        "partitions.bin": bundle.partition_table(),
        "firmware.bin": paw_image(version.encode()),
    }
    mocker.patch.object(bundle, "flash_images", side_effect=lambda elf: files.copy())
    check = mocker.patch.object(subprocess, "run")
    return SimpleNamespace(files=files, check=check, version=version, out=output)


def test_builder_verifies_both_profiles_and_cli_reads_the_same_bytes(build):
    bundle.build()
    first = build.out.read_bytes()
    assert build.check.call_count == len(BOARD_NAMES)
    with zipfile.ZipFile(build.out) as archive:
        checksums = json.loads(archive.read("checksums.json"))
        assert sorted(archive.namelist()) == sorted([*checksums, "checksums.json"])
        assert set(checksums) == {
            "bootloader.bin",
            "partitions.bin",
            "firmware.bin",
            "mks-dlc32/config.yaml",
            "mks-dlc32/littlefs.bin",
            "pcw-mc-01/config.yaml",
            "pcw-mc-01/littlefs.bin",
        }
        for name, digest in checksums.items():
            assert hashlib.sha256(archive.read(name)).hexdigest() == digest
        for board, call in zip(BOARD_NAMES, build.check.call_args_list, strict=True):
            plan, version = _read_bundle(archive, board)
            assert version == f"Paw {build.version}"
            assert [addr for addr, _, _ in plan] == [
                "0x1000",
                "0x8000",
                "0x10000",
                "0x3d0000",
            ]
            _, name, image = plan[-1]
            assert name == f"{board}/littlefs.bin"
            assert call.args[0][1:] == [bundle.config_path(board), "--check-image"]
            assert call.kwargs == {"input": image, "check": True}
            assert archive.read(f"{board}/config.yaml") == bundle.read_config(board)
    bundle.build()
    assert build.out.read_bytes() == first


@pytest.mark.parametrize(
    "failure", ["readback", "format", "simulator", "version", "archive"]
)
def test_build_never_replaces_the_previous_bundle_on_failure(build, mocker, failure):
    if failure == "readback":
        mocker.patch.object(
            LittleFS, "open", side_effect=[io.BytesIO(), io.BytesIO(b"wrong board")]
        )
    elif failure == "format":
        mocker.patch.object(bundle, "build_littlefs", return_value=b"short image")
    elif failure == "simulator":
        build.check.side_effect = [None, subprocess.CalledProcessError(1, "simulator")]
    elif failure == "version":
        build.files["firmware.bin"] = paw_image(b"0.0.1")
    elif failure == "archive":
        mocker.patch.object(zipfile.ZipFile, "writestr", side_effect=OSError("full"))
    with pytest.raises((ValueError, subprocess.CalledProcessError, OSError)):
        bundle.build()
    assert build.out.read_bytes() == b"previous bundle"
    assert list(build.out.parent.iterdir()) == [build.out]


def test_exactly_full_application_slot_is_valid(build):
    build.files["firmware.bin"] = build.files["firmware.bin"].ljust(APP_SIZE, b"\0")
    assert validate_images(build.files) == f"Paw {build.version}"
    build.files["firmware.bin"] += b"x"
    with pytest.raises(ValueError, match="firmware.bin"):
        validate_images(build.files)


@pytest.mark.parametrize(
    "text",
    [
        "# board: {label}",
        "nested:\n  board: {label}",
        "board: {label}\nBoard: {label}",
        "board: {label}\nboard : Other",
        "board: {label}\n'board': Other",
        'board: {label}\n"board" : Other',
        "# comment\u2028board: {label}",
        "board: {label} extra",
    ],
)
def test_profile_needs_one_matching_top_level_label(mocker, tmp_path, text):
    path = tmp_path / "config.yaml"
    config = text.format(label=BOARD_NAMES[MKS]).encode()
    path.write_bytes(config)
    mocker.patch.object(bundle, "config_path", return_value=path)
    with pytest.raises(ValueError, match="does not match"):
        bundle.read_config(MKS)
    with pytest.raises(ValueError, match="does not match"):
        validate_profile(config, MKS)


def test_builder_and_flasher_limit_profiles_by_utf8_bytes(mocker, tmp_path):
    path = tmp_path / "config.yaml"
    mocker.patch.object(bundle, "config_path", return_value=path)
    config = f"board: {BOARD_NAMES[MKS]}\n# 电机".encode().ljust(MAX_CONFIG_BYTES)
    path.write_bytes(config)
    assert bundle.read_config(MKS) == config
    validate_profile(config, MKS)

    path.write_bytes(config + b"x")
    with pytest.raises(ValueError, match="4096-byte limit"):
        bundle.read_config(MKS)
    with pytest.raises(ValueError, match="4096-byte limit"):
        validate_profile(config + b"x", MKS)


def test_crlf_checkouts_produce_identical_config_images(mocker, tmp_path):
    config = bundle.read_config(MKS)
    path = tmp_path / "config.yaml"
    path.write_bytes(config.replace(b"\n", b"\r\n"))
    mocker.patch.object(bundle, "config_path", return_value=path)
    assert bundle.read_config(MKS) == config
