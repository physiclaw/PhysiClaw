"""Public boundaries of the standalone firmware bundle builder."""

# ZIP timestamps have two-second resolution, so seconds 0 and 1
# encode identically.

import hashlib
import io
import json
import shutil
import subprocess
import sys
import zipfile
from email.message import Message
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from firmware import firmware
from physiclaw.cli.flash import _prepare_bundle
from tests.flash_helpers import (
    COREDUMP,
    LITTLEFS_SIZE,
    checksummed_table,
    extra_partitions,
    flash_table,
    partition,
    upstream_table,
)
from tests.symlink_helpers import symlink_to
from tests.terminal_fakes import Console
from tests.timing_helpers import PROCESS_TIMEOUT

FILESYSTEM_IMAGE = b"filesystem".ljust(LITTLEFS_SIZE, b"\xff")


@pytest.fixture
def bundle(mocker, tmp_path):
    output = tmp_path / "firmware/output"
    mocker.patch.object(firmware, "OUTPUT_DIR", output)
    mocker.patch.object(firmware, "CACHE_DIR", output / ".cache")
    mocker.patch.object(firmware, "DEFAULT_OUTPUT", output / firmware.BUNDLE_NAME)
    mocker.patch("firmware.firmware.time.sleep")
    return firmware


@pytest.fixture
def builder_script(bundle):
    """Copy just the standalone builder and board profiles."""
    directory = bundle.OUTPUT_DIR.parent
    directory.mkdir(parents=True)
    script = directory / "firmware.py"
    shutil.copyfile(bundle.__file__, script)
    for board in bundle.BOARD_NAMES:
        (directory / board).mkdir()
        shutil.copyfile(bundle.config_path(board), directory / board / "config.yaml")
    return script


def _release_zip(table=None, tag="v-test"):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr(f"fluidnc-{tag}-posix/wifi/bootloader.bin", b"boot")
        archive.writestr(
            f"fluidnc-{tag}-posix/wifi/partitions.bin",
            upstream_table() if table is None else table,
        )
        archive.writestr(f"fluidnc-{tag}-posix/common/boot_app0.bin", b"app0")
    return data.getvalue()


@pytest.fixture
def compilers(mocker):
    def convert(args):
        Path(args[args.index("-o") + 1]).write_bytes(
            b"firmware:" + Path(args[-1]).read_bytes()
        )

    elf = mocker.Mock(side_effect=convert)
    stream = mocker.MagicMock()
    stream.__enter__.return_value = stream
    stream.read.side_effect = lambda: stream.write.call_args.args[0]
    fs = SimpleNamespace(
        open=mocker.Mock(return_value=stream),
        unmount=mocker.Mock(),
        context=SimpleNamespace(),
    )

    def store_config(data):
        fs.context.buffer = data.ljust(LITTLEFS_SIZE, b"\xff")

    stream.write.side_effect = store_config
    littlefs = mocker.Mock(return_value=fs)
    mocker.patch.dict(
        sys.modules,
        {
            "esptool": SimpleNamespace(main=elf),
            "littlefs": SimpleNamespace(LittleFS=littlefs),
        },
    )
    return SimpleNamespace(elf=elf, littlefs=littlefs, fs=fs, stream=stream)


class Response(io.BytesIO):
    def __init__(self, body, status=200, **headers):
        super().__init__(body)
        self.status = status
        self.headers = {"Content-Length": str(len(body)), **headers}


def _metadata(bundle, release, elf=b"ELF", tag="v-test"):
    assets = []
    for name, data in [
        (f"fluidnc-{tag}-posix.zip", release),
        ("esp32-noradio-firmware.elf", elf),
    ]:
        assets.append(
            {
                "name": name,
                "size": len(data),
                "digest": f"sha256:{bundle.sha256(data)}",
                "browser_download_url": f"https://github.com/bdring/FluidNC/releases/download/{tag}/{name}",
            }
        )
    return Response(json.dumps({"assets": assets}).encode())


def test_regression_write_bundle_preserves_previous_file_on_failure(bundle, tmp_path):
    out = tmp_path / "output/bundle.zip"
    out.parent.mkdir()
    previous = b"previous complete bundle"
    out.write_bytes(previous)

    with pytest.raises(KeyError, match="partitions.bin"):
        bundle.write_bundle({"bootloader.bin": b"new"}, out)

    assert out.read_bytes() == previous
    assert list(out.parent.iterdir()) == [out]


def test_sha256_matches_known_digest(bundle):
    data = b"abc"

    result = bundle.sha256(data)

    assert result == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


@pytest.mark.parametrize("cached", [None, b"", b"stale", b"valid"])
def test_fetch_reuses_only_checksum_verified_cache(bundle, tmp_path, mocker, cached):
    dest = tmp_path / "release.zip"
    if cached is not None:
        dest.write_bytes(cached)
    # Old completion markers must not override the actual checksum.
    (tmp_path / "release.zip.done").touch()
    download = mocker.patch.object(
        bundle.urllib.request, "urlopen", return_value=Response(b"valid")
    )

    reused = bundle.fetch(
        "https://example.invalid/release.zip",
        dest,
        digest=bundle.sha256(b"valid"),
        size=5,
    )

    assert reused is (cached == b"valid")
    assert dest.read_bytes() == b"valid"
    assert download.call_count == (0 if reused else 1)
    if not reused:
        assert download.call_args.args[0].get_header("Range") is None


@pytest.mark.parametrize("old", [b"stale prefix", b"valid"])
def test_fetch_without_upstream_checksum_always_downloads_fresh(
    bundle, tmp_path, mocker, old
):
    dest = tmp_path / "release.zip"
    dest.write_bytes(old)
    download = mocker.patch.object(
        bundle.urllib.request, "urlopen", return_value=Response(b"valid")
    )

    assert bundle.fetch("https://example.invalid/release.zip", dest) is False

    assert dest.read_bytes() == b"valid"
    assert download.call_args.args[0].get_header("Range") is None


@pytest.mark.parametrize("bad", [b"wrong", b"valid but extra bytes"])
def test_fetch_retries_checksum_or_size_mismatch_from_scratch(
    bundle, tmp_path, mocker, bad
):
    dest = tmp_path / "release.zip"
    download = mocker.patch.object(
        bundle.urllib.request,
        "urlopen",
        side_effect=[Response(bad), Response(b"valid")],
    )

    bundle.fetch(
        "https://example.invalid/release.zip",
        dest,
        digest=bundle.sha256(b"valid"),
        size=5,
    )

    assert dest.read_bytes() == b"valid"
    assert download.call_count == 2
    assert all(
        call.args[0].get_header("Range") is None for call in download.call_args_list
    )


def test_fetch_never_accepts_repeated_checksum_mismatch(bundle, tmp_path, mocker):
    dest = tmp_path / "release.zip"
    download = mocker.patch.object(
        bundle.urllib.request,
        "urlopen",
        side_effect=lambda *a, **kw: Response(b"wrong"),
    )

    with pytest.raises(SystemExit, match="download failed"):
        bundle.fetch(
            "https://example.invalid/release.zip", dest, digest=bundle.sha256(b"valid")
        )

    assert not dest.exists()
    assert download.call_count == 8


@pytest.mark.parametrize("size", [1, 131073])
def test_fetch_reads_entire_response(bundle, tmp_path, mocker, size):
    body = b"x" * size
    dest = tmp_path / "release.zip"
    mocker.patch.object(bundle.urllib.request, "urlopen", return_value=Response(body))

    bundle.fetch(
        "https://example.invalid/release.zip", dest, digest=bundle.sha256(body)
    )

    assert dest.read_bytes() == body


@pytest.mark.parametrize("range_status", [200, 206])
def test_fetch_resumes_only_current_download_and_handles_ignored_range(
    bundle, tmp_path, mocker, range_status
):
    dest = tmp_path / "release.zip"
    dest.write_bytes(b"previous run must be discarded")
    response = (
        Response(b"de", status=206, **{"Content-Range": "bytes 3-4/5"})
        if range_status == 206
        else Response(b"abcde")
    )
    download = mocker.patch.object(
        bundle.urllib.request,
        "urlopen",
        side_effect=[Response(b"abc", **{"Content-Length": "5"}), response],
    )

    bundle.fetch(
        "https://example.invalid/release.zip", dest, digest=bundle.sha256(b"abcde")
    )

    assert dest.read_bytes() == b"abcde"
    assert download.call_args_list[0].args[0].get_header("Range") is None
    assert download.call_args_list[1].args[0].get_header("Range") == "bytes=3-"


def test_fetch_multiple_partial_ranges_continue_to_total_size(bundle, tmp_path, mocker):
    dest = tmp_path / "release.zip"
    download = mocker.patch.object(
        bundle.urllib.request,
        "urlopen",
        side_effect=[
            Response(b"a", **{"Content-Length": "5"}),
            Response(b"bc", status=206, **{"Content-Range": "bytes 1-2/5"}),
            Response(b"de", status=206, **{"Content-Range": "bytes 3-4/5"}),
        ],
    )

    bundle.fetch("https://example.invalid/release.zip", dest)

    assert dest.read_bytes() == b"abcde"
    assert [call.args[0].get_header("Range") for call in download.call_args_list] == [
        None,
        "bytes=1-",
        "bytes=3-",
    ]


def test_fetch_rejected_range_restarts_and_closes_error(bundle, tmp_path, mocker):
    dest = tmp_path / "release.zip"
    body = io.BytesIO(b"range unavailable")
    error = HTTPError(
        "https://example.invalid/release.zip", 416, "range", Message(), body
    )
    download = mocker.patch.object(
        bundle.urllib.request,
        "urlopen",
        side_effect=[
            Response(b"a", **{"Content-Length": "3"}),
            error,
            Response(b"new"),
        ],
    )

    bundle.fetch("https://example.invalid/release.zip", dest)

    assert dest.read_bytes() == b"new" and body.closed
    assert download.call_args_list[-1].args[0].get_header("Range") is None


@pytest.mark.parametrize(
    "status,headers",
    [
        (200, {"Content-Length": "bad"}),
        (200, {"Content-Length": "0"}),
        (200, {"Content-Length": "-1"}),
        (204, {}),
        (206, {}),
        (206, {"Content-Range": "not a range"}),
        (206, {"Content-Range": "bytes 0-0/2"}),
        (206, {"Content-Range": "bytes 1-3/3", "Content-Length": "3"}),
        (206, {"Content-Range": "bytes 1-0/3"}),
        (206, {"Content-Range": "bytes 1-2/3"}),
    ],
)
def test_download_invalid_headers_never_append(
    bundle, tmp_path, mocker, status, headers
):
    dest = tmp_path / "release.zip"
    dest.write_bytes(b"a")
    mocker.patch.object(
        bundle.urllib.request,
        "urlopen",
        return_value=Response(b"b", status=status, **headers),
    )

    with pytest.raises(ValueError, match="download|Content-|invalid literal"):
        bundle._download_once("https://example.invalid/release.zip", dest)

    assert dest.read_bytes() == b"a"


def test_fetch_oversized_range_requires_valid_retry(bundle, tmp_path, mocker):
    dest = tmp_path / "release.zip"
    oversized = Response(b"bc", status=206, **{"Content-Range": "bytes 1-1/3"})
    oversized.headers.pop("Content-Length")
    download = mocker.patch.object(
        bundle.urllib.request,
        "urlopen",
        side_effect=[
            Response(b"a", **{"Content-Length": "3"}),
            oversized,
            Response(b"abc"),
        ],
    )

    bundle.fetch("https://example.invalid/release.zip", dest)

    assert dest.read_bytes() == b"abc" and download.call_count == 3


@pytest.mark.parametrize("first_body", [b"", b"valid"])
def test_fetch_no_content_length_requires_nonempty_response(
    bundle, tmp_path, mocker, first_body
):
    response = Response(first_body)
    response.headers.clear()
    download = mocker.patch.object(
        bundle.urllib.request, "urlopen", side_effect=[response, Response(b"valid")]
    )
    dest = tmp_path / "release.zip"

    bundle.fetch("https://example.invalid/release.zip", dest)

    assert dest.read_bytes() == b"valid"
    assert download.call_count == (1 if first_body else 2)


def test_fetch_missing_asset_fails_immediately(bundle, tmp_path, mocker):
    dest = tmp_path / "release.zip"
    body = io.BytesIO(b"not found")
    error = HTTPError(
        "https://example.invalid/release.zip", 404, "missing", Message(), body
    )
    download = mocker.patch.object(bundle.urllib.request, "urlopen", side_effect=error)

    with pytest.raises(SystemExit, match="not found.*404") as failure:
        bundle.fetch("https://example.invalid/release.zip", dest)

    assert "https://example.invalid/release.zip" in str(failure.value)
    assert "Check --tag" in str(failure.value)
    download.assert_called_once()
    bundle.time.sleep.assert_not_called()
    assert body.closed and not dest.exists()


@pytest.mark.parametrize("status", [429, 500, 503])
def test_fetch_temporary_http_failure_retries(bundle, tmp_path, mocker, status):
    dest = tmp_path / "release.zip"
    body = io.BytesIO(b"temporarily unavailable")
    error = HTTPError(
        "https://example.invalid/release.zip", status, "retry", Message(), body
    )
    download = mocker.patch.object(
        bundle.urllib.request, "urlopen", side_effect=[error, Response(b"complete")]
    )

    bundle.fetch("https://example.invalid/release.zip", dest)

    assert download.call_count == 2
    bundle.time.sleep.assert_called_once_with(2)
    assert body.closed and dest.read_bytes() == b"complete"


@pytest.mark.parametrize("missing_asset", ["posix", "elf"])
@pytest.mark.parametrize("managed_output", [True, False])
def test_main_missing_release_asset_cleans_only_managed_output(
    bundle,
    compilers,
    tmp_path,
    mocker,
    capsys,
    missing_asset,
    managed_output,
):
    tag = "v-missing"
    name = (
        f"fluidnc-{tag}-posix.zip"
        if missing_asset == "posix"
        else "esp32-noradio-firmware.elf"
    )
    url = f"https://github.com/bdring/FluidNC/releases/download/{tag}/{name}"
    body = io.BytesIO(b"not found")
    error = HTTPError(url, 404, "Not Found", Message(), body)
    release = _release_zip(tag=tag)
    responses = [_metadata(bundle, release, tag=tag)]
    if missing_asset == "elf":
        responses.append(Response(release))
    download = mocker.patch.object(
        bundle.urllib.request, "urlopen", side_effect=[*responses, error]
    )
    out = bundle.DEFAULT_OUTPUT if managed_output else tmp_path / "fluidnc.zip"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(b"previous complete bundle")

    with pytest.raises(SystemExit, match="not found.*404") as failure:
        bundle.main(["--tag", tag, "--out", str(out)])

    assert url in str(failure.value)
    assert "https://github.com/bdring/FluidNC/releases" in str(failure.value)
    assert download.call_count == len(responses) + 1
    assert body.closed
    bundle.time.sleep.assert_not_called()
    compilers.elf.assert_not_called()
    compilers.littlefs.assert_not_called()
    if managed_output:
        assert not out.exists()
        assert list(out.parent.iterdir()) == [bundle.CACHE_DIR]
    else:
        assert out.read_bytes() == b"previous complete bundle"
    output = capsys.readouterr()
    assert "retry" not in output.err
    assert "10 files" not in output.out


@pytest.mark.parametrize("code", [None, 0])
def test_elf2image_accepts_successful_esptool_exit(
    bundle, compilers, tmp_path, capsys, code
):
    def convert(args):
        print("Creating ESP32 image...")
        raise SystemExit(code)

    compilers.elf.side_effect = convert
    source, out = tmp_path / "app.elf", tmp_path / "firmware.bin"

    bundle.elf2image(source, out)

    compilers.elf.assert_called_once_with(
        [
            "--chip",
            "esp32",
            "elf2image",
            "--flash_mode",
            "dio",
            "--flash_freq",
            "80m",
            "--flash_size",
            "4MB",
            "-o",
            str(out),
            str(source),
        ]
    )
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("failure", [SystemExit(2), ValueError("invalid ELF")])
def test_elf2image_preserves_failure_and_diagnostics(
    bundle, compilers, tmp_path, capsys, failure
):
    def convert(args):
        print("ELF section failed validation")
        raise failure

    compilers.elf.side_effect = convert

    with pytest.raises(type(failure)) as error:
        bundle.elf2image(tmp_path / "app.elf", tmp_path / "firmware.bin")

    assert error.value is failure
    output = capsys.readouterr()
    assert output.out == ""
    assert "ELF section failed validation" in output.err
    assert "Image conversion failed" in output.err


def test_build_littlefs_flushes_config_before_returning_image(bundle, compilers):
    config = b"machine: test\n"

    image = bundle.build_littlefs(config, 32)

    compilers.littlefs.assert_called_once_with(block_size=4096, block_count=32)
    assert [call.args for call in compilers.fs.open.call_args_list] == [
        ("/config.yaml", "wb"),
        ("/config.yaml", "rb"),
    ]
    compilers.stream.write.assert_called_once_with(config)
    compilers.fs.unmount.assert_called_once()
    assert image == config.ljust(LITTLEFS_SIZE, b"\xff")


def test_littlefs_readback_must_match_profile(bundle, compilers, local_release):
    posix, elf, out = local_release
    compilers.stream.read.side_effect = None
    compilers.stream.read.return_value = b"other board"

    with pytest.raises(ValueError, match="LittleFS /config.yaml"):
        bundle.build_bundle(tag="v-test", posix_zip=posix, elf=elf, out=out)

    compilers.fs.unmount.assert_called_once()
    assert out.read_bytes() == b"previous bundle"


def test_write_bundle_is_deterministic_and_replaces_complete_archive(bundle, tmp_path):
    files = {name: name.encode() for name in bundle.ORDER}
    out = tmp_path / "output/bundle.zip"
    out.parent.mkdir()
    out.write_bytes(b"previous")

    bundle.write_bundle(files, out)
    first = out.read_bytes()
    bundle.write_bundle(files, out)

    assert out.read_bytes() == first
    with zipfile.ZipFile(out) as archive:
        assert archive.namelist() == [
            "bootloader.bin",
            "partitions.bin",
            "boot_app0.bin",
            "firmware.bin",
            "fluidnc_version.txt",
            "mks-dlc32/littlefs.bin",
            "mks-dlc32/config.yaml",
            "pcw-mc-01/littlefs.bin",
            "pcw-mc-01/config.yaml",
            "checksums.json",
        ]
        for name in bundle.ORDER:
            assert archive.read(name) == files[name]
        assert {entry.date_time for entry in archive.infolist()} == {
            (1980, 1, 1, 0, 0, 0)
        }
        assert {entry.create_system for entry in archive.infolist()} == {3}
        assert {entry.external_attr for entry in archive.infolist()} == {0o644 << 16}
    assert list(out.parent.iterdir()) == [out]


@pytest.mark.parametrize("entry_point", ["cli", "python"])
def test_local_inputs_build_complete_bundle_without_network(
    bundle, compilers, local_release, tmp_path, mocker, monkeypatch, capsys, entry_point
):
    posix, elf, _ = local_release
    out = tmp_path / "output/bundle.zip"
    out.parent.mkdir()
    sibling = out.parent / "unrelated.txt"
    sibling.write_text("keep", encoding="utf-8")
    download = mocker.patch.object(bundle.urllib.request, "urlopen")
    monkeypatch.chdir(tmp_path)
    for board in bundle.BOARD_NAMES:
        (tmp_path / board).mkdir()
        (tmp_path / board / "config.yaml").write_text(
            "unrelated config in working directory", encoding="utf-8"
        )

    if entry_point == "cli":
        bundle.main(
            [
                "--tag",
                "v-test",
                "--posix-zip",
                str(posix),
                "--elf",
                str(elf),
                "--out",
                str(out),
            ]  # fmt: skip
        )
    else:
        bundle.build_bundle(tag="v-test", posix_zip=posix, elf=elf, out=out)

    download.assert_not_called()
    assert sibling.read_text(encoding="utf-8") == "keep"
    compilers.elf.assert_called_once()
    assert compilers.littlefs.call_count == 2
    for call in compilers.littlefs.call_args_list:
        assert call.kwargs == {"block_size": 4096, "block_count": 32}
    output = capsys.readouterr().out
    assert str(Path("output/bundle.zip")) in output and "10 files" in output
    assert bundle.file_sha256(out) in output
    assert len(output.splitlines()) <= 5
    with zipfile.ZipFile(out) as archive:
        files = {name: archive.read(name) for name in archive.namelist()}
        checksums = json.loads(files.pop("checksums.json"))
        expected = {
            "bootloader.bin": b"boot",
            "partitions.bin": checksummed_table(flash_table()),
            "boot_app0.bin": b"app0",
            "firmware.bin": b"firmware:ELF",
            "fluidnc_version.txt": b"v-test\n",
        }
        for board in bundle.BOARD_NAMES:
            config = bundle.config_path(board).read_text(encoding="utf-8").encode()
            expected[f"{board}/config.yaml"] = config
            expected[f"{board}/littlefs.bin"] = config.ljust(LITTLEFS_SIZE, b"\xff")
        assert files == expected
        assert checksums == {
            name: hashlib.sha256(data).hexdigest() for name, data in files.items()
        }

    for board in bundle.BOARD_NAMES:
        images, version = _prepare_bundle(board, out)
        assert version == "v-test"
        assert images[-1][1] == f"{board}/littlefs.bin"
        for address, name, data in images:
            assert int(address, 16) == bundle.FLASH_OFFSETS[Path(name).name]
            assert data == files[name]


@pytest.mark.parametrize("local_input", ["posix_zip", "elf"])
def test_resolve_release_downloads_only_missing_input(
    bundle, tmp_path, mocker, local_input
):
    posix, elf = tmp_path / "local.zip", tmp_path / "local.elf"
    release = _release_zip()
    posix.write_bytes(release)
    elf.write_bytes(b"ELF")
    local_path = posix if local_input == "posix_zip" else elf
    payload = b"ELF" if local_input == "posix_zip" else release
    download = mocker.patch.object(
        bundle.urllib.request,
        "urlopen",
        side_effect=[_metadata(bundle, release), Response(payload)],
    )

    resolved_posix, resolved_elf = bundle.resolve_release_assets(
        "v-test", **{local_input: local_path}
    )

    assert resolved_posix.read_bytes() == release
    assert resolved_elf.read_bytes() == b"ELF"
    if local_input == "posix_zip":
        assert resolved_posix == posix
        missing_name = "esp32-noradio-firmware.elf"
    else:
        assert resolved_elf == elf
        missing_name = "fluidnc-v-test-posix.zip"
    assert download.call_count == 2
    assert download.call_args.args[0].full_url == (
        f"https://github.com/bdring/FluidNC/releases/download/v-test/{missing_name}"
    )


@pytest.mark.parametrize("entry_point", ["python", "cli"])
def test_conversion_failure_cleans_only_cli_managed_output(
    bundle, compilers, tmp_path, entry_point
):
    posix, elf, out = (
        tmp_path / "release.zip",
        tmp_path / "app.elf",
        bundle.DEFAULT_OUTPUT,
    )
    posix.write_bytes(_release_zip())
    elf.write_bytes(b"ELF")
    out.parent.mkdir(parents=True)
    out.write_bytes(b"previous complete bundle")
    compilers.elf.side_effect = SystemExit(2)

    def run_operation():
        if entry_point == "python":
            bundle.build_bundle(tag="v-test", posix_zip=posix, elf=elf, out=out)
        else:
            bundle.main(
                ["--tag", "v-test", "--posix-zip", str(posix), "--elf", str(elf)]
            )

    with pytest.raises(SystemExit) as error:
        run_operation()

    assert error.value.code == 2
    compilers.littlefs.assert_not_called()
    if entry_point == "python":
        assert out.read_bytes() == b"previous complete bundle"
    else:
        assert not out.exists()


@pytest.mark.parametrize("symlink_at_root", [True, False])
def test_main_cleanup_does_not_follow_output_symlinks(
    bundle, compilers, tmp_path, symlink_at_root
):
    posix, elf = tmp_path / "release.zip", tmp_path / "app.elf"
    posix.write_bytes(_release_zip())
    elf.write_bytes(b"ELF")
    external = tmp_path / "external"
    external.mkdir()
    (external / "keep.txt").write_text("keep", encoding="utf-8")
    output_dir = bundle.OUTPUT_DIR
    output_dir.parent.mkdir()
    if symlink_at_root:
        symlink_to(output_dir, external, target_is_directory=True)
    else:
        output_dir.mkdir()
        symlink_to(output_dir / "linked-folder", external, target_is_directory=True)

    bundle.main(["--tag", "v-test", "--posix-zip", str(posix), "--elf", str(elf)])

    assert not output_dir.is_symlink()
    assert set(output_dir.iterdir()) == {bundle.CACHE_DIR, output_dir / "fluidnc.zip"}
    assert list(external.iterdir()) == [external / "keep.txt"]
    assert (external / "keep.txt").read_text(encoding="utf-8") == "keep"


def test_main_aborts_if_managed_output_cannot_be_cleared(bundle, mocker):
    out = bundle.DEFAULT_OUTPUT
    out.parent.mkdir(parents=True)
    out.write_bytes(b"previous bundle")
    (out.parent / "old-build").mkdir()
    mocker.patch.object(bundle.shutil, "rmtree", side_effect=PermissionError("denied"))
    download = mocker.patch.object(bundle.urllib.request, "urlopen")

    with pytest.raises(
        SystemExit, match=r"Could not clear .*firmware[/\\]output: denied"
    ):
        bundle.main([])

    download.assert_not_called()
    assert not (bundle.CACHE_DIR / bundle.DEFAULT_TAG / "release.json").exists()


def test_main_downloads_release_and_uses_default_output(
    bundle, compilers, mocker, monkeypatch
):
    release = _release_zip()
    output_dir = bundle.OUTPUT_DIR
    output_dir.mkdir(parents=True)
    (output_dir / "fluidnc.zip").write_bytes(b"old bundle")
    (output_dir / ".stale").touch()
    (output_dir / "old-build").mkdir()
    (output_dir / "old-build/firmware.bin").write_bytes(b"stale image")
    monkeypatch.setattr(sys, "argv", ["firmware", "--tag", "v-test"])
    download = mocker.patch.object(
        bundle.urllib.request,
        "urlopen",
        side_effect=[_metadata(bundle, release), Response(release), Response(b"ELF")],
    )

    bundle.main()

    assert set(output_dir.iterdir()) == {bundle.CACHE_DIR, output_dir / "fluidnc.zip"}
    assert [call.args[0].full_url for call in download.call_args_list] == [
        "https://api.github.com/repos/bdring/FluidNC/releases/tags/v-test",
        "https://github.com/bdring/FluidNC/releases/download/v-test/fluidnc-v-test-posix.zip",
        "https://github.com/bdring/FluidNC/releases/download/v-test/esp32-noradio-firmware.elf",
    ]
    assert (
        bundle.CACHE_DIR / "v-test/fluidnc-v-test-posix.zip"
    ).read_bytes() == release
    assert (
        bundle.CACHE_DIR / "v-test/esp32-noradio-firmware.elf"
    ).read_bytes() == b"ELF"
    generated_image = Path(compilers.elf.call_args.args[0][-2])
    assert generated_image.is_relative_to(output_dir)
    assert not generated_image.parent.exists()


def test_default_release_downloads_once_then_rebuilds_offline(
    bundle, compilers, mocker, capsys
):
    tag = bundle.DEFAULT_TAG
    cache = bundle.CACHE_DIR / tag
    inputs = {
        f"fluidnc-{tag}-posix.zip": _release_zip(tag=tag),
        "esp32-noradio-firmware.elf": b"ELF",
    }
    assert bundle.PINNED_ASSETS.keys() == inputs.keys()
    mocker.patch.object(
        bundle,
        "PINNED_ASSETS",
        {name: (len(data), bundle.sha256(data)) for name, data in inputs.items()},
    )
    download = mocker.patch.object(
        bundle.urllib.request, "urlopen", side_effect=map(Response, inputs.values())
    )
    bundle.main([])
    assert [call.args[0].full_url for call in download.call_args_list] == [
        f"https://github.com/bdring/FluidNC/releases/download/{tag}/{name}"
        for name in inputs
    ]
    download.reset_mock()
    capsys.readouterr()
    posix = cache / f"fluidnc-{tag}-posix.zip"
    timestamp = posix.stat().st_mtime_ns
    (cache / "keep.txt").write_text("preserve cache contents", encoding="utf-8")
    (bundle.OUTPUT_DIR / "stale.zip").touch()

    bundle.main([])

    download.assert_not_called()
    assert compilers.elf.call_count == 2
    assert compilers.littlefs.call_count == 4
    output = capsys.readouterr().out
    assert output.count("cached · GitHub SHA-256 verified") == 2
    assert bundle.file_sha256(bundle.DEFAULT_OUTPUT) in output
    assert posix.stat().st_mtime_ns == timestamp
    assert (cache / "keep.txt").read_text(encoding="utf-8") == "preserve cache contents"
    assert not (bundle.OUTPUT_DIR / "stale.zip").exists()
    with zipfile.ZipFile(bundle.DEFAULT_OUTPUT) as archive:
        assert archive.read("fluidnc_version.txt") == f"{tag}\n".encode()
        assert archive.read("firmware.bin") == b"firmware:ELF"


def test_script_help_describes_builder_without_optional_dependencies(
    bundle, tmp_path, builder_script
):
    previous = bundle.DEFAULT_OUTPUT
    previous.parent.mkdir(parents=True)
    previous.write_bytes(b"previous bundle")

    result = subprocess.run(
        [sys.executable, "-I", "-S", str(builder_script), "--help"],
        cwd=tmp_path,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=PROCESS_TIMEOUT,
    )

    assert result.returncode == 0, result.stderr
    assert "firmware bundle from a FluidNC release" in result.stdout
    assert "--tag" in result.stdout and "--posix-zip" in result.stdout
    assert previous.read_bytes() == b"previous bundle"


@pytest.mark.skipif(shutil.which("make") is None, reason="make is not installed")
def test_make_firmware_runs_despite_existing_firmware_directory():
    repo = Path(__file__).resolve().parents[2]

    result = subprocess.run(
        [
            "make",
            "--no-print-directory",
            "firmware",
            f'PY="{Path(sys.executable).as_posix()}" -S',
            "ARGS=--help",
        ],  # fmt: skip
        cwd=repo,
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        timeout=PROCESS_TIMEOUT,
    )

    assert result.returncode == 0, result.stderr
    assert "usage: firmware.py" in result.stdout
    assert "--posix-zip" in result.stdout and "--out" in result.stdout


@pytest.mark.parametrize(
    "table,message",
    [
        (partition(offset=0x200000), "littlefs.bin partition moved"),
        (flash_table(fs_size=0), "Invalid partition alignment or size"),
        (flash_table(fs_size=4097), "Invalid partition alignment or size"),
        (flash_table(fs_size=0x1F000), "Invalid LittleFS partition size"),
        (flash_table(coredump=b""), "Missing core dump partition"),
        pytest.param(
            checksummed_table(upstream_table(), after_md5=COREDUMP),
            "Unexpected data after partition table checksum",
            id="record-after-md5",
        ),
        (upstream_table(fs_label=b"custom"), "Invalid LittleFS partition label"),
        (
            upstream_table() + b"\xeb\xeb" + bytes(30),
            "Invalid partition table checksum",
        ),
    ],
)
def test_main_refuses_invalid_partitions_before_conversion(
    bundle, compilers, local_release, table, message
):
    posix, elf, out = local_release
    posix.write_bytes(_release_zip(table))
    with pytest.raises(SystemExit, match=message):
        bundle.main([
            "--tag", "v-test", "--posix-zip", str(posix),
            "--elf", str(elf), "--out", str(out),
        ])  # fmt: skip

    compilers.elf.assert_not_called()
    assert not bundle.DEFAULT_OUTPUT.exists()
    assert out.read_bytes() == b"previous bundle"


@pytest.mark.parametrize("stale_asset", ["zip", "elf"])
def test_main_refreshes_changed_or_corrupt_cached_assets(
    bundle, compilers, mocker, stale_asset
):
    cache = bundle.CACHE_DIR / "v-test"
    cache.mkdir(parents=True)
    release = _release_zip()
    zip_path, elf_path = (
        cache / "fluidnc-v-test-posix.zip",
        cache / "esp32-noradio-firmware.elf",
    )
    zip_path.write_bytes(b"stale zip" if stale_asset == "zip" else release)
    elf_path.write_bytes(b"old ELF" if stale_asset == "elf" else b"ELF")
    payload = release if stale_asset == "zip" else b"ELF"
    download = mocker.patch.object(
        bundle.urllib.request,
        "urlopen",
        side_effect=[_metadata(bundle, release), Response(payload)],
    )
    (bundle.OUTPUT_DIR / "fluidnc.zip").write_bytes(b"old bundle")
    (bundle.OUTPUT_DIR / ".build-interrupted").mkdir()
    (bundle.OUTPUT_DIR / ".build-interrupted/firmware.bin").write_bytes(
        b"stale compiled image"
    )

    bundle.main(["--tag", "v-test"])

    assert download.call_count == 2
    assert download.call_args.args[0].get_header("Range") is None
    assert zip_path.read_bytes() == release and elf_path.read_bytes() == b"ELF"
    assert {path.name for path in bundle.OUTPUT_DIR.iterdir()} == {
        ".cache",
        "fluidnc.zip",
    }
    with zipfile.ZipFile(bundle.DEFAULT_OUTPUT) as archive:
        assert archive.read("firmware.bin") == b"firmware:ELF"


def test_release_without_checksums_downloads_fresh_instead_of_trusting_cache(
    bundle, mocker
):
    release = _release_zip()
    metadata = json.loads(_metadata(bundle, release).getvalue())
    cache = bundle.CACHE_DIR / "v-test"
    cache.mkdir(parents=True)
    for asset in metadata["assets"]:
        asset["digest"] = None
        (cache / asset["name"]).write_bytes(b"unverified old bytes")
    download = mocker.patch.object(
        bundle.urllib.request,
        "urlopen",
        side_effect=[
            Response(json.dumps(metadata).encode()),
            Response(release),
            Response(b"ELF"),
        ],
    )

    posix, elf = bundle.resolve_release_assets("v-test")

    assert posix.read_bytes() == release and elf.read_bytes() == b"ELF"
    assert download.call_count == 3


@pytest.mark.parametrize("missing", ["release", "asset"])
def test_missing_release_metadata_or_asset_preserves_cache_but_clears_outputs(
    bundle, mocker, missing
):
    cache = bundle.CACHE_DIR / "v-test"
    cache.mkdir(parents=True)
    sentinel = cache / "keep.txt"
    sentinel.write_text("preserve", encoding="utf-8")
    bundle.DEFAULT_OUTPUT.write_bytes(b"old bundle")
    response: Response | HTTPError
    if missing == "release":
        response = HTTPError(
            "https://api.github.com/repos/bdring/FluidNC/releases/tags/v-test",
            404,
            "Not Found",
            Message(),
            io.BytesIO(),
        )
    else:
        response = Response(b'{"assets": []}')
    download = mocker.patch.object(
        bundle.urllib.request, "urlopen", side_effect=[response]
    )

    with pytest.raises(SystemExit, match="Check --tag"):
        bundle.main(["--tag", "v-test"])

    download.assert_called_once()
    bundle.time.sleep.assert_not_called()
    assert sentinel.read_text(encoding="utf-8") == "preserve"
    assert not bundle.DEFAULT_OUTPUT.exists()


def test_bad_local_zip_reports_clean_error_and_removes_old_output(bundle, tmp_path):
    posix = tmp_path / "bad.zip"
    posix.write_bytes(b"not a zip")
    bundle.OUTPUT_DIR.mkdir(parents=True)
    bundle.DEFAULT_OUTPUT.write_bytes(b"previous bundle")

    with pytest.raises(SystemExit, match="error: File is not a zip file"):
        bundle.main(["--posix-zip", str(posix), "--elf", str(tmp_path / "app.elf")])

    assert not bundle.DEFAULT_OUTPUT.exists()
    assert {path.name for path in bundle.OUTPUT_DIR.iterdir()} == {".cache"}


@pytest.mark.parametrize("use_alias", [False, True])
def test_local_inputs_in_generated_output_are_rejected_before_cleanup(
    bundle, tmp_path, use_alias
):
    bundle.OUTPUT_DIR.mkdir(parents=True)
    local = bundle.OUTPUT_DIR / "local.elf"
    local.write_bytes(b"keep this input")
    source = local
    if use_alias:
        source = tmp_path / "local.elf"
        symlink_to(source, local)

    with pytest.raises(SystemExit, match="Local input would be deleted"):
        bundle.main(["--elf", str(source)])

    assert local.read_bytes() == b"keep this input"


@pytest.mark.parametrize("destination", ["cache", "mks", "pcw", "script", "directory"])
def test_rejects_output_that_would_overwrite_inputs_or_cache(bundle, destination):
    out = {
        "cache": bundle.CACHE_DIR / "bundle.zip",
        "mks": bundle.FIRMWARE_DIR / "mks-dlc32/config.yaml",
        "pcw": bundle.FIRMWARE_DIR / "pcw-mc-01/config.yaml",
        "script": Path(bundle.__file__),
        "directory": bundle.OUTPUT_DIR,
    }[destination]

    with pytest.raises(SystemExit, match="overwrite an input|outside output/.cache"):
        bundle.main(["--out", str(out)])

    assert not bundle.OUTPUT_DIR.exists()


def test_output_must_not_alias_an_input(bundle, tmp_path):
    source = tmp_path / "local.elf"
    source.write_bytes(b"ELF")
    alias = tmp_path / "local.zip"
    alias.hardlink_to(source)
    with pytest.raises(SystemExit, match="overwrite an input"):
        bundle._check_paths(alias, None, source)


def test_case_aliases_cannot_bypass_output_and_cleanup_guards(
    bundle, tmp_path, monkeypatch
):
    monkeypatch.setattr(bundle, "FIRMWARE_DIR", tmp_path)
    config = bundle.config_path("pcw-mc-01")
    config.parent.mkdir()
    config.write_bytes(b"original")
    alias = config.with_name("CONFIG.YAML")
    if not alias.exists():
        pytest.skip("case-sensitive filesystem")
    bundle.CACHE_DIR.mkdir(parents=True)
    output = bundle.OUTPUT_DIR.with_name("OUTPUT")
    (output / "local.elf").write_bytes(b"ELF")
    with pytest.raises(SystemExit, match="overwrite an input"):
        bundle._check_paths(alias, None, None)
    with pytest.raises(SystemExit, match="outside output/.cache"):
        bundle._check_paths(output / ".CACHE/bundle.zip", None, None)
    with pytest.raises(SystemExit, match="deleted during cleanup"):
        bundle._check_paths(bundle.DEFAULT_OUTPUT, None, output / "local.elf")


@pytest.mark.parametrize(
    "tag", ["", " ", "../outside", "/tmp/release", ".", "..", "a/b", "a\\b"]
)
def test_invalid_release_tag_fails_before_download_or_build(bundle, tag, local_release):
    with pytest.raises(SystemExit) as failure:
        bundle.main(["--tag", tag])
    assert failure.value.code == 2
    posix, elf, out = local_release
    with pytest.raises(ValueError, match="--tag"):
        bundle.resolve_release_assets(tag)
    with pytest.raises(ValueError, match="--tag"):
        bundle.build_bundle(tag=tag, posix_zip=posix, elf=elf, out=out)
    assert out.read_bytes() == b"previous bundle"
    assert not bundle.OUTPUT_DIR.exists()


def test_concurrent_build_is_rejected_before_cleaning_and_lock_releases(
    bundle, builder_script
):
    with bundle.build_workspace():
        bundle.DEFAULT_OUTPUT.write_bytes(b"active build output")
        result = subprocess.run(
            [sys.executable, "-I", "-S", str(builder_script)],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=PROCESS_TIMEOUT,
        )
        assert result.returncode != 0
        assert "Another firmware build" in result.stderr
        assert "Traceback" not in result.stderr
        assert bundle.DEFAULT_OUTPUT.read_bytes() == b"active build output"
    with bundle.build_workspace():
        assert not bundle.DEFAULT_OUTPUT.exists()


@pytest.mark.parametrize(
    "tty,no_color,term,colored",
    [
        (True, False, "xterm", True),
        (False, False, "xterm", False),
        (True, True, "xterm", False),
        (True, False, "dumb", False),
    ],
)
def test_terminal_color_respects_pipes_no_color_and_dumb_terminals(
    bundle, mocker, monkeypatch, capsys, tty, no_color, term, colored
):
    mocker.patch.object(sys.stdout, "isatty", return_value=tty)
    monkeypatch.setenv("TERM", term)
    if no_color:
        monkeypatch.setenv("NO_COLOR", "")
    else:
        monkeypatch.delenv("NO_COLOR", raising=False)

    bundle.log("Firmware bundle ready", "green")

    output = capsys.readouterr().out
    assert ("\033[" in output) == colored
    assert "Firmware bundle ready" in output


@pytest.mark.parametrize("encoding", ["ascii", "cp1252", "gbk"])
def test_build_with_legacy_output_encoding(
    bundle, compilers, local_release, monkeypatch, encoding
):
    posix, elf, out = local_release
    out = out.with_name("固件 bundle.zip")
    console = Console(encoding, tty=False)
    monkeypatch.setattr(sys, "stdout", console)
    bundle.build_bundle(tag="v-test", posix_zip=posix, elf=elf, out=out)
    assert "OK " in console.getvalue()
    assert bundle.file_sha256(out) in console.getvalue()


def test_windows_line_endings_produce_the_same_bundle(
    bundle, compilers, local_release, monkeypatch, builder_script
):
    posix, elf, out = local_release
    monkeypatch.setattr(bundle, "FIRMWARE_DIR", builder_script.parent)
    results = []
    for newline in (b"\n", b"\r\n"):
        for board in bundle.BOARD_NAMES:
            path = bundle.config_path(board)
            path.write_bytes(
                path.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", newline)
            )
        bundle.build_bundle(tag="v-test", posix_zip=posix, elf=elf, out=out)
        results.append(out.read_bytes())
    assert results[0] == results[1]


@pytest.mark.parametrize("tag", [firmware.DEFAULT_TAG, "v-test"])
def test_cache_symlink_cannot_redirect_downloads_outside_output(
    bundle, tmp_path, mocker, tag
):
    bundle.CACHE_DIR.mkdir(parents=True)
    external = tmp_path / "external"
    external.mkdir()
    (external / "keep.txt").write_text("keep", encoding="utf-8")
    symlink_to(bundle.CACHE_DIR / tag, external, target_is_directory=True)
    download = mocker.patch.object(bundle.urllib.request, "urlopen")

    with pytest.raises(SystemExit, match="must not be a symlink"):
        bundle.main(["--tag", tag])

    download.assert_not_called()
    assert list(external.iterdir()) == [external / "keep.txt"]


def test_failed_build_releases_lock_for_next_attempt(bundle):
    with pytest.raises(RuntimeError):
        with bundle.build_workspace():
            raise RuntimeError("failed build")
    with bundle.build_workspace():
        assert bundle.CACHE_DIR.is_dir()


@pytest.fixture
def local_release(tmp_path):
    posix = tmp_path / "release.zip"
    elf = tmp_path / "app.elf"
    out = tmp_path / "out.zip"
    posix.write_bytes(_release_zip())
    elf.write_bytes(b"ELF")
    out.write_bytes(b"previous bundle")
    return posix, elf, out


@pytest.mark.parametrize("board", ["mks-dlc32", "pcw-mc-01"])
def test_direct_build_protects_board_config(
    bundle, compilers, local_release, monkeypatch, tmp_path, board
):
    posix, elf, _ = local_release
    monkeypatch.setattr(bundle, "FIRMWARE_DIR", tmp_path)
    config = bundle.config_path(board)
    config.parent.mkdir()
    config.write_bytes(b"keep")

    with pytest.raises(SystemExit, match="overwrite an input"):
        bundle.build_bundle(tag="v-test", posix_zip=posix, elf=elf, out=config)

    compilers.elf.assert_not_called()
    assert config.read_bytes() == b"keep"


@pytest.mark.parametrize("board", ["mks-dlc32", "pcw-mc-01"])
def test_swapped_board_profile_is_rejected_before_conversion(
    bundle, compilers, local_release, monkeypatch, board
):
    posix, elf, out = local_release
    other = "pcw-mc-01" if board == "mks-dlc32" else "mks-dlc32"
    monkeypatch.setitem(bundle.BOARD_NAMES, board, bundle.BOARD_NAMES[other])

    with pytest.raises(SystemExit, match=f"board: {bundle.BOARD_NAMES[other]}"):
        bundle.build_bundle(tag="v-test", posix_zip=posix, elf=elf, out=out)

    compilers.elf.assert_not_called()
    compilers.littlefs.assert_not_called()
    assert out.read_bytes() == b"previous bundle"


@pytest.mark.parametrize(
    "config",
    [
        b"# board: Test\n",
        b"nested:\n  board: Test\n",
        b"board: Test\nBoard: Test\n",
        b"board: Test\nboard : Other\n",
        b"board: Test extra\n",
    ],
)
def test_config_requires_one_matching_top_level_board_label(bundle, tmp_path, config):
    path = tmp_path / "config.yaml"
    path.write_bytes(config)
    with pytest.raises(SystemExit, match="exactly one top-level"):
        bundle.read_config(path, "Test")


@pytest.mark.parametrize(
    "table",
    [
        upstream_table(app_offset=0x20000, app_size=0x1D0000),
        upstream_table(app_size=0x1F0000),
        upstream_table(fs_size=0x40000),
    ],
    ids=["moved-app", "overlapping-apps", "filesystem-beyond-flash"],
)
def test_incompatible_flash_layout_is_rejected_before_conversion(
    bundle, compilers, local_release, table
):
    posix, elf, out = local_release
    posix.write_bytes(_release_zip(table))

    with pytest.raises(ValueError, match="partition"):
        bundle.build_bundle(tag="v-test", posix_zip=posix, elf=elf, out=out)

    compilers.elf.assert_not_called()
    assert out.read_bytes() == b"previous bundle"


def test_split_preserves_upstream_metadata_and_replaces_md5():
    # Ensure the builder finds the filesystem by type and address, even if first.
    other = upstream_table()[:-32]
    original = checksummed_table(partition(size=0x30000, label=b"littlefs") + other)
    expected = checksummed_table(partition(label=b"littlefs") + other + COREDUMP)

    assert firmware._with_coredump(original) == expected
    assert firmware._with_coredump(expected) == expected


def test_split_requires_space_for_the_new_record_checksum_and_end_marker():
    # 94 upstream entries leave two records for the MD5 and end marker.
    original = checksummed_table(upstream_table(app_size=4096) + extra_partitions(89))
    with pytest.raises(ValueError, match="No room for the core dump partition"):
        firmware._with_coredump(original)


def test_firmware_larger_than_app_partition_is_rejected(
    bundle, compilers, local_release
):
    posix, elf, out = local_release
    posix.write_bytes(_release_zip(upstream_table(app_size=0x1000)))
    elf.write_bytes(b"x" * 4096)

    with pytest.raises(ValueError, match="firmware.bin"):
        bundle.build_bundle(tag="v-test", posix_zip=posix, elf=elf, out=out)

    assert out.read_bytes() == b"previous bundle"


@pytest.mark.parametrize("board", ["mks-dlc32", "pcw-mc-01"])
def test_truncated_filesystem_cannot_be_published(
    bundle, compilers, local_release, mocker, board
):
    posix, elf, out = local_release
    target = bundle.config_path(board).read_text(encoding="utf-8").encode()
    mocker.patch.object(
        bundle,
        "build_littlefs",
        side_effect=lambda data, _: (
            b"truncated" if data == target else FILESYSTEM_IMAGE
        ),
    )

    with pytest.raises(ValueError, match=f"{board}/littlefs.bin must fill"):
        bundle.build_bundle(tag="v-test", posix_zip=posix, elf=elf, out=out)

    assert out.read_bytes() == b"previous bundle"


def test_firmware_can_exactly_fill_its_application_slot(
    bundle, compilers, local_release
):
    posix, elf, out = local_release
    posix.write_bytes(_release_zip(upstream_table(app_size=0x1000)))
    elf.write_bytes(b"x" * (4096 - len(b"firmware:")))

    bundle.build_bundle(tag="v-test", posix_zip=posix, elf=elf, out=out)

    with zipfile.ZipFile(out) as archive:
        assert archive.getinfo("firmware.bin").file_size == 4096
