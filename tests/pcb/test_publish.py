"""Publishing must tolerate open Windows directories and preserve prior builds."""

import ctypes
import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

from pcb import build


def write_files(root, files):
    for name, content in files.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


def read_files(root):
    return {
        path.relative_to(root).as_posix(): path.read_bytes()
        for path in root.rglob("*")
        if path.is_file()
    }


@pytest.fixture
def publication(tmp_path, monkeypatch):
    output = tmp_path / "output"
    work = output / ".build-test"
    work.mkdir(parents=True)
    monkeypatch.setattr(build, "OUTPUT", output)
    old = {
        "jlc/gerbers.zip": b"old copper",
        "review/manifest.json": b"old manifest",
        "review/view/3d-top.png": b"stale render",
        "review/view/routing.svg": b"old routing",
    }
    new = {
        "jlc/gerbers.zip": b"new copper",
        "review/manifest.json": b"new manifest",
        "review/view/routing.svg": b"new routing",
        "review/assembly/bom.csv": b"new BOM",
    }
    write_files(output, old)
    write_files(work, new)
    return output, work, old, new


@pytest.fixture
def windows_handle():
    if sys.platform != "win32":
        pytest.skip("Windows file sharing semantics")
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.CreateFileW.argtypes = [
        wintypes.LPCWSTR,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.LPVOID,
        wintypes.DWORD,
        wintypes.DWORD,
        wintypes.HANDLE,
    ]
    kernel.CreateFileW.restype = wintypes.HANDLE
    kernel.CloseHandle.argtypes = [wintypes.HANDLE]
    kernel.CloseHandle.restype = wintypes.BOOL

    @contextmanager
    def hold(path, *, directory=False):
        # Permit reads and writes, but deliberately omit FILE_SHARE_DELETE.
        handle = kernel.CreateFileW(
            str(path), 0x80000000, 3, None, 3, 0x02000000 if directory else 0, None
        )
        if handle == ctypes.c_void_p(-1).value:
            raise ctypes.WinError(ctypes.get_last_error())
        try:
            yield
        finally:
            kernel.CloseHandle(handle)

    return hold


def assert_published(output, expected):
    for directory in ("jlc", "review"):
        prefix = f"{directory}/"
        assert read_files(output / directory) == {
            name.removeprefix(prefix): data
            for name, data in expected.items()
            if name.startswith(prefix)
        }
    assert not (output / ".publish-lock").exists()


@pytest.mark.parametrize(
    "args, expected", [([], True), (["--3d"], True), (["--no-3d"], False)]
)
def test_build_render_options(tmp_path, monkeypatch, args, expected):
    def fake_build(work, *, render_3d, verbose):
        assert render_3d is expected
        return ()

    monkeypatch.setattr(sys, "argv", ["build.py", *args])
    monkeypatch.setattr(build, "OUTPUT", tmp_path)
    monkeypatch.setattr(build, "build", fake_build)
    build.main()


def test_publish_updates_existing_directories_and_removes_stale_files(publication):
    output, work, _, new = publication
    original_directory = (output / "review").stat().st_ino

    build.publish(work, (work / "jlc", work / "review"))

    assert_published(output, new)
    assert (output / "review").stat().st_ino == original_directory
    assert {path.name for path in output.iterdir()} == {work.name, "jlc", "review"}


def test_publish_creates_missing_output_directories(tmp_path, monkeypatch):
    output = tmp_path / "output"
    work = output / ".build-test"
    new = {"jlc/gerbers.zip": b"copper", "review/manifest.json": b"manifest"}
    write_files(work, new)
    monkeypatch.setattr(build, "OUTPUT", output)

    build.publish(work, (work / "jlc", work / "review"))

    assert_published(output, new)


def test_publish_succeeds_with_a_windows_directory_open(publication, windows_handle):
    output, work, _, new = publication
    with windows_handle(output / "review", directory=True):
        # This is the operation that failed in the original publisher.
        with pytest.raises(PermissionError):
            (output / "review").rename(work / "blocked-review")
        build.publish(work, (work / "jlc", work / "review"))
        assert_published(output, new)


def test_locked_file_restores_both_output_trees(publication, windows_handle):
    output, work, old, _ = publication
    with windows_handle(output / "review/view/routing.svg"):
        with pytest.raises(RuntimeError, match="Close.*routing.svg") as error:
            build.publish(work, (work / "jlc", work / "review"))
        assert str(output / "review/view/routing.svg") in str(error.value)
        assert_published(output, old)


def test_publish_rolls_back_removed_and_replaced_files(publication, monkeypatch):
    output, work, old, _ = publication
    original_replace = Path.replace

    def fail_manifest(source, target):
        if source == work / "review/manifest.json":
            raise OSError("disk write failed")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_manifest)
    with pytest.raises(OSError, match="disk write failed"):
        build.publish(work, (work / "jlc", work / "review"))
    assert_published(output, old)


def test_manifest_is_published_after_all_other_changes(publication, monkeypatch):
    output, work, _, new = publication
    original_replace = Path.replace

    def observe_manifest(source, target):
        if source == work / "review/manifest.json":
            current = read_files(output / "review")
            assert "view/3d-top.png" not in current
            assert current["view/routing.svg"] == new["review/view/routing.svg"]
            assert (output / "jlc/gerbers.zip").read_bytes() == new["jlc/gerbers.zip"]
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", observe_manifest)
    build.publish(work, (work / "jlc", work / "review"))
    assert_published(output, new)


def test_failed_rollback_retains_recovery_copies_outside_build_work(
    publication, monkeypatch
):
    output, work, old, _ = publication
    original_replace = Path.replace

    def fail_publish_and_one_restore(source, target):
        if source == work / "review/manifest.json":
            raise OSError("disk write failed")
        if source.name == "gerbers.zip" and not source.is_relative_to(work):
            raise PermissionError("cannot restore Gerbers")
        return original_replace(source, target)

    monkeypatch.setattr(Path, "replace", fail_publish_and_one_restore)
    with pytest.raises(RuntimeError, match="Recovery copies are in"):
        build.publish(work, (work / "jlc", work / "review"))

    (previous,) = output.glob(".previous-*")
    assert not previous.is_relative_to(work)
    assert (previous / "jlc/gerbers.zip").read_bytes() == old["jlc/gerbers.zip"]
    # A failure restoring one file must not prevent the other restorations.
    assert read_files(output / "review") == {
        name.removeprefix("review/"): data
        for name, data in old.items()
        if name.startswith("review/")
    }
    assert not (output / ".publish-lock").exists()


def test_another_publisher_is_rejected_without_changing_outputs(publication):
    output, work, old, _ = publication
    lock = output / ".publish-lock"
    lock.mkdir()
    with pytest.raises(RuntimeError, match="Another build"):
        build.publish(work, (work / "jlc", work / "review"))
    assert lock.is_dir()
    lock.rmdir()
    assert_published(output, old)
