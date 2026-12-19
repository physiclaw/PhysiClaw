"""Windows mechanisms for hardware tooling, including explicit resource owners."""

import importlib
import os
import re
import signal
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import BinaryIO, TextIO, TypedDict

from hardware.port.backends._win32 import own_process as own_process

CANCELLATION_MARKER_REQUIRED = True
_HANDLE_ENV = "PHYSICLAW_HW_LOCK_HANDLE"
# Popen runs from several worker threads. Serialize the short inheritability
# window so one spawn cannot restore a handle flag during another spawn.
_SPAWN_LOCK = Lock()


def load_system_fontconfig() -> None:
    """Windows font discovery does not use the Linux Fontconfig library."""


class _ProcessGroupOptions(TypedDict):
    creationflags: int


def process_group_options() -> _ProcessGroupOptions:
    return {
        "creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP") | 0x00000004
    }


def interrupt_signals() -> tuple[int, ...]:
    return (signal.SIGINT, getattr(signal, "SIGBREAK"))


def lock_stream(stream: BinaryIO) -> None:
    msvcrt = importlib.import_module("msvcrt")
    # Windows can lock past EOF. Writing a padding byte before acquiring
    # the lock races with another holder and can raise PermissionError.
    stream.seek(0)
    try:
        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
    except OSError as exc:
        raise BlockingIOError(str(exc)) from exc


@contextmanager
def _inherited_lock() -> Iterator[tuple[BinaryIO, int] | None]:
    """Own a validated duplicate before a new open can reuse a stale handle."""
    msvcrt = importlib.import_module("msvcrt")
    winapi = importlib.import_module("_winapi")
    inherited = os.environ.get(_HANDLE_ENV)
    if inherited is None:
        yield None
        return
    try:
        handle = int(inherited)
        process = winapi.GetCurrentProcess()
        duplicate = winapi.DuplicateHandle(
            process, handle, process, 0, False, winapi.DUPLICATE_SAME_ACCESS
        )
    except (OSError, ValueError, OverflowError):
        yield None
        return
    try:
        fd = msvcrt.open_osfhandle(duplicate, os.O_RDWR)
    except OSError:
        winapi.CloseHandle(duplicate)
        yield None
        return
    # Only metadata is needed. An unbuffered wrapper also accepts a pipe
    # whose recycled handle must fail the file-identity check below.
    with os.fdopen(fd, "rb", buffering=0) as owned:
        yield owned, handle


@contextmanager
def output_lock(path: Path) -> Iterator[None]:
    # Enter the duplicate's scope first: opening the lock file first could
    # give a non-inheriting child exactly the stale advertised handle value.
    with _inherited_lock() as inherited, path.open("a+b") as stream:
        if inherited is not None:
            owned, handle = inherited
            try:
                identity = os.fstat(owned.fileno())
            except OSError:
                # A recycled handle can deny metadata access.
                identity = None
            if identity is not None and os.path.samestat(
                identity, os.fstat(stream.fileno())
            ):
                getattr(os, "set_handle_inheritable")(handle, False)
                yield
                return
        lock_stream(stream)
        msvcrt = importlib.import_module("msvcrt")
        handle = msvcrt.get_osfhandle(stream.fileno())
        previous = os.environ.get(_HANDLE_ENV)
        os.environ[_HANDLE_ENV] = str(handle)
        try:
            yield
        finally:
            if previous is None:
                os.environ.pop(_HANDLE_ENV, None)
            else:
                os.environ[_HANDLE_ENV] = previous


if sys.platform == "win32":
    from subprocess import STARTUPINFO as _StartupInfo
else:
    _StartupInfo = object


class ChildInheritance(TypedDict, total=False):
    startupinfo: _StartupInfo
    close_fds: bool


@contextmanager
def child_inheritance() -> Iterator[ChildInheritance]:
    handle = os.environ.get(_HANDLE_ENV)
    if handle is None:
        yield {}
        return
    with _SPAWN_LOCK:
        try:
            value = int(handle)
            previous = getattr(os, "get_handle_inheritable")(value)
        except (OSError, ValueError, OverflowError):
            # A stale environment value cannot identify a lock to pass on.
            yield {}
            return
        getattr(os, "set_handle_inheritable")(value, True)
        try:
            startup = getattr(subprocess, "STARTUPINFO")()
            startup.lpAttributeList = {"handle_list": [value]}
            yield {"startupinfo": startup, "close_fds": True}
        finally:
            getattr(os, "set_handle_inheritable")(value, previous)


def link_directory(source: Path, target: Path) -> None:
    winapi = importlib.import_module("_winapi")
    winapi.CreateJunction(str(source), str(target))


def blender_locations() -> list[Path]:
    """Check Blender Foundation installs, newest Blender 5.x first."""
    installs = []
    for name, subdir in (("PROGRAMFILES", ""), ("LOCALAPPDATA", "Programs")):
        root = os.environ.get(name)
        if not root:
            continue
        foundation = Path(root) / subdir / "Blender Foundation"
        for folder in foundation.glob("*"):
            if match := re.fullmatch(r"Blender (5(?:\.\d+)+)", folder.name, re.I):
                version = tuple(map(int, match[1].split(".")))
                installs.append((version, folder))
        installs.append(((), foundation / "Blender"))
    installs.sort(key=lambda item: item[0], reverse=True)
    return [folder / "blender.exe" for _, folder in installs]


def browser_locations(browser: str | None = None) -> list[Path]:
    locations = []
    for name in ("PROGRAMFILES", "PROGRAMFILES(X86)", "LOCALAPPDATA"):
        root = os.environ.get(name)
        if not root:
            continue
        for family, relative in (
            ("chrome", "Google/Chrome/Application/chrome.exe"),
            ("edge", "Microsoft/Edge/Application/msedge.exe"),
            ("chrome", "Chromium/Application/chrome.exe"),
        ):
            if browser is None or browser == family:
                locations.append(Path(root) / relative)
    return locations


def supports_ansi() -> bool:
    return "WT_SESSION" in os.environ or "TERM" in os.environ


@contextmanager
def key_input(stream: TextIO) -> Iterator[None]:
    yield


def read_key(stream: TextIO) -> str:
    msvcrt = importlib.import_module("msvcrt")
    key: str = msvcrt.getwch()
    if key == "\x03":
        # The CRT reads in raw mode, so Ctrl+C can arrive as a character.
        raise KeyboardInterrupt
    if key in ("\x00", "\xe0"):
        msvcrt.getwch()
        return "special"
    return key
