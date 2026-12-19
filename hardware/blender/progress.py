"""Terminal output shared by the host and Blender's embedded Python."""

import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import closing, contextmanager
from pathlib import Path

from hardware.log_style import (
    _cell_width,
    _encode,
    _fit_line,
    _live_terminal,
    _single_line,
)


def live() -> bool:
    return _live_terminal(sys.stdout) and os.environ.get("VERBOSE") != "1"


def _color() -> bool:
    return "NO_COLOR" not in os.environ and (
        os.name != "nt" or "WT_SESSION" in os.environ or "TERM" in os.environ
    )


def _utf8() -> bool:
    return (sys.stdout.encoding or "").lower() == "utf-8"


def _text(text: str) -> str:
    if not _utf8():
        text = text.replace(" · ", " | ")
    return _encode(text, sys.stdout)


def message(text: str) -> None:
    print(_text(text), flush=True)


def heading(text: str, *, success: bool = False) -> None:
    if live() and _color():
        color = "1;32" if success else "1;36"
        text = f"\033[{color}m{text}\033[0m"
    message(text)


def duration(seconds: float) -> str:
    minutes, secs = divmod(round(seconds), 60)
    hours, mins = divmod(minutes, 60)
    return f"{hours:02}:{mins:02}:{secs:02}"


class _LiveLine:
    """Overwrite one terminal row. Widths exclude ANSI codes and the last column."""

    width = 0

    def available(self) -> int:
        columns = max(1, shutil.get_terminal_size().columns - 1)
        self.width = min(self.width, columns)
        return columns

    def write(self, text: str, visible: int) -> None:
        padding = " " * (self.width - visible)
        print("\r" + text + padding, end="", flush=True)
        self.width = visible

    def close(self) -> None:
        if self.width:
            print(flush=True)
            self.width = 0


def _bar(done: int, total: int, width: int) -> str:
    full, tip, empty = "━╸─" if _utf8() else "=>-"
    filled = full * (width * done // total)
    if done < total:
        filled += tip
    track = empty * (width - len(filled))
    if not _color():
        return filled + track
    color = 32 if done == total else 36
    return f"\033[{color}m{filled}\033[0;2m{track}\033[0m"


def scene_progress(child: subprocess.Popen[str]) -> None:
    """Keep scene preparation on one row, including the CAD export."""
    assert child.stdout is not None
    started = time.monotonic()
    building = False
    reported_error = False

    def update(status: str) -> None:
        text = _fit_line(_text(_single_line(status)), row.available())
        row.write(text, _cell_width(text))

    with closing(_LiveLine()) as row:
        for line in child.stdout:
            status = line.strip()
            if status.startswith("Scenes      "):
                update(status)
                continue
            if status.startswith("Building scene "):
                status = status.removeprefix("Building scene ")
            elif status.startswith("Building assembly parts from CAD"):
                status = "Preparing CAD parts"
            elif status.startswith("Cycles rendering on "):
                status = status.removeprefix("Cycles rendering on ")
            else:
                # Never overwrite a diagnostic with the next progress update.
                row.close()
                print(_encode(line.rstrip(), sys.stderr), file=sys.stderr, flush=True)
                reported_error |= status.startswith("Error:")
                continue
            building = True
            update(f"Scenes      {status}")
        if code := child.wait():
            if code == 130 or reported_error:
                raise SystemExit(code)
            raise ValueError(f"Scene preparation failed (exit {code}).")
        if building:
            update(f"Scenes      Ready  ·  {duration(time.monotonic() - started)}")


@contextmanager
def frame_progress(
    handlers: list[Callable[..., None]], folder: Path, total: int
) -> Iterator[None]:
    """Count Blender render_write events, which exclude already saved frames."""
    # The host has already removed incomplete and out-of-range frames.
    cached = sum(1 for _ in folder.glob("shot-*.bmp"))
    if cached:
        print(f"  Reusing {cached}/{total} frames", flush=True)
    if cached == total or total == 1 or os.environ.get("VERBOSE") == "1":
        yield
        return

    interactive = live()
    started = time.monotonic()
    done = cached
    row = _LiveLine()
    digits = len(str(total))

    def update(*_: object) -> None:
        nonlocal done
        done += 1
        # Redirected renders report only when crossing a quarter mark.
        if not interactive and done * 4 // total == (done - 1) * 4 // total:
            return

        elapsed = time.monotonic() - started
        rendered = done - cached
        remaining = "--:--:--"
        if rendered >= 3 or done == total:
            remaining = duration(elapsed * (total - done) / rendered)
        count = f"  {100 * done // total:3}%  {done:{digits}}/{total}"
        eta = f"  ETA {remaining}"
        timing = f" frames  Elapsed {duration(elapsed)}{eta}"
        if not interactive:
            print(count + timing, flush=True)
            return

        columns = row.available()
        for suffix in (timing, " frames" + eta, eta, ""):
            label = count + suffix
            cells = min(40, columns - len(label) - 2)
            if cells >= 8:
                row.write(
                    "  " + _bar(done, total, cells) + label, 2 + cells + len(label)
                )
                return
        row.write(count[:columns], min(len(count), columns))

    handlers.append(update)
    try:
        yield
    finally:
        handlers.remove(update)
        row.close()
