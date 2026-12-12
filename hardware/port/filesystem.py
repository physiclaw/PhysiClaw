"""File and directory operations shared by the hardware exporters."""

import hashlib
import shutil
import stat
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from hardware.port._select import native as _native


def link_directory(source: Path, target: Path) -> None:
    _native.link_directory(source.resolve(), target)


def is_link(path: Path) -> bool:
    return path.is_symlink() or path.is_junction()


def require_local_directory(path: Path) -> None:
    """Check only the final path component for a symlink or junction."""
    if is_link(path):
        raise OSError(f"Refusing to use linked output directory: {path}")


def is_nonempty_file(path: Path) -> bool:
    """Check for a nonempty regular file without following the final symlink."""
    try:
        info = path.lstat()
    except OSError:
        return False
    return stat.S_ISREG(info.st_mode) and info.st_size > 0


def sha256_file(path: Path) -> str:
    """Compute the SHA-256 digest without loading the entire file into memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@contextmanager
def staged_file(destination: Path) -> Iterator[Path]:
    """Keep the original filename in a private directory until publication."""
    with tempfile.TemporaryDirectory(dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        yield staged
        staged.replace(destination)


@contextmanager
def atomic_output(destination: Path, *, suffix: str = ".tmp") -> Iterator[Path]:
    """Replace the destination only when the temporary file is written successfully."""
    require_local_directory(destination.parent)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(suffix)
    # Unlink first so a stale symlink cannot redirect the export.
    temporary.unlink(missing_ok=True)
    try:
        yield temporary
        temporary.replace(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise


def remove_path(path: Path) -> None:
    """Remove an owned file, directory or link without following a link target."""
    if path.is_symlink():
        path.unlink()
    elif path.is_junction():
        path.rmdir()
    elif path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)
