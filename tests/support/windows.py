"""Windows errors for cross-platform tests."""

import errno
import sys


class WindowsPermissionError(PermissionError):
    # Mirror the native descriptor so writes to vars(error) fail to set the
    # visible code on every platform, just as they do on Windows.
    if sys.platform != "win32":
        __slots__ = ("winerror",)

    def __init__(self, message: str, winerror: int | None) -> None:
        super().__init__(errno.EACCES, message)
        if winerror is not None:
            self.winerror = winerror
