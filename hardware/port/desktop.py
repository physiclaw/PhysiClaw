"""Native fonts and application discovery for hardware builds."""

import shutil

from hardware.port._select import native as _native


def prepare_fonts() -> None:
    """Use the system font parser when compatible with the CAD library."""
    _native.load_system_fontconfig()


def find_blender() -> str | None:
    """Prefer Blender on PATH, then check native installation locations."""
    if executable := shutil.which("blender"):
        return executable
    for candidate in _native.blender_locations():
        if executable := shutil.which(str(candidate)):
            return executable
    return None


def find_browser(browser: str | None = None) -> str | None:
    """Find an installed Chromium browser matching the selection."""
    if browser not in (None, "chrome", "edge"):
        raise ValueError(f"Unsupported browser: {browser}")
    locations = _native.browser_locations(browser)
    names = (
        ("msedge",)
        if browser == "edge"
        else (
            "google-chrome",
            "google-chrome-stable",
            "chromium",
            "chromium-browser",
            "chrome",
        )
    )
    for name in names:
        if found := shutil.which(name):
            return found
    return next(
        (str(path) for path in locations if path.is_file()),
        None,
    )
