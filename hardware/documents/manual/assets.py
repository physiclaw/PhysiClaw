"""Resolve manual illustrations to image URLs and write any required SVG files.

External mode copies images alongside the HTML. Inline mode embeds SVG
data in each image URL. Both use img elements so figure layouts can set
the image fit and position in the same way.
"""

from __future__ import annotations

import base64
import shutil
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from hardware.documents import BuildError
from hardware.documents.assets import figure, icon
from hardware.port.filesystem import (
    atomic_output,
    is_nonempty_file,
    require_local_directory,
)
from hardware.scheme import SVG_DIR, SVG_NAME_RE

ASSETS_SUBDIR = "assets"  # where external mode writes images, relative to the HTML.

# Authored figures copied into the manual's render pool at build time.
HAND_FIGURES: dict[str, Callable[[], str]] = {
    "wire_splice.svg": lambda: figure.wire_splice_svg
}


def _render_stem(basename: str) -> str:
    """Return the procedure stem for a render or the original name for other SVGs."""
    m = SVG_NAME_RE.match(basename)
    return m["stem"] if m else basename


def _require_renders(names: Iterable[str]) -> None:
    """Report all referenced SVGs that are missing, empty or not regular files."""
    require_local_directory(SVG_DIR)
    missing = sorted(n for n in names if not is_nonempty_file(SVG_DIR / n))
    if not missing:
        return
    stems = sorted({_render_stem(n) for n in missing})
    listed = "\n".join(f"    {n}" for n in missing)
    raise BuildError(
        f"{len(missing)} referenced SVG render(s) missing from {SVG_DIR}:\n"
        f"{listed}\n\n"
        "These are produced by the assembly render pipeline.\n"
        "Regenerate them with:\n"
        f"    uv run --group cad python -m hardware build --stems {' '.join(stems)}"
    )


def prepare_figures() -> None:
    """Copy the current authored SVGs into the render pool."""
    for name, read_svg in HAND_FIGURES.items():
        path = SVG_DIR / name
        with atomic_output(path) as tmp:
            tmp.write_text(read_svg(), encoding="utf-8")


def _data_uri(svg_text: str) -> str:
    """Encode SVG markup as a base64 ``data:image/svg+xml`` URI."""
    b64 = base64.b64encode(svg_text.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


class Assets(Protocol):
    """Maps image references to ``<img src>`` values for a build mode."""

    def figure(self, basename: str) -> str: ...
    @property
    def crab(self) -> str: ...
    def preload(self, src: str) -> str: ...  # optional <head> preload for src
    def emit(self, out_dir: Path) -> None: ...  # write any external files


@dataclass
class InlineAssets:
    """Share encoded figures across all editions of this build."""

    _figures: dict[str, str] = field(default_factory=dict, init=False, repr=False)

    def figure(self, basename: str) -> str:
        if basename not in self._figures:
            _require_renders([basename])
            svg = (SVG_DIR / basename).read_text(encoding="utf-8")
            self._figures[basename] = _data_uri(svg)
        return self._figures[basename]

    @property
    def crab(self) -> str:
        return _data_uri(icon.crab_svg)

    def preload(self, src: str) -> str:
        return ""  # nothing to preload — the bytes are already in the document.

    def emit(self, out_dir: Path) -> None:
        pass  # self-contained: no sidecar files.


@dataclass
class ExternalAssets:
    """Write images as sidecar files and reference them with relative URLs."""

    referenced: set[str] = field(default_factory=set)

    def figure(self, basename: str) -> str:
        self.referenced.add(basename)
        return f"{ASSETS_SUBDIR}/{basename}"

    @property
    def crab(self) -> str:
        return f"{ASSETS_SUBDIR}/crab.svg"

    def preload(self, src: str) -> str:
        return f'<link rel="preload" as="image" href="{src}">'

    def emit(self, out_dir: Path) -> None:
        assets_dir = out_dir / ASSETS_SUBDIR
        assets_dir.mkdir(parents=True, exist_ok=True)
        (assets_dir / "crab.svg").write_text(icon.crab_svg, encoding="utf-8")
        _require_renders(self.referenced)  # all missing at once, with a fix hint
        for name in sorted(self.referenced):
            shutil.copyfile(SVG_DIR / name, assets_dir / name)
