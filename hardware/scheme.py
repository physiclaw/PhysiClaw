"""Shared output paths and filename conventions for the hardware build.

The exporters, renderer, and cache use these helpers to name and identify
the files for each procedure, assembly variant, and camera. The module
can be imported without loading the CAD kernel.
"""

from __future__ import annotations

import functools
import os
import re
from pathlib import Path
from typing import TypeGuard

REPO_ROOT = Path(__file__).resolve().parents[1]
_HW = REPO_ROOT / "hardware"
# Release preparation gives every subprocess a fresh, private output tree.
# Interactive builds retain the usual location.
OUTPUT_DIR = Path(os.environ.get("PHYSICLAW_HW_OUTPUT", _HW / "output")).resolve()
STEP_DIR = OUTPUT_DIR / "step"
BLENDER_DIR = OUTPUT_DIR / "blender"
SVG_DIR = OUTPUT_DIR / "svg"
ANNOTATION_DIR = OUTPUT_DIR / "annotations"
BOM_DIR = OUTPUT_DIR / "bom"
CACHE_DIR = OUTPUT_DIR / ".cache"
RENDER_WORK_DIR = OUTPUT_DIR / ".render-work"
PROCEDURES_DIR = _HW / "assembly" / "procedures"
CAD_PACKAGES = ("build123d", "cadquery-ocp-novtk", "shapely")
PRINT_ZIP = "physiclaw_custom_parts.zip"
PRINT_GUIDES = {"en": "3d_printed_parts_guide.txt", "zh": "3d打印零件说明.txt"}

# ── procedure-stem convention ─────────────────────────────────────────────────

# Filename convention: <family>_<NN>_<descriptor>.py (e.g. belt_20_clamp),
# NN determines the numeric order within a family.
STEM_RE = re.compile(r"^(?P<family>[a-z]+)_(?P<nn>\d+)_(?P<descriptor>.+)\Z")
# Human-readable form of STEM_RE, for error messages.
STEM_CONVENTION = "<family>_<NN>_<descriptor>"

# Dependency-order families — lower index built first. Clustering each batch
# within a family lets the in-batch geometry cache reuse the shared chain.
FAMILIES = (
    "fastener",
    "frame",
    "idler",
    "motor",
    "linear",
    "belt",
    "tapz",
    "phone",
    "board",
    "camera",
    "wire",
)
FAMILY_PRIORITY = {name: i for i, name in enumerate(FAMILIES)}


def family_of(stem: str) -> str:
    return stem.split("_", 1)[0]


# ── variants & output filenames ───────────────────────────────────────────────

VARIANTS = ("exploded", "assembled")
# Procedures can use these shortcuts or write a (variant, index) tuple directly.
NAMED_VIEW_TAGS = {
    f"{variant.upper()}_CAM{index}": (variant, index)
    for variant in VARIANTS
    for index in (0, 1)
}


def _is_camera_index(index: object) -> TypeGuard[int]:
    # Booleans can index Python lists but do not produce numeric camera filenames.
    return type(index) is int and index >= 0


def validate_view_tag(tag: object) -> tuple[str, int]:
    """Return a valid (variant, camera index) pair from a procedure declaration."""
    if isinstance(tag, tuple) and len(tag) == 2:
        variant, index = tag
        if isinstance(variant, str) and variant in VARIANTS and _is_camera_index(index):
            return variant, index
    raise ValueError(
        f"unknown view tag {tag!r}, expected a variant and a non-negative integer camera index"
    )


def variant_suffix(exploded: bool) -> str:
    return "_exploded" if exploded else "_assembled"


def step_path_for(stem: str, exploded: bool) -> Path:
    """Output path for an assembly-variant STEP export."""
    return STEP_DIR / f"{stem}{variant_suffix(exploded)}.step"


def svg_path_for(stem: str, exploded: bool, index: int | None = None) -> Path:
    """Name the SVG for a non-negative camera index. The default is camera 0."""
    if index is None:
        index = 0
    if not _is_camera_index(index):
        raise ValueError(f"expected a non-negative integer camera index, got {index!r}")
    return SVG_DIR / f"{stem}{variant_suffix(exploded)}_cam{index}.svg"


def annotation_filename(figure: str) -> str:
    """Name the path-only SVG paired with a manual figure."""
    return figure.removesuffix(".svg") + ".paths.svg"


# Regex counterparts of the builders above. Two shapes for two questions:
# the stem-anchored regexes below answer "does this name belong to stem X";
# the component-capturing parsers answer "what is this file". An annotated
# figure adds _annotated_<name> to the raw render's filename.
_ANNOTATION_NAME = r"[a-z][a-z0-9]*(?:_[a-z0-9]+)*"
# Match the decimal spelling emitted by svg_path_for. For example, cam01
# would otherwise pass the source checks but never have a file on disk.
_CAMERA_NUMBER = r"(?:0|[1-9][0-9]*)"
_SVG_BODY = rf"_(?:{'|'.join(VARIANTS)})_cam{_CAMERA_NUMBER}"
_NAME_BODY = (
    rf"(?P<stem>.+?)_(?P<variant>{'|'.join(VARIANTS)})_cam(?P<cam>{_CAMERA_NUMBER})"
)

# The annotation group is None for a raw render.
SVG_NAME_RE = re.compile(
    rf"^{_NAME_BODY}(?:_annotated_(?P<annotation>{_ANNOTATION_NAME}))?\.svg\Z"
)


@functools.cache
def raw_svg_re(stem: str) -> re.Pattern[str]:
    """``<stem>_<variant>_cam<i>.svg`` — a raw render output."""
    return re.compile(rf"^{re.escape(stem)}{_SVG_BODY}\.svg\Z")


@functools.cache
def annotated_svg_re(stem: str) -> re.Pattern[str]:
    """``<stem>_<variant>_cam<i>_annotated_<name>.svg`` — a manual figure."""
    return re.compile(
        rf"^{re.escape(stem)}{_SVG_BODY}_annotated_{_ANNOTATION_NAME}\.svg\Z"
    )
