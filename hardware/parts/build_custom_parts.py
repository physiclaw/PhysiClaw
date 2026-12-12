"""Build the 3D-print package for the custom (SLS/MJF) parts.

Exports every custom part as a STEP file and bundles them with English and
Chinese parts manifests into a single zip:

    hardware/output/print_3d/physiclaw_custom_parts.zip

One STEP per unique design; the print quantity is baked into the ``_xN``
filename suffix and listed in the manifests. Run from the repo root::

    uv run --group cad python -m hardware.parts.build_custom_parts
"""

from __future__ import annotations

import argparse
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Literal, NamedTuple, TypedDict

from hardware import buildlog
from hardware.build_lock import locked_main
from hardware.parts.catalog import CUSTOM_PARTS as CUSTOM_PARTS
from hardware.port.filesystem import require_local_directory, staged_file
from hardware.scheme import OUTPUT_DIR, PRINT_GUIDES, PRINT_ZIP

OUT_DIR = OUTPUT_DIR / "print_3d"
ZIP_PATH = OUT_DIR / PRINT_ZIP

type _Language = Literal["en", "zh"]


class _ManifestRow(NamedTuple):
    filename: str
    qty: int
    name_en: str
    name_zh: str


# Per-language manifest strings. Process and material are separate lines.
class _Manifest(TypedDict):
    title: str
    process: str
    material: str
    color: str
    units: str
    intro: str
    qty_note: str
    cols: tuple[str, str, str]
    total: str
    unit: str


_MANIFEST: dict[_Language, _Manifest] = {
    "en": {
        "title": "PhysiClaw — Custom 3D-printed parts",
        "process": "Process:  Selective Laser Sintering (SLS) or Multi Jet Fusion (MJF)",
        "material": "Material: PA12 nylon (or equivalent)",
        "color": "Color:    Black",
        "units": "Units:    millimeters (mm)",
        "intro": "Print one STEP per row, in the quantity shown.",
        "qty_note": "The _xN suffix in each filename is how many to print (e.g. _x2 = print 2).",
        "cols": ("STEP file", "Qty", "Part"),
        "total": "Total",
        "unit": "pieces",
    },
    "zh": {
        "title": "PhysiClaw — 定制 3D 打印件",
        "process": "打印工艺：选择性激光烧结（SLS）或多射流熔融（MJF）",
        "material": "材料：PA12 尼龙（或同等材料）",
        "color": "颜色：黑色",
        "units": "尺寸单位：毫米（mm）",
        "intro": "每个 STEP 文件按表中数量打印。",
        "qty_note": "文件名末尾的 _xN 表示打印数量（例如 _x2 表示打印 2 个）。",
        "cols": ("STEP 文件", "数量", "零件"),
        "total": "合计",
        "unit": "件",
    },
}


def _manifest(rows: Sequence[_ManifestRow], lang: _Language) -> str:
    """Single-language parts manifest (file · qty · name). The name is the last
    column so a CJK name (double-width) never throws off the file/qty columns."""
    m = _MANIFEST[lang]
    c_file, c_qty, c_name = m["cols"]
    file_width = max([len(c_file), *(len(row.filename) for row in rows)])
    head = f"{c_file:<{file_width}}  {c_qty:>3}  {c_name}"
    out = [
        m["title"],
        "",
        m["process"],
        m["material"],
        m["color"],
        m["units"],
        "",
        m["intro"],
        m["qty_note"],
        "",
        head,
        "-" * len(head),
    ]
    total = 0
    for row in rows:
        name = row.name_en if lang == "en" else row.name_zh
        out.append(f"{row.filename:<{file_width}}  {row.qty:>3}  {name}")
        total += row.qty
    out += ["-" * len(head), f"{m['total']:<{file_width}}  {total:>3}  {m['unit']}"]
    return "\n".join(out) + "\n"


def build() -> Path:
    """Export each custom part to STEP and write the zip. Returns the zip path."""
    require_local_directory(OUT_DIR)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[_ManifestRow] = []
    with staged_file(ZIP_PATH) as staged_zip:
        with zipfile.ZipFile(staged_zip, "w", zipfile.ZIP_DEFLATED) as zf:
            for cls, qty, en, zh in CUSTOM_PARTS:
                part = cls(qty=qty)
                path = part.output_path()
                step = staged_zip.parent / f"physiclaw_{path.name}"
                with buildlog.step(path.stem):
                    part.export(path=step)
                zf.write(step, arcname=step.name)
                rows.append(_ManifestRow(step.name, qty, en, zh))
                buildlog.event(
                    "part_packaged",
                    step.name,
                    level="debug",
                    filename=step.name,
                    quantity=qty,
                    name_en=en,
                    name_zh=zh,
                )
            for lang in _MANIFEST:
                zf.writestr(PRINT_GUIDES[lang], _manifest(rows, lang))
    total = sum(row.qty for row in rows)
    buildlog.event(
        "package_written",
        str(ZIP_PATH),
        level="debug",
        path=str(ZIP_PATH),
        designs=len(rows),
        pieces=total,
    )
    return ZIP_PATH


@locked_main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    buildlog.add_arguments(parser)
    args = parser.parse_args(argv)
    with buildlog.command(
        "Hardware print package", args, name="print", output_dir=ZIP_PATH
    ) as run:
        build()
        run.summary = f"{len(CUSTOM_PARTS)} designs, {sum(qty for _, qty, _, _ in CUSTOM_PARTS)} pieces"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
