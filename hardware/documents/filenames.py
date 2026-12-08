"""Bilingual filenames shared by document builders and release packaging."""

from pathlib import Path

MANUALS = {"en": "physiclaw_manual.html", "zh": "physiclaw装配手册.html"}
SOURCING = {"en": "sourcing_guide.html", "zh": "physiclaw采购指南.html"}

# The drawing PDFs are published individually, so their release filenames use ASCII.
DRAWINGS = {
    "en": "physiclaw_extrusion_drawing_en.html",
    "zh": "physiclaw_extrusion_drawing_zh.html",
}
DRAWING_PDFS = {
    lang: str(Path(name).with_suffix(".pdf")) for lang, name in DRAWINGS.items()
}
