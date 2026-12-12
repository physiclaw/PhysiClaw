"""Check that hardware sources agree before building CAD models or documents.

Check procedure names and declared views, annotated figures, manual page
references, vendor part IDs, and the extrusion cut list. The checks read
Python declarations and document data without loading the CAD kernel.
Camera lists can depend on the assembly variant, so the renderer checks
camera indices at build time.

Run from the repository root with make hw-check. A finding gives exit code 1.
"""

from __future__ import annotations

import argparse
import ast
import math
import sys
from collections.abc import Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from importlib.util import resolve_name
from pathlib import Path

from hardware import buildlog
from hardware.assembly.annotation.specs import FIGURES
from hardware.documents import BuildError
from hardware.documents.bom.loader import (
    bom_row_findings,
    read_bom_rows,
    validate_purchasing_rows,
)
from hardware.documents.common import manual_version
from hardware.documents.dimensions import resolve_dimensions
from hardware.documents.drawing.extrusion_parts import cut_list
from hardware.documents.manual.assets import HAND_FIGURES
from hardware.documents.manual.pages import CONTENT_DIR, load_chapter
from hardware.documents.manual.schema import validate_page_links
from hardware.documents.manual.types import Page
from hardware.documents.sourcing import VENDOR_FILES, load_sourcing_data
from hardware.documents.sourcing.loader import load_optional_tools
from hardware.documents.sourcing.rows import resolve_columns, sync_vendor_ids
from hardware.scheme import (
    FAMILY_PRIORITY,
    NAMED_VIEW_TAGS,
    PROCEDURES_DIR,
    STEM_CONVENTION,
    STEM_RE,
    SVG_NAME_RE,
    validate_view_tag,
)

# ── procedures ────────────────────────────────────────────────────────────────

type _Views = set[tuple[str, int]] | None  # None selects every camera.
type _ViewIndex = Mapping[str, AbstractSet[tuple[str, int]] | None]
_BASE_MODULE = "hardware.assembly.base"
_BASE_ASSEMBLY = f"{_BASE_MODULE}.BaseAssembly"
_PROCEDURE_PACKAGE = "hardware.assembly.procedures"


@dataclass(frozen=True)
class _ProcedureClass:
    bases: tuple[str, ...]
    # An absent assignment inherits the parent's views. An explicit
    # `views = None` is an ast.Constant that selects all cameras.
    views: ast.expr | None
    view_tags: Mapping[str, tuple[str, int]]


def _parse_views(
    node: ast.expr,
    view_tags: Mapping[str, tuple[str, int]],
    where: str,
    findings: list[str],
) -> _Views:
    """Read a literal views declaration, reporting malformed or duplicate tags."""
    if isinstance(node, ast.Constant) and node.value is None:
        return None
    if not isinstance(node, ast.List):
        findings.append(f"{where}: views is not a plain list literal")
        return None
    views: list[tuple[str, int]] = []
    for elt in node.elts:
        if isinstance(elt, ast.Name):
            if elt.id not in view_tags:
                findings.append(f"{where}: unknown view name {elt.id}")
                continue
            tag = view_tags[elt.id]
        elif isinstance(elt, ast.Tuple):
            try:
                tag = ast.literal_eval(elt)
            except (ValueError, SyntaxError):
                findings.append(f"{where}: unreadable views entry")
                continue
        else:
            findings.append(f"{where}: unreadable views entry")
            continue
        try:
            views.append(validate_view_tag(tag))
        except ValueError as exc:
            findings.append(f"{where}: {exc}")
    unique = set(views)
    if len(unique) != len(views):
        findings.append(f"{where}: duplicate view tags")
    return unique


def _views_expression(node: ast.ClassDef) -> ast.expr | None:
    """Return the last assigned value. An annotation alone does not override it."""
    for stmt in reversed(node.body):
        if isinstance(stmt, ast.Assign):
            targets, value = stmt.targets, stmt.value
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            targets, value = [stmt.target], stmt.value
        else:
            continue
        if any(isinstance(t, ast.Name) and t.id == "views" for t in targets):
            return value
    return None


def _procedure_classes(path: Path) -> dict[str, _ProcedureClass]:
    """Resolve base classes and view shortcuts using imports without loading CAD."""
    module = f"{_PROCEDURE_PACKAGE}.{path.stem}"
    names = {"BaseAssembly": _BASE_ASSEMBLY}
    view_tags = NAMED_VIEW_TAGS.copy()
    classes = {}
    for node in ast.parse(path.read_bytes(), filename=str(path)).body:
        if isinstance(node, ast.ImportFrom):
            source = resolve_name(
                "." * node.level + (node.module or ""), _PROCEDURE_PACKAGE
            )
            for alias in node.names:
                local = alias.asname or alias.name
                names[local] = f"{source}.{alias.name}"
                if source == _BASE_MODULE and alias.name in NAMED_VIEW_TAGS:
                    view_tags[local] = NAMED_VIEW_TAGS[alias.name]
                else:
                    view_tags.pop(local, None)
        elif isinstance(node, ast.ClassDef):
            bases = tuple(
                names[base.id]
                for base in node.bases
                if isinstance(base, ast.Name) and base.id in names
            )
            name = f"{module}.{node.name}"
            names[node.name] = name
            classes[name] = _ProcedureClass(
                bases, _views_expression(node), view_tags.copy()
            )
    return classes


def check_procedures() -> tuple[list[str], dict[str, _Views]]:
    """Validate procedure modules and resolve inherited views by procedure stem."""
    findings: list[str] = []
    modules: dict[str, dict[str, _ProcedureClass]] = {}
    for path in sorted(PROCEDURES_DIR.glob("*.py")):
        if path.stem.startswith("_"):
            continue
        m = STEM_RE.fullmatch(path.stem)
        if not m or m["family"] not in FAMILY_PRIORITY:
            findings.append(
                f"procedures: {path.name} doesn't match "
                f"{STEM_CONVENTION}.py with a known family"
            )
            continue
        try:
            modules[path.stem] = _procedure_classes(path)
        except (ImportError, OSError, SyntaxError) as exc:
            findings.append(f"procedures: {path.name}: {exc}")

    # Resolve subclasses only after their parent. File order need not match
    # inheritance order, and unrelated procedures can use the same class name.
    resolved: dict[str, _Views] = {_BASE_ASSEMBLY: None}
    while True:
        previous = len(resolved)
        for stem, classes in modules.items():
            for name, cls in classes.items():
                if name in resolved:
                    continue
                parent = next((base for base in cls.bases if base in resolved), None)
                if parent is None:
                    continue
                if cls.views is None:
                    resolved[name] = resolved[parent]
                else:
                    where = f"procedures: {stem}.py {name.rsplit('.', 1)[-1]}"
                    resolved[name] = _parse_views(
                        cls.views, cls.view_tags, where, findings
                    )
        if len(resolved) == previous:
            break

    views_by_stem: dict[str, _Views] = {}
    for stem, classes in modules.items():
        assemblies = [name for name in classes if name in resolved]
        if len(assemblies) != 1:
            findings.append(
                f"procedures: {stem}.py defines {len(assemblies)} assembly classes "
                f"(need exactly 1)"
            )
            continue
        views_by_stem[stem] = resolved[assemblies[0]]
    return findings, views_by_stem


def _view_declared(
    views: AbstractSet[tuple[str, int]] | None, variant: str, cam: int
) -> bool:
    return views is None or (variant, cam) in views


# ── generated annotations ─────────────────────────────────────────────────────


def check_annotations(
    views_by_stem: _ViewIndex,
) -> tuple[list[str], set[str]]:
    """Validate generated figures against the procedure views, without CAD."""
    findings = []
    generated_figures = set()
    for filename, figure in sorted(FIGURES.items()):
        view = figure.view
        m = SVG_NAME_RE.fullmatch(view + ".svg")
        if not m or m["annotation"] is not None:
            findings.append(f"annotation: {view!r} must name a procedure view")
            continue
        if filename != figure.filename or not SVG_NAME_RE.fullmatch(filename):
            findings.append(f"annotation: {filename!r} is not a valid figure filename")
            continue
        stem, variant, cam = m["stem"], m["variant"], int(m["cam"])
        if stem not in views_by_stem:
            findings.append(f"annotation: {view} names unknown procedure {stem!r}")
        elif not _view_declared(views_by_stem[stem], variant, cam):
            findings.append(
                f"annotation: {view} targets {variant}_cam{cam}, which {stem} doesn't declare in views"
            )
        if figure.crop is not None and (
            len(figure.crop) != 4
            or any(
                type(v) not in (int, float) or not math.isfinite(v) for v in figure.crop
            )
            or figure.crop[2] <= 0
            or figure.crop[3] <= 0
        ):
            findings.append(f"annotation: {view} has an invalid crop")
        generated_figures.add(filename)
    return findings, generated_figures


# ── manual content ────────────────────────────────────────────────────────────


def load_content() -> tuple[list[str], dict[str, list[Page]]]:
    """Parse every ``content/*.json`` once for both content checks. Returns
    (validation findings, pages keyed by filename)."""
    findings: list[str] = []
    pages_by_file: dict[str, list[Page]] = {}
    try:
        manual_version()
    except BuildError as exc:
        findings.append(f"manual: {exc}")
    for path in sorted(CONTENT_DIR.glob("*.json")):
        try:
            pages_by_file[path.name] = load_chapter(path)
        except (BuildError, OSError) as exc:
            findings.append(f"manual: {exc}")
    try:
        validate_page_links(pages_by_file)
    except BuildError as exc:
        findings.append(f"manual: {exc}")
    return findings, pages_by_file


def _figure_refs(pages: object) -> set[str]:
    """Every ``src``/``render`` string ending in .svg, recursively."""
    refs: set[str] = set()

    def walk(value: object) -> None:
        if isinstance(value, dict):
            for key, child in value.items():
                if (
                    key in ("src", "render")
                    and isinstance(child, str)
                    and child.endswith(".svg")
                ):
                    refs.add(child)
                else:
                    walk(child)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(pages)
    return refs


def check_manual(
    views_by_stem: _ViewIndex,
    generated_figures: AbstractSet[str],
    pages_by_file: Mapping[str, list[Page]],
) -> list[str]:
    findings: list[str] = []
    hand = set(HAND_FIGURES)  # SVGs the manual builder writes itself
    for filename, pages in pages_by_file.items():
        for ref in sorted(_figure_refs(pages)):
            if ref in hand:
                continue
            m = SVG_NAME_RE.fullmatch(ref)
            if not m or m["stem"] not in views_by_stem:
                findings.append(
                    f"manual: {filename} references {ref!r}, which is neither "
                    f"a procedure render nor a hand figure"
                )
                continue
            stem, variant, cam = (
                m["stem"],
                m["variant"],
                int(m["cam"]),
            )
            if not _view_declared(views_by_stem[stem], variant, cam):
                findings.append(
                    f"manual: {filename} references {ref!r}, but {stem} "
                    f"doesn't declare {variant}_cam{cam} in views"
                )
                continue
            if m["annotation"] is None:
                continue
            base = f"{stem}_{variant}_cam{cam}.svg"
            if ref not in generated_figures:
                findings.append(
                    f"manual: {filename} references annotated figure {ref!r}, "
                    f"but it has no declared annotation for {base}"
                )
    return findings


# ── sourcing ──────────────────────────────────────────────────────────────────


def load_purchasing_bom() -> tuple[list[str], list[object]]:
    """Check the purchasing list independently of the manual's page structure."""
    rows: list[object] = []
    try:
        rows = read_bom_rows()
        validate_purchasing_rows(rows, "bom.json")
    except BuildError as exc:
        return [f"bom: {exc}"], rows
    return [], rows


def check_sourcing(rows: Sequence[object]) -> list[str]:
    """Check optional tools and join each vendor file to the purchasing list."""
    findings = [f"sourcing: {finding}" for finding in bom_row_findings(rows)]
    try:
        load_optional_tools()
    except BuildError as exc:
        findings.append(f"sourcing: {exc}")
    row_ids = [
        row["part_id"]
        for row in rows
        if isinstance(row, dict)
        and isinstance(row.get("part_id"), str)
        and row["part_id"]
    ]
    for lang, vendor_file in VENDOR_FILES.items():
        try:
            entries = load_sourcing_data(vendor_file, missing_ok=False)
            ordered, absent, stale = sync_vendor_ids(
                row_ids, entries, source=vendor_file.name
            )
            if not absent and not stale:
                resolve_columns(
                    resolve_dimensions(ordered, source=str(vendor_file)), lang
                )
        except BuildError as exc:
            findings.append(f"sourcing [{lang}]: {exc}")
            continue
        if stale:
            findings.append(
                f"sourcing: {vendor_file.name} has stale part_id(s) with no BOM "
                f"row: {', '.join(sorted(stale))}"
            )
        if absent:
            findings.append(
                f"sourcing: BOM part_id(s) missing from {vendor_file.name}: "
                f"{', '.join(sorted(absent))} (run `python -m hardware sourcing --lang {lang} --scaffold`)"
            )
    return findings


# ── extrusions ────────────────────────────────────────────────────────────────


def check_extrusions(rows: Sequence[object]) -> list[str]:
    """Check that both language editions of each extrusion spec match its cut length."""
    try:
        cut_list(row for row in rows if isinstance(row, dict))
    except BuildError as exc:
        return [f"extrusions: {exc}"]
    return []


# ── entry point ───────────────────────────────────────────────────────────────


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    buildlog.add_arguments(parser)
    args = parser.parse_args(argv)
    with buildlog.command("Hardware check", args, name="check") as run:
        with buildlog.step("Check consistency"):
            proc_findings, views_by_stem = check_procedures()
            annotation_findings, generated_figures = check_annotations(views_by_stem)
            content_findings, pages_by_file = load_content()
            bom_findings, rows = load_purchasing_bom()
            findings = (
                proc_findings
                + annotation_findings
                + content_findings
                + bom_findings
                + check_manual(views_by_stem, generated_figures, pages_by_file)
                + check_sourcing(rows)
                + check_extrusions(rows)
            )
        if findings:
            for finding in findings:
                buildlog.event("consistency_error", finding, level="error")
            run.exit_code = 1
            run.summary = f"{len(findings)} consistency findings"
        else:
            n_figures = len(FIGURES)
            run.summary = "All checks passed"
            run.details.append(
                f"{len(views_by_stem)} procedures, {n_figures} annotated figures; manual, sourcing and extrusions consistent"
            )
        return run.exit_code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
