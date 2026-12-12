"""Procedure metadata without importing CAD models.

Owns discovery, family ordering, batching and delta-BOM predecessors. Both
execution and cache dependency tracking use these rules; dynamic predecessor
selection must not live only inside the BOM writer.
"""

from itertools import groupby
from pathlib import Path

from hardware.scheme import (
    FAMILY_PRIORITY,
    PROCEDURES_DIR,
    STEM_CONVENTION,
    STEM_RE,
    family_of,
)


def list_procedures() -> list[str]:
    """Return procedure stems ordered by family, then numeric step, then name.

    Ignore files starting with an underscore. Reject invalid procedure names
    and empty builds so a missing source directory cannot trigger pruning.
    """
    keyed = []
    bad: list[str] = []
    for path in PROCEDURES_DIR.glob("*.py"):
        if path.stem.startswith("_"):
            continue
        m = STEM_RE.match(path.stem)
        if not m or m["family"] not in FAMILY_PRIORITY:
            bad.append(path.name)
            continue
        keyed.append((FAMILY_PRIORITY[m["family"]], int(m["nn"]), path.stem))
    if bad:
        raise ValueError(
            f"procedure file(s) {sorted(bad)} don't match "
            f"{STEM_CONVENTION}.py with a family from "
            f"hardware.scheme.FAMILIES; rename them (or prefix with '_' "
            f"to exclude)"
        )
    if not keyed:
        raise RuntimeError(f"No assembly procedures found in {PROCEDURES_DIR}")
    keyed.sort()
    return [stem for *_, stem in keyed]


def _batches(batch_size: int) -> list[list[str]]:
    """Family-clustered chunks of up to ``batch_size``, dependency order."""
    out: list[list[str]] = []
    for _, group in groupby(list_procedures(), key=family_of):
        stems = list(group)
        for i in range(0, len(stems), batch_size):
            out.append(stems[i : i + batch_size])
    return out


def predecessor_module(
    module_name: str, *, directory: Path | None = None
) -> str | None:
    """Return the module with the nearest lower step number in the same family.

    Return None for an unrecognized stem or the first step in a family.
    This ordering defines the baseline for a delta BOM.
    """
    stem = module_name.rsplit(".", 1)[-1]
    m = STEM_RE.match(stem)
    if not m:
        return None
    family, nn = m["family"], int(m["nn"])
    candidates: list[tuple[int, str]] = []
    directory = PROCEDURES_DIR if directory is None else directory
    for path in directory.glob(f"{family}_*.py"):
        cm = STEM_RE.match(path.stem)
        if not cm:
            continue
        cnn = int(cm["nn"])
        if cnn < nn:
            candidates.append((cnn, path.stem))
    if not candidates:
        return None
    prior_stem = max(candidates)[1]
    return f"hardware.assembly.procedures.{prior_stem}"
