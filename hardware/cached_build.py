"""Validate and restore a complete warm build before importing the CAD dispatcher.

The receipt records the views checked by a successful ordinary build. It is
only a completeness hint: source keys and artifact contents are checked again
on every run. Any miss returns to the normal dispatcher and its CAD checks.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from typing import TypedDict

from hardware import buildlog
from hardware.assembly import cache
from hardware.assembly.discovery import list_procedures
from hardware.build_lock import locked_main
from hardware.port.filesystem import is_nonempty_file, staged_file
from hardware.port.processes import CancellationEvent
from hardware.scheme import OUTPUT_DIR

RECEIPT = "complete-build.json"
RECEIPT_SCHEMA = 2


class _Step(TypedDict):
    key: str
    svgs: list[str]


@dataclass(frozen=True)
class _Entry:
    source: cache.Layer
    annotations: cache.Layer

    @property
    def files(self) -> dict[str, str]:
        return {
            name: sha
            for name, sha in (self.source.files | self.annotations.files).items()
            if not name.endswith(".md")
        }

    def unchanged(self, stem: str) -> bool:
        return (
            cache._read_layer(stem, cache._SOURCE_KEY) == self.source
            and cache._read_layer(stem, cache._ANNOTATION_KEY) == self.annotations
        )


def _check_cancelled() -> None:
    if CancellationEvent().is_set():
        raise KeyboardInterrupt


def _read_receipt() -> dict[str, _Step] | None:
    path = cache.CACHE_DIR / RECEIPT
    try:
        if not is_nonempty_file(path):
            return None
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None
    if (
        not isinstance(receipt, dict)
        or type(receipt.get("schema")) is not int
        or receipt["schema"] != RECEIPT_SCHEMA
    ):
        return None
    raw_steps = receipt.get("steps")
    if not isinstance(raw_steps, dict) or raw_steps.keys() != set(list_procedures()):
        return None
    steps: dict[str, _Step] = {}
    for stem, step in raw_steps.items():
        if not isinstance(step, dict):
            return None
        key, svgs = step.get("key"), step.get("svgs")
        if not isinstance(key, str) or not isinstance(svgs, list):
            return None
        pattern = cache.raw_svg_re(stem)
        if not all(isinstance(name, str) and pattern.fullmatch(name) for name in svgs):
            return None
        if len(svgs) != len(set(svgs)):
            return None
        steps[stem] = {"key": key, "svgs": svgs}
    return steps


def _record_build(
    checked_views: Mapping[str, AbstractSet[str]], source_keys: Mapping[str, str]
) -> bool:
    """Record the dispatcher's verified view declarations, never infer completeness."""
    if (
        checked_views.keys() != set(list_procedures())
        or source_keys.keys() != checked_views.keys()
    ):
        return False
    steps: dict[str, _Step] = {}
    for stem, views in checked_views.items():
        _check_cancelled()
        key = source_keys[stem]
        if cache.source_key(stem) != key or not cache.source_cached(
            stem, expected_key=key, expected_svgs=views, want_bom=False
        ):
            return False
        steps[stem] = {"key": key, "svgs": sorted(views)}
    path = cache.CACHE_DIR / RECEIPT
    try:
        with staged_file(path) as staged:
            receipt = {"schema": RECEIPT_SCHEMA, "steps": steps}
            staged.write_text(json.dumps(receipt), encoding="utf-8")
        return True
    except OSError:
        # The receipt is optional; its failure must not undo a successful build.
        return False


def _cached_plan() -> tuple[dict[str, _Step], str, dict[str, _Entry]] | None:
    steps = _read_receipt()
    if steps is None:
        return None
    annotation_key = cache.annotation_key()
    plan = {}
    for stem, step in steps.items():
        _check_cancelled()
        entry = _Entry(
            cache._read_layer(stem, cache._SOURCE_KEY),
            cache._read_layer(stem, cache._ANNOTATION_KEY),
        )
        if (
            entry.source.key != step["key"]
            or entry.annotations.key != cache._drawing_key(entry.source, annotation_key)
            or cache.source_key(stem) != step["key"]
            or not cache._annotations_intact(stem, entry.annotations.files)
            or not cache.source_cached(
                stem,
                expected_key=step["key"],
                expected_svgs=set(step["svgs"]),
                want_bom=False,
            )
            or not entry.unchanged(stem)
        ):
            return None
        plan[stem] = entry
    return steps, annotation_key, plan


def _restore(plan: Mapping[str, _Entry]) -> None:
    cache.check_output_directories()
    for stem, entry in plan.items():
        _check_cancelled()
        if not entry.unchanged(stem):
            raise RuntimeError(
                f"Cached manifests changed during the run; rebuild {stem}"
            )
        files = entry.files
        existing = cache._source_outputs(stem) + cache._annotation_outputs(stem)
        expected = {cache._dest_dir(name) / name for name in files}
        if set(existing) == expected and cache.invalid_output(files) is None:
            cache.clear_transients(stem)
        else:
            cache.clear_outputs(stem)
            cache._restore(
                (cache._entry(stem) / name, sha) for name, sha in files.items()
            )


@locked_main
def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(add_help=False)
    buildlog.add_arguments(parser)
    args, other = parser.parse_known_args(argv)
    eligible = not other
    started = time.monotonic()
    hit = _cached_plan() if eligible else None
    if hit is None:
        # Bind the checked views to the sources present before CAD imports/run.
        # An edit during the ordinary build must not seed a receipt for other code.
        source_keys = (
            {stem: cache.source_key(stem) for stem in list_procedures()}
            if eligible
            else {}
        )
        from hardware.assembly import build_procedures

        rc = build_procedures.main(argv)
        if rc == 0 and eligible:
            views = {
                stem: build_procedures.expected_svg_names(stem) for stem in source_keys
            }
            _record_build(views, source_keys)
        return rc

    steps, annotation_key, plan = hit
    with (
        buildlog.command(
            f"Hardware build / {len(steps)} assemblies",
            args,
            name="build",
            output_dir=OUTPUT_DIR,
        ),
        buildlog.step("Reuse cached assemblies"),
    ):
        cache.prune(steps)
        _restore(plan)
        for stem, step in steps.items():
            _check_cancelled()
            if cache.source_key(stem) != step["key"]:
                raise RuntimeError(
                    f"Build inputs changed during the run; rebuild {stem}"
                )
            if not plan[stem].unchanged(stem):
                raise RuntimeError(
                    f"Cached manifests changed during the run; rebuild {stem}"
                )
            cache.verify_output_files(plan[stem].files)
        if cache.annotation_key() != annotation_key:
            raise RuntimeError("Annotation inputs changed during the run; rebuild")
        if set(list_procedures()) != set(steps):
            raise RuntimeError("Procedures changed during the run; rebuild")
        total = len(steps)
        buildlog.event(
            "build_summary",
            f"{total}/{total} assemblies have complete cached outputs",
            status="success",
            total=total,
            complete=total,
            cached=total,
            reannotated=0,
            rebuilt=0,
            retries=0,
            failed_outputs=0,
            failed_batches=0,
            step_files=len(list(cache.STEP_DIR.glob("*.step"))),
            svg_files=len(list(cache.SVG_DIR.glob("*.svg"))),
            duration_s=round(time.monotonic() - started, 3),
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
