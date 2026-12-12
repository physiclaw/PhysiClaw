"""Cache each procedure's geometry and annotated drawings in two layers.

The source layer holds both STEP variants, raw SVG views, and any requested
BOMs. Its key covers the source files used to build them, including the
delta BOM predecessor, plus the CAD toolchain and platform.

The annotation layer holds SVG paths and the manual's annotated figures.
Its key includes the annotation sources and the source manifest. This lets
annotation edits reuse geometry and raw renders.

Each layer records its file hashes in a manifest written after the files.
Restore checks the required outputs and hashes before using the entry.
The default cache directory is hardware/output/.cache.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import json
import platform
import re
import shutil
import stat
import tomllib
from collections.abc import Callable, Iterable, Iterator, Mapping
from collections.abc import Set as AbstractSet
from glob import escape
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import NamedTuple, NotRequired, TypedDict

from hardware.assembly.annotation.specs import figure_names as figure_names
from hardware.assembly.discovery import predecessor_module
from hardware.port.filesystem import (
    atomic_output,
    is_link,
    is_nonempty_file,
    remove_path,
    require_local_directory,
    sha256_file,
)
from hardware.scheme import ANNOTATION_DIR as ANNOTATION_DIR
from hardware.scheme import (
    BOM_DIR,
    CAD_PACKAGES,
    PROCEDURES_DIR,
    REPO_ROOT,
    STEM_RE,
    VARIANTS,
    annotated_svg_re,
    annotation_filename,
)
from hardware.scheme import CACHE_DIR as CACHE_DIR
from hardware.scheme import RENDER_WORK_DIR as RENDER_WORK_DIR
from hardware.scheme import STEP_DIR as STEP_DIR
from hardware.scheme import SVG_DIR as SVG_DIR
from hardware.scheme import raw_svg_re as raw_svg_re

_SOURCE_KEY = "source.key"
_ANNOTATION_KEY = "annotation.key"
_SOURCE_FORMAT = "hardware-cache-v5"


class Layer(NamedTuple):
    key: str | None
    files: dict[str, str]


# ── content hashing ──────────────────────────────────────────────────────────


def _module_source(path: Path) -> Path:
    """Python prefers a package over a sibling module of the same name."""
    init = path / "__init__.py"
    return init if init.is_file() else path.with_name(f"{path.name}.py")


def _module_to_path(mod: str) -> Path | None:
    """Resolve hardware source modules within this checkout."""
    if mod != "hardware" and not mod.startswith("hardware."):
        return None
    module = _module_source(REPO_ROOT.joinpath(*mod.split(".")))
    return module if module.is_file() else None


def _imports(path: Path, *, include_lazy: bool = True) -> frozenset[str]:
    """Read current bytes on every check, including edits that preserve mtime."""
    return _parsed_imports(path, path.read_bytes(), REPO_ROOT, include_lazy)


@functools.lru_cache(maxsize=256)
def _parsed_imports(
    path: Path, source: bytes, repo_root: Path, include_lazy: bool
) -> frozenset[str]:
    """Cache parsing only; dependency resolution and hashing remain live."""
    mods: set[str] = set()
    tree = ast.parse(source, filename=str(path))
    if not include_lazy:
        # Loading a child module executes its parents' initializers, but does
        # not request their lazy exports. Keep all other imports conservative,
        # including function-local imports that ordinary build code may call.
        tree.body = [
            node
            for node in tree.body
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            or node.name != "__getattr__"
        ]
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            module = node.module
            if node.level:
                package = list(path.relative_to(repo_root).parts[:-1])
                package = package[: len(package) - node.level + 1]
                module = ".".join(package + ([module] if module else []))
            if module:
                mods.add(module)
                # An imported name may be a submodule. Resolve its qualified
                # name too and let _module_to_path discard non-module names.
                mods.update(f"{module}.{a.name}" for a in node.names)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                mods.add(alias.name)
                # An unaliased dotted import also exposes its parent packages.
                if not alias.asname:
                    mods.update(
                        alias.name[:i] for i, c in enumerate(alias.name) if c == "."
                    )
    return frozenset(mods)


def _closure(
    *paths: Path, skip_imports: frozenset[tuple[Path, Path]] = frozenset()
) -> frozenset[Path]:
    """All project source files reachable from ``paths`` through imports."""
    seen: dict[Path, bool] = {}
    # Resolve each module once per traversal; the next check sees new/deleted files.
    resolve = functools.cache(_module_to_path)
    stack = [(p, True) for p in paths]
    while stack:
        p, include_lazy = stack.pop()
        if p in seen and (seen[p] or not include_lazy):
            continue
        # An explicit import may revisit an implicitly loaded initializer.
        # Upgrade it to include lazy exports regardless of traversal order.
        seen[p] = include_lazy
        # Python executes package initializers before importing their modules.
        for directory in p.parents:
            if directory == REPO_ROOT:
                break
            init = directory / "__init__.py"
            if init not in seen and init.is_file():
                stack.append((init, False))
        for mod in _imports(p, include_lazy=include_lazy):
            dep = resolve(mod)
            if (
                dep is not None
                and (p, dep) not in skip_imports
                and not seen.get(dep, False)
            ):
                stack.append((dep, True))
    return frozenset(seen)


def _installed_version(package: str) -> str:
    try:
        return version(package)
    except PackageNotFoundError:
        return "unknown"


def _fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _cad_toolchain() -> dict[str, str]:
    """Only CAD requirements and their locked transitive package records.

    Application/dev dependencies and project metadata do not affect CAD.
    Keep every platform variant of reachable packages, including artifact
    hashes and dependency edges, so kernel and transitive upgrades invalidate.
    Parse current bytes on each check to detect edits during a build.
    """
    project_path = REPO_ROOT / "pyproject.toml"
    lock_path = REPO_ROOT / "uv.lock"
    return _parsed_cad_toolchain(project_path.read_bytes(), lock_path.read_bytes())


class _Dependency(TypedDict):
    name: str


_LockedPackage = TypedDict(
    "_LockedPackage",
    {
        "name": str,
        "dependencies": NotRequired[list[_Dependency]],
        "optional-dependencies": NotRequired[dict[str, list[_Dependency]]],
    },
)


@functools.lru_cache(maxsize=8)
def _parsed_cad_toolchain(project_source: bytes, lock_source: bytes) -> dict[str, str]:
    """Reuse TOML parsing only for identical contents, never mtime or size."""
    project = tomllib.loads(project_source.decode("utf-8"))
    groups = project.get("dependency-groups", {})

    def requirements(group: str, visiting: frozenset[str] = frozenset()) -> list[str]:
        if group in visiting:
            raise ValueError(f"Cyclic dependency group: {group}")
        if group not in groups:
            raise ValueError(f"Missing CAD dependency group: {group}")
        result = []
        for item in groups[group]:
            if isinstance(item, str):
                result.append(item.strip())
            else:
                result.extend(requirements(item["include-group"], visiting | {group}))
        return result

    cad = sorted(requirements("cad"))
    lock = tomllib.loads(lock_source.decode("utf-8"))
    # The cache key includes lockfile fields that dependency traversal never reads.
    packages: dict[str, list[_LockedPackage]] = {}
    for package in lock.get("package", []):
        packages.setdefault(package["name"], []).append(package)
    pending = [re.split(r"[\s\[<>=!~;@]", req, maxsplit=1)[0] for req in cad]
    selected = {}
    while pending:
        name = re.sub(r"[-_.]+", "-", pending.pop()).lower()
        if name in selected:
            continue
        if name not in packages:
            raise ValueError(f"Missing CAD lock record: {name}")
        records = packages[name]
        selected[name] = records
        for record in records:
            pending.extend(dep["name"] for dep in record.get("dependencies", []))
            # Extras can add CAD dependencies (e.g. an alternate exporter).
            for deps in record.get("optional-dependencies", {}).values():
                pending.extend(dep["name"] for dep in deps)
    return {
        "pyproject.toml (CAD requirements)": _fingerprint(cad),
        "uv.lock (CAD dependencies)": _fingerprint(selected),
    }


def _source_dependencies(stem: str) -> tuple[frozenset[Path], str | None]:
    # Exclude only the dispatcher's annotation imports. A procedure or BOM
    # can still depend directly on a drawing helper.
    assembly = REPO_ROOT / "hardware/assembly"
    inputs = {
        assembly / name
        for name in ("build_procedures.py", "bom.py", "cache.py")
        if (assembly / name).is_file()
    }
    annotation_imports = frozenset(
        (assembly / caller, assembly / module)
        for caller in ("build_procedures.py", "cache.py")
        for module in ("annotation/generator.py", "annotation/specs.py")
    )
    # The delta BOM imports its predecessor dynamically.
    previous = predecessor_module(stem, directory=PROCEDURES_DIR)
    if previous is not None:
        inputs.add(_module_source(PROCEDURES_DIR / previous.rsplit(".", 1)[-1]))
    files = _closure(
        _module_source(PROCEDURES_DIR / stem), *inputs, skip_imports=annotation_imports
    )
    return files, previous


def source_key(stem: str) -> str:
    """Hash the same inputs used to explain geometry and BOM cache misses."""
    return _source_snapshot(stem)[0]


def _annotation_files() -> frozenset[Path]:
    annotation = REPO_ROOT / "hardware/assembly/annotation"
    return _closure(
        *(_module_source(annotation / name) for name in ("generator", "specs"))
    )


def _annotation_inputs() -> dict[str, str]:
    return _file_inputs(_annotation_files())


def annotation_key(stem: str = "") -> str:
    """Hash the annotation sources shared by all procedures."""
    return _fingerprint(_annotation_inputs())


def illustration_key(stem: str, *, inputs_key: str | None = None) -> str:
    """Bind generated drawings to the exact source layer and annotation inputs."""
    source = _read_layer(stem, _SOURCE_KEY)
    return _drawing_key(source, annotation_key() if inputs_key is None else inputs_key)


def _drawing_key(source: Layer, inputs_key: str) -> str:
    # The file hashes distinguish rerenders with unchanged source keys.
    payload = json.dumps(source, sort_keys=True) + inputs_key
    return hashlib.sha256(payload.encode()).hexdigest()


def _shown(path: Path) -> str:
    return (
        path.relative_to(REPO_ROOT).as_posix()
        if path.is_relative_to(REPO_ROOT)
        else str(path)
    )


def _file_inputs(paths: Iterable[Path]) -> dict[str, str]:
    return {_shown(p): sha256_file(p) for p in paths}


def _source_inputs(stem: str) -> dict[str, str]:
    files, previous = _source_dependencies(stem)
    return {
        **_file_inputs(files),
        **_cad_toolchain(),
        **{f"{name} version": _installed_version(name) for name in CAD_PACKAGES},
        "cache format": _SOURCE_FORMAT,
        "delta BOM predecessor": previous or "empty assembly",
        "Python version": platform.python_version(),
        "platform": platform.platform(),
    }


def _source_snapshot(stem: str) -> tuple[str, dict[str, str]]:
    inputs = _source_inputs(stem)
    return _fingerprint(inputs), inputs


def _annotation_snapshot(stem: str) -> tuple[str, dict[str, str]]:
    source = _read_layer(stem, _SOURCE_KEY)
    inputs = _annotation_inputs()
    key = _drawing_key(source, _fingerprint(inputs))
    return key, {
        **inputs,
        **{_shown(_entry(stem) / name): sha for name, sha in source.files.items()},
        "geometry source key": source.key or "missing",
    }


def _changed_inputs(
    previous: Mapping[str, str], current: Mapping[str, str]
) -> list[str]:
    changes = []
    for name in sorted(previous.keys() | current.keys()):
        if name not in previous:
            changes.append(f"input added: {name}")
        elif name not in current:
            changes.append(f"input removed: {name}")
        elif previous[name] != current[name]:
            changes.append(f"input changed: {name}")
    return changes or ["build input key changed"]


def _miss(reasons: list[str] | None, *messages: str) -> bool:
    if reasons is not None:
        reasons.extend(messages)
    return False


def _missing_manifest(stem: str, key_file: str) -> str:
    path = _entry(stem) / key_file
    try:
        status = "invalid or unreadable" if path.exists() else "missing"
    except OSError:
        status = "invalid or unreadable"
    return f"cache manifest {status}: {_shown(path)}"


# ── store / restore / prune ──────────────────────────────────────────────────


def _entry(stem: str) -> Path:
    return CACHE_DIR / stem


def _dest_dir(name: str) -> Path:
    if name.endswith(".paths.svg"):
        return ANNOTATION_DIR
    return {".step": STEP_DIR, ".svg": SVG_DIR, ".md": BOM_DIR}[Path(name).suffix]


def check_output_directories() -> None:
    """Reject links at the roots of the assembly output directories."""
    for directory in (STEP_DIR, SVG_DIR, ANNOTATION_DIR, BOM_DIR):
        require_local_directory(directory)


# Layer membership — one predicate per layer, shared by store (which old
# files to drop), restore (which to copy back), and the completeness checks.
def _is_source(
    stem: str, name: str, *, want_bom: bool = True, want_delta: bool = True
) -> bool:
    """``name`` belongs to ``stem``'s source layer (.step / raw .svg / BOM)."""
    return (
        name in {f"{stem}_{v}.step" for v in VARIANTS}
        or bool(raw_svg_re(stem).match(name))
        or (want_bom and name == f"{stem}.md")
        or (want_delta and name == f"{stem}_delta.md")
    )


def _is_annotation(stem: str, name: str) -> bool:
    """``name`` belongs to ``stem``'s generated annotation layer."""
    if name.endswith(".paths.svg"):
        name = name.removesuffix(".paths.svg") + ".svg"
    return annotated_svg_re(stem).fullmatch(name) is not None


def _svgs(stem: str, pat: re.Pattern[str]) -> list[Path]:
    return [p for p in SVG_DIR.glob(f"{escape(stem)}_*_cam*.svg") if pat.match(p.name)]


def _step_and_bom_paths(
    stem: str, *, want_bom: bool = True, want_delta: bool = True
) -> Iterator[Path]:
    for variant in VARIANTS:
        yield STEP_DIR / f"{stem}_{variant}.step"
    if want_bom:
        yield BOM_DIR / f"{stem}.md"
    if want_delta:
        yield BOM_DIR / f"{stem}_delta.md"


def _source_outputs(
    stem: str, *, want_bom: bool = True, want_delta: bool = True
) -> list[Path]:
    """``.step`` + raw ``.svg`` + BOM ``.md`` for ``stem`` currently on disk."""
    paths = _step_and_bom_paths(stem, want_bom=want_bom, want_delta=want_delta)
    return [p for p in paths if p.exists(follow_symlinks=False)] + _svgs(
        stem, raw_svg_re(stem)
    )


def _annotation_outputs(stem: str) -> list[Path]:
    return _svgs(stem, annotated_svg_re(stem)) + [
        p
        for p in ANNOTATION_DIR.glob(f"{escape(stem)}_*_cam*.paths.svg")
        if _is_annotation(stem, p.name)
    ]


def _temporary_outputs(stem: str) -> Iterator[Path]:
    """Yield possible staging paths for exports and cache restores."""
    for output in _step_and_bom_paths(stem):
        yield output.with_suffix(".tmp")
        yield output.with_suffix(output.suffix + ".tmp")

    for directory in (SVG_DIR, ANNOTATION_DIR):
        for path in directory.glob(f"{escape(stem)}_*_cam*.tmp"):
            # Export replaces .svg with .tmp, while restore appends .tmp.
            name = path.name.removesuffix(".tmp").removesuffix(".svg") + ".svg"
            if directory == ANNOTATION_DIR:
                if name.endswith(".paths.svg") and _is_annotation(stem, name):
                    yield path
            elif raw_svg_re(stem).match(name) or annotated_svg_re(stem).match(name):
                yield path


def clear_transients(stem: str) -> None:
    """Discard interrupted work without invalidating complete outputs."""
    check_output_directories()
    # Never follow a linked work root into another build's checkpoints.
    if is_link(RENDER_WORK_DIR):
        remove_path(RENDER_WORK_DIR)
    else:
        for variant in VARIANTS:
            remove_path(RENDER_WORK_DIR / f"{stem}_{variant}")
    for f in _temporary_outputs(stem):
        # Use unlink so an unexpected directory and its contents stay intact.
        f.unlink(missing_ok=True)


def clear_outputs(stem: str) -> None:
    """Remove all outputs for one step, including any stale views."""
    clear_transients(stem)
    for path in _source_outputs(stem) + _annotation_outputs(stem):
        remove_path(path)


def _restore(files: Iterable[tuple[Path, str]]) -> None:
    check_output_directories()
    for f, sha in files:
        if not is_nonempty_file(f):
            raise RuntimeError(f"Cached artifact changed before restore: {f}")
        restored = _dest_dir(f.name) / f.name
        with atomic_output(restored, suffix=restored.suffix + ".tmp") as staged:
            shutil.copy2(f, staged)
            if sha256_file(staged) != sha:
                raise RuntimeError(f"Cached artifact changed during restore: {f}")


def invalid_output(files: Mapping[str, str]) -> str | None:
    """Return the first missing, unreadable or modified output."""
    for name, digest in files.items():
        path = _dest_dir(name) / name
        try:
            if not is_nonempty_file(path) or sha256_file(path) != digest:
                return name
        except OSError:
            return name
    return None


def verify_output_files(files: Mapping[str, str]) -> None:
    if (name := invalid_output(files)) is not None:
        raise RuntimeError(f"Missing or invalid restored output: {name}")


def verify_outputs(
    stem: str,
    source: str,
    annotations: str,
    *,
    want_bom: bool,
    want_delta: bool,
) -> None:
    """Check the published files against both manifests at the end of a build."""
    layer = _read_layer(stem, _SOURCE_KEY)
    drawing_key, figures = _read_layer(stem, _ANNOTATION_KEY)
    if layer.key != source or drawing_key != _drawing_key(layer, annotations):
        raise RuntimeError(f"Cached manifests changed during the run; rebuild {stem}")
    requested = {
        name: digest
        for name, digest in layer.files.items()
        if _is_source(stem, name, want_bom=want_bom, want_delta=want_delta)
    }
    if figures.keys() != annotation_outputs_for(stem):
        raise RuntimeError(f"Cached figures changed during the run; rebuild {stem}")
    verify_output_files(requested | figures)


def _store_layer(
    stem: str,
    *,
    key_file: str,
    snapshot: Callable[[str], tuple[str, dict[str, str]]],
    expected_key: str | None = None,
    belongs: Callable[[str], bool],
    outputs: Iterable[Path],
) -> None:
    """Replace one layer and publish its manifest only after verifying every copy.

    An interrupted write leaves a missing manifest or mismatched file hashes,
    so the next build will regenerate the layer.
    """
    check_output_directories()
    key_value, fingerprints = snapshot(stem)
    if expected_key is not None and key_value != expected_key:
        raise RuntimeError(f"Build inputs changed before caching: {stem}")
    entry = _entry(stem)
    # Releases deliberately share CACHE_DIR via a directory link. Each
    # individual entry must be local before we delete or replace its files.
    if is_link(entry) or entry.is_file():
        remove_path(entry)
    entry.mkdir(parents=True, exist_ok=True)
    for f in entry.iterdir():
        if f.name == key_file or belongs(f.name):
            remove_path(f)
    files: dict[str, str] = {}
    for f in outputs:
        if not is_nonempty_file(f):
            raise RuntimeError(f"Invalid build artifact: {f}")
        dest = entry / f.name
        digest = sha256_file(f)
        shutil.copy2(f, dest)
        if sha256_file(dest) != digest:
            raise RuntimeError(f"Artifact changed while caching: {f}")
        files[f.name] = digest
    if snapshot(stem) != (key_value, fingerprints):
        raise RuntimeError(f"Build inputs changed while caching: {stem}")
    (entry / key_file).write_text(
        json.dumps({"key": key_value, "files": files, "inputs": fingerprints}),
        encoding="utf-8",
    )


class _Manifest(TypedDict):
    key: str
    files: dict[str, str]
    inputs: dict[str, str]


def _read_manifest(stem: str, key_file: str) -> _Manifest | None:
    """Read the cache key, file hashes and diagnostic inputs together."""
    p = _entry(stem) / key_file
    try:
        if is_link(p.parent) or not is_nonempty_file(p):
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        key, files, inputs = data["key"], data["files"], data["inputs"]
    except (ValueError, KeyError, TypeError, OSError, RecursionError):
        return None
    if not isinstance(key, str) or not isinstance(files, dict):
        return None
    if not isinstance(inputs, dict) or not all(
        isinstance(v, str) for v in inputs.values()
    ):
        return None
    for name, sha in files.items():
        if (
            Path(name).name != name
            or not isinstance(sha, str)
            or not re.fullmatch(r"[a-f0-9]{64}", sha)
        ):
            return None
    return _Manifest(key=key, files=files, inputs=inputs)


def _read_layer(stem: str, key_file: str) -> Layer:
    """Only the key and file hashes identify an artifact layer."""
    manifest = _read_manifest(stem, key_file)
    return Layer(manifest["key"], manifest["files"]) if manifest else Layer(None, {})


def _entry_intact(
    stem: str, files: Mapping[str, str], reasons: list[str] | None = None
) -> bool:
    """Every manifested file is present in the entry with its recorded hash.
    The expensive check (it reads each stored file), so callers run the cheap
    key/manifest checks first and only reach here on a key match."""
    entry = _entry(stem)
    for name, sha in files.items():
        p = entry / name
        try:
            info = p.lstat()
            if stat.S_ISLNK(info.st_mode):
                return _miss(reasons, f"cached artifact is a symlink: {_shown(p)}")
            if not stat.S_ISREG(info.st_mode):
                return _miss(reasons, f"cached artifact missing: {_shown(p)}")
            if info.st_size == 0 or sha256_file(p) != sha:
                return _miss(reasons, f"cached artifact damaged: {_shown(p)}")
        except FileNotFoundError:
            return _miss(reasons, f"cached artifact missing: {_shown(p)}")
        except OSError:
            return _miss(reasons, f"cached artifact unreadable: {_shown(p)}")
    return True


def store_source(
    stem: str,
    *,
    expected_key: str | None = None,
    want_bom: bool = True,
    want_delta: bool = True,
) -> None:
    """Replace ``stem``'s source layer (.step / raw .svg / .md) + source key."""
    _store_layer(
        stem,
        key_file=_SOURCE_KEY,
        snapshot=_source_snapshot,
        expected_key=expected_key,
        belongs=lambda n: _is_source(stem, n),
        outputs=_source_outputs(stem, want_bom=want_bom, want_delta=want_delta),
    )


def store_annotations(stem: str, *, expected_annotation_key: str | None = None) -> None:
    """Replace ``stem``'s annotation paths, manual figures and annotation key."""
    _store_layer(
        stem,
        key_file=_ANNOTATION_KEY,
        snapshot=_annotation_snapshot,
        expected_key=illustration_key(stem, inputs_key=expected_annotation_key)
        if expected_annotation_key is not None
        else None,
        belongs=lambda n: _is_annotation(stem, n),
        outputs=_annotation_outputs(stem),
    )


def source_cached(
    stem: str,
    *,
    want_bom: bool,
    want_delta: bool = False,
    expected_svgs: AbstractSet[str] | None = None,
    expected_key: str | None = None,
    reasons: list[str] | None = None,
) -> bool:
    """Check the source key, required outputs, and hashes of stored files.

    When expected_svgs is supplied, the recorded views must match exactly.
    Both STEP variants and any requested BOMs must also be present.
    """
    manifest = _read_manifest(stem, _SOURCE_KEY)
    if manifest is None:
        return _miss(reasons, _missing_manifest(stem, _SOURCE_KEY))
    if manifest["key"] != (source_key(stem) if expected_key is None else expected_key):
        if reasons is not None:
            reasons.extend(_changed_inputs(manifest["inputs"], _source_inputs(stem)))
        return False
    files = manifest["files"]
    paths = _step_and_bom_paths(stem, want_bom=want_bom, want_delta=want_delta)
    required = {path.name for path in paths}
    if expected_svgs is not None:
        required.update(expected_svgs)
    missing = required - files.keys()
    if missing:
        return _miss(
            reasons,
            *(f"cached output not recorded: {name}" for name in sorted(missing)),
        )
    unexpected = sorted(
        name
        for name in files
        if not _is_source(stem, name)
        or (
            expected_svgs is not None
            and name.endswith(".svg")
            and name not in expected_svgs
        )
    )
    if unexpected:
        return _miss(
            reasons, *(f"unexpected cached artifact: {name}" for name in unexpected)
        )
    return _entry_intact(stem, files, reasons)


def annotation_outputs_for(stem: str) -> set[str]:
    """Expected final figures and their path-only intermediates."""
    names = figure_names(stem)
    return names | {annotation_filename(name) for name in names}


def annotations_cached(stem: str, *, reasons: list[str] | None = None) -> bool:
    """True only if the annotation key and every generated file hash match.
    A stem with no annotated figures records an empty set."""
    manifest = _read_manifest(stem, _ANNOTATION_KEY)
    if manifest is None:
        return _miss(reasons, _missing_manifest(stem, _ANNOTATION_KEY))
    key, inputs = _annotation_snapshot(stem)
    if manifest["key"] != key:
        if reasons is not None:
            reasons.extend(_changed_inputs(manifest["inputs"], inputs))
        return False
    return _annotations_intact(stem, manifest["files"], reasons)


def _annotations_intact(
    stem: str, files: Mapping[str, str], reasons: list[str] | None = None
) -> bool:
    expected = annotation_outputs_for(stem)
    if files.keys() != expected:
        return _miss(
            reasons,
            *(
                f"annotation output missing: {name}"
                for name in sorted(expected - files.keys())
            ),
            *(
                f"unexpected annotation output: {name}"
                for name in sorted(files.keys() - expected)
            ),
        )
    return _entry_intact(stem, files, reasons)


def restore_source(
    stem: str, *, want_bom: bool = True, want_delta: bool | None = None
) -> None:
    """Restore STEP files, raw SVGs and the requested BOMs.

    If omitted, ``want_delta`` takes the value of ``want_bom``.
    """
    if want_delta is None:
        want_delta = want_bom
    key, files = _read_layer(stem, _SOURCE_KEY)
    if key != source_key(stem):
        raise RuntimeError(f"Source cache changed before restore: {stem}")
    _restore(
        (_entry(stem) / name, sha)
        for name, sha in files.items()
        if _is_source(stem, name, want_bom=want_bom, want_delta=want_delta)
    )


def restore_annotations(stem: str) -> None:
    key, files = _read_layer(stem, _ANNOTATION_KEY)
    if key != illustration_key(stem):
        raise RuntimeError(f"Drawing cache changed before restore: {stem}")
    _restore(
        (_entry(stem) / name, sha)
        for name, sha in files.items()
        if _is_annotation(stem, name)
    )


def prune(valid_stems: Iterable[str]) -> int:
    """Drop obsolete procedure entries, leaving unrelated directories alone."""
    if not CACHE_DIR.is_dir():
        return 0
    check_output_directories()
    valid = set(valid_stems)
    removed = 0
    for entry in CACHE_DIR.iterdir():
        if entry.name in valid or not STEM_RE.fullmatch(entry.name):
            continue
        if not is_link(entry):
            if not entry.is_dir():
                continue
            # The cache can be shared. A nonempty directory needs a hardware
            # cache manifest before we can identify it as an obsolete entry.
            if any(entry.iterdir()) and not any(
                (entry / key).is_file() for key in (_SOURCE_KEY, _ANNOTATION_KEY)
            ):
                continue
        remove_path(entry)
        clear_outputs(entry.name)
        removed += 1
    return removed
