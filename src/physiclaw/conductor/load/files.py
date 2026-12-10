"""Read pack manifests and playbook documents for the compiler and installer."""

from pathlib import Path
from typing import TypedDict, TypeGuard

from physiclaw.common import paths
from physiclaw.common.pack_format import (
    PACK_FILENAME,
    PLAYBOOK_FILENAME,
    PLAYBOOK_SUFFIX,
    RESERVED_PACK_DIRS,
    own_name,
    playbook_file,
)
from physiclaw.common.placeholders import placeholder_values
from physiclaw.common.text import read_text
from physiclaw.conductor.spec.manifest import check_manifest_keys, check_manifest_meta
from physiclaw.conductor.spec.model import PlaybookError
from physiclaw.conductor.spec.specfile import bind, load_yaml, yaml_loader


def pack_path(root: Path, path: Path, error_cls: type[ValueError]) -> Path:
    """Resolve a pack member without following a link outside the pack.

    The selected root may itself be a symlink. Internal links are allowed;
    a member cannot expand that root's read or write boundary.
    """
    try:
        resolved = path.resolve()
        if resolved.is_relative_to(root.resolve()):
            return resolved
    except (OSError, RuntimeError, ValueError) as e:
        raise error_cls(f"invalid pack path: {path}") from e
    raise error_cls(f"pack path resolves outside the pack: {path}")


def load_pack_doc(
    app: str,
    error_cls: type[ValueError],
    *,
    root: Path | None = None,
    values: dict[str, str] | None = None,
) -> dict[str, object] | None:
    """`playbooks/<app>/APP.yml`, the manifest, loaded and
    top-checked: a mapping with only the known sections, no unpopulated
    template placeholders — or empty, which is a valid manifest (the
    file is the pack marker; every section is optional). None when the
    file doesn't exist (not a pack). Section contents are validated by
    their owners (`pages.py`, `model.py`) — this is just the shared
    front door."""
    root = paths.pack_root(app) if root is None else root
    path = root / PACK_FILENAME
    resolved = pack_path(root, path, error_cls)
    if not path.exists():
        return None
    data = load_yaml(
        read_text(resolved), error_cls, where=f"{app}/{PACK_FILENAME}", values=values
    )
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise error_cls(f"{app}/{PACK_FILENAME} must be a YAML mapping")
    check_manifest_keys(data, app, error_cls)
    check_manifest_meta(data, app, path.parent.name, error_cls)
    return data


def load_playbook_docs(
    app: str,
    error_cls: type[ValueError],
    root: Path | None = None,
    values: dict[str, str] | None = None,
) -> tuple[dict[str, object], dict[str, str]]:
    """Return parsed playbook documents and per-file errors keyed by playbook ID.

    An entry takes its directory name. Other playbooks beside its PLAYBOOK.yml use
    entry.name IDs. A bad file or a misplaced file or directory is reported
    separately, so valid siblings remain available. Draft names beginning with a
    dot or underscore are skipped.

    A caller loading several documents can supply the pack root and previously read
    installation values.
    """
    root = paths.pack_root(app) if root is None else root
    name_check = bind(error_cls)[3]
    if values is None:
        try:
            values = placeholder_values()
        except ValueError as e:
            raise error_cls(str(e)) from e
    docs: dict[str, object] = {}
    errors: dict[str, str] = {}

    def read(playbook: str, path: Path, role: str) -> None:
        """Store the parsed document under its playbook ID or record the validation or
        read error for that ID.
        """
        where = f"{app}/{playbook_file(playbook)}"
        try:
            name_check(own_name(playbook), f"{where}: {role}")
            resolved = pack_path(root, path, error_cls)
            data = load_yaml(read_text(resolved), error_cls, where=where, values=values)
            if not isinstance(data, dict):
                raise error_cls(
                    f"{where} must be a YAML mapping (name, description, enabled, "
                    "inputs, route)"
                )
        except Exception as e:  # broad: exclude the file, never the pack
            errors[playbook] = str(e) or type(e).__name__
            return
        docs[playbook] = data

    for stray in paths.leaf_files(root, PLAYBOOK_SUFFIX):
        if stray.name != PACK_FILENAME:
            errors[stray.name] = (
                f"{app}/{stray.name}: a playbook is a folder — move it to "
                f"{stray.stem}/{PLAYBOOK_FILENAME}"
            )
    for folder in paths.leaf_dirs(root):
        name = folder.name
        if name in RESERVED_PACK_DIRS:
            continue
        try:
            pack_path(root, folder, error_cls)
        except ValueError as e:
            errors[name] = str(e)
            continue
        path = folder / PLAYBOOK_FILENAME
        if not path.is_file():
            errors[name] = (
                f"{app}/{name}/: a folder with no {PLAYBOOK_FILENAME} is not a playbook"
            )
            continue
        read(name, path, "entry folder name")
        for sibling in paths.leaf_files(folder, PLAYBOOK_SUFFIX):
            if sibling.name != PLAYBOOK_FILENAME:
                read(f"{name}.{sibling.stem}", sibling, "playbook file name")
        for sub in paths.leaf_dirs(folder):
            if sub.name not in RESERVED_PACK_DIRS:
                # Keyed by the offending PATH, as the pack-level stray is:
                # a playbook of the same name may be valid beside it, and
                # must not be reported invalid in its place.
                errors[f"{name}/{sub.name}/"] = (
                    f"{app}/{name}/{sub.name}/: what an entry runs is a file "
                    f"beside its {PLAYBOOK_FILENAME} — "
                    f"{playbook_file(f'{name}.{sub.name}')}"
                )
    return docs, errors


class TemplateManifest(TypedDict, total=False):
    app: object
    description: object
    # YAML reads unquoted TRUE and FALSE as booleans.
    placeholders: dict[object, dict[str, object]] | None


def _valid_template_manifest(data: dict[object, object]) -> TypeGuard[TemplateManifest]:
    spec = data.get("placeholders")
    return spec is None or (
        isinstance(spec, dict)
        and all(
            isinstance(fields, dict) and all(isinstance(key, str) for key in fields)
            for fields in spec.values()
        )
    )


def read_template_manifest(src: Path) -> TemplateManifest:
    """A template pack's APP.yml, loaded RAW (its `<<TOKEN>>`s still
    in place) for `playbooks install` — name/description plus the
    `placeholders:` spec map that drives the prompts. {} when absent;
    loud PlaybookError on bad YAML or a malformed `placeholders:`
    section, so install fails BEFORE it mutates anything."""
    path = src / PACK_FILENAME
    resolved = pack_path(src, path, PlaybookError)
    if not path.exists():
        return {}
    try:
        data = yaml_loader.load(read_text(resolved))
    except Exception as e:  # loader errors are not confined to YAMLError
        raise PlaybookError(f"{path}: invalid YAML: {e or type(e).__name__}") from e
    if data is None:
        return {}
    if not isinstance(data, dict) or not all(isinstance(key, str) for key in data):
        raise PlaybookError(f"{path} must be a YAML mapping with string keys")
    if not _valid_template_manifest(data):
        raise PlaybookError(
            f"{path}: `placeholders` must map TOKEN -> {{description, example}}"
        )
    return data
