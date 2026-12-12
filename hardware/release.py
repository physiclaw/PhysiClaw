"""Prepare, verify and publish hardware releases through one guarded path.

Preparation uses validated CAD cache entries in a private output tree. Publishing
accepts only a verified bundle from the current clean, pushed main commit. Uploads
stay in a draft until their SHA-256 checksums match the local bundle.
"""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Iterable, Mapping
from importlib.metadata import version as package_version
from pathlib import Path
from typing import NotRequired, TypedDict, TypeGuard

from hardware import buildlog
from hardware.build_lock import locked_main
from hardware.documents.filenames import DRAWING_PDFS
from hardware.documents.filenames import DRAWINGS as DRAWINGS
from hardware.documents.filenames import MANUALS as MANUALS
from hardware.documents.filenames import SOURCING as SOURCING
from hardware.documents.pdf import render_pdf
from hardware.port import filesystem
from hardware.port.desktop import find_browser
from hardware.release_bundle import (
    ASSETS,
    DOCUMENTS,
    FRAME_STEP,
    FRAME_ZIP,
    MANIFEST,
    PRINT_ZIP,
    ReleaseError,
    document_files,
    require_artifact,
    validate_assets,
    write_zip,
)
from hardware.release_bundle import (
    MANUAL_ZIP as MANUAL_ZIP,
)
from hardware.release_bundle import (
    SOURCING_ZIP as SOURCING_ZIP,
)
from hardware.scheme import CACHE_DIR, CAD_PACKAGES, REPO_ROOT

# This location is deliberately independent of the subprocess output override.
RELEASE_DIR = REPO_ROOT / "hardware" / "output" / "release"
digest = filesystem.sha256_file


class _Manifest(TypedDict):
    schema: int
    version: str
    commit: str
    sources: str
    toolchain: dict[str, str]
    python: str
    artifacts: dict[str, str]


def _is_manifest(value: object) -> TypeGuard[_Manifest]:
    if not isinstance(value, dict) or type(value.get("schema")) is not int:
        return False
    if not all(
        isinstance(value.get(key), str) and value[key]
        for key in ("version", "commit", "sources", "python")
    ):
        return False
    for key in ("toolchain", "artifacts"):
        entries = value.get(key)
        if not isinstance(entries, dict) or not all(
            isinstance(item, str) and item for item in entries.values()
        ):
            return False
    return all(name in value["toolchain"] for name in CAD_PACKAGES)


def validate_version(value: str) -> str:
    if not re.fullmatch(
        r"(?:0|[1-9][0-9]*)\.(?:0|[1-9][0-9]*)(?:\.(?:0|[1-9][0-9]*))?", value
    ):
        raise ReleaseError("Set HW_VERSION to X.Y or X.Y.Z (numeric components only)")
    return value


def tag_for(version: str) -> str:
    return f"physiclaw-hardware-v{validate_version(version)}"


def run(*args: str, timeout: int = 120) -> str:
    return buildlog.run_process(
        args, cwd=REPO_ROOT, timeout=timeout, merge_stderr=False
    ).strip()


def source_digest() -> str:
    """Hash tracked AND untracked non-ignored inputs, including filenames."""
    # NUL-delimited filenames are binary data: preserve whitespace and CR/LF bytes.
    names = buildlog.run_process(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
        cwd=REPO_ROOT,
        timeout=120,
        merge_stderr=False,
        text=False,
    )
    h = hashlib.sha256()
    for name in sorted(set(names.split(b"\0")) - {b""}):
        path = REPO_ROOT / os.fsdecode(name)
        if path.is_symlink() or not path.is_file():
            raise ReleaseError(f"Source is missing or a symlink: {name!r}")
        h.update(name + b"\0" + digest(path).encode() + b"\0")
    return h.hexdigest()


def _stage(output: Path, *args: str) -> None:
    env = {**os.environ, "PHYSICLAW_HW_OUTPUT": str(output)}
    with buildlog.step(args[0]):
        buildlog.run_process(
            [sys.executable, "-m", "hardware", *args, "--log-format", "json"],
            cwd=REPO_ROOT,
            env=env,
        )


def run_tests() -> None:
    env = {**os.environ, "PYTHONUTF8": "1"}
    # Cancellation tests must not signal the enclosing release workflow.
    env.pop("PHYSICLAW_HW_CANCEL_FILE", None)
    with buildlog.step("Hardware tests"):
        buildlog.run_process(
            [sys.executable, "-m", "pytest", "tests/hardware", "-q"],
            cwd=REPO_ROOT,
            env=env,
            timeout=600,
        )


def prepare(version: str) -> Path:
    tag = tag_for(version)
    destination = RELEASE_DIR / tag
    if destination.exists():
        verify(version)
        buildlog.event(
            "release_reused", "Reusing verified release", path=str(destination)
        )
        return destination
    chrome = find_browser()
    if chrome is None:
        raise ReleaseError(
            "Release preparation requires Chrome/Chromium for both PDF editions"
        )
    # Presence is insufficient: browser launch permissions or a broken install
    # can prevent printing. Detect that before spending time on CAD rendering.
    with tempfile.TemporaryDirectory(prefix="physiclaw-pdf-preflight-") as tmp:
        if not render_pdf(
            "<!DOCTYPE html><html><body>Hardware PDF preflight</body></html>",
            Path(tmp) / "probe.pdf",
            chrome,
        ):
            raise ReleaseError(
                "Chrome could not render the preflight PDF; check browser launch permissions"
            )
    sources = source_digest()
    commit = run("git", "rev-parse", "HEAD")
    run_tests()
    RELEASE_DIR.mkdir(parents=True, exist_ok=True)
    # Share only the validated cache; the CLI holds its output tree lock.
    # All restored/generated artifacts and packaging remain private.
    with tempfile.TemporaryDirectory(prefix=".prepare-", dir=RELEASE_DIR) as tmp:
        work = Path(tmp)
        output, bundle = work / "output", work / "bundle"
        bundle.mkdir()
        output.mkdir()
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        filesystem.link_directory(CACHE_DIR, output / ".cache")
        try:
            for args in (
                ("check",),
                # Release documents use the authored purchasing list; per-step
                # BOMs are not packaged. Requiring them would reject otherwise
                # valid STEP/SVG caches populated by ordinary builds.
                ("build",),
                ("print",),
                ("manual", "--pdf"),
                ("sourcing",),
                ("drawing", "--pdf"),
                ("check",),
            ):
                _stage(output, *args)
        finally:
            buildlog.retain_logs(output / "logs")
        print_zip = output / "print_3d" / PRINT_ZIP
        require_artifact(print_zip, root=output)
        shutil.copyfile(print_zip, bundle / PRINT_ZIP)
        write_zip(bundle / FRAME_ZIP, output / "step", [output / "step" / FRAME_STEP])
        for name, required in DOCUMENTS.items():
            write_zip(bundle / name, output, document_files(output, required))
        for pdf in DRAWING_PDFS.values():
            shutil.copyfile(output / "drawing" / pdf, bundle / pdf)
        validate_assets(bundle)
        if source_digest() != sources or run("git", "rev-parse", "HEAD") != commit:
            raise ReleaseError(
                "Sources changed during the build; discard and prepare again"
            )
        manifest: _Manifest = {
            "schema": 1,
            "version": version,
            "commit": commit,
            "sources": sources,
            "toolchain": {name: package_version(name) for name in CAD_PACKAGES},
            "python": sys.version,
            "artifacts": {name: digest(bundle / name) for name in sorted(ASSETS)},
        }
        (bundle / MANIFEST).write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )
        bundle.rename(destination)
    buildlog.event(
        "release_prepared", "Release prepared and verified", path=str(destination)
    )
    return destination


def verify(version: str) -> tuple[Path, _Manifest]:
    bundle = RELEASE_DIR / tag_for(version)
    require_artifact(bundle / MANIFEST)
    try:
        manifest: object = json.loads((bundle / MANIFEST).read_text(encoding="utf-8"))
    except (ValueError, OSError) as exc:
        raise ReleaseError(f"Unreadable release manifest: {exc}") from exc
    if (
        not _is_manifest(manifest)
        or manifest["schema"] != 1
        or manifest["version"] != version
    ):
        raise ReleaseError("Wrong release manifest schema or version")
    if (
        manifest["commit"] != run("git", "rev-parse", "HEAD")
        or manifest["sources"] != source_digest()
    ):
        raise ReleaseError(
            "Bundle was built from different sources; prepare a new bundle"
        )
    hashes = manifest["artifacts"]
    if hashes.keys() != ASSETS:
        raise ReleaseError(
            "Manifest does not contain exactly the required release assets"
        )
    if {p.name for p in bundle.iterdir()} != ASSETS | {MANIFEST}:
        raise ReleaseError("Bundle contains missing or unexpected files")
    for name, sha in hashes.items():
        require_artifact(bundle / name)
        if digest(bundle / name) != sha:
            raise ReleaseError(f"Artifact changed after preparation: {name}")
    validate_assets(bundle)
    return bundle, manifest


def _git_state(version: str) -> tuple[str, str, str]:
    tag = tag_for(version)
    if run("git", "branch", "--show-current") != "main":
        raise ReleaseError("Hardware publishing requires the main branch")
    if run("git", "status", "--porcelain", "--untracked-files=all"):
        raise ReleaseError("Working tree is dirty; commit and push before publishing")
    commit = run("git", "rev-parse", "HEAD")
    refs = run(
        "git",
        "ls-remote",
        "origin",
        "refs/heads/main",
        f"refs/tags/{tag}",
        f"refs/tags/{tag}^{{}}",
    )
    remote = dict(line.split()[::-1] for line in refs.splitlines())
    if remote.get("refs/heads/main") != commit:
        raise ReleaseError(
            "HEAD differs from live origin/main; push or update main first"
        )
    if any(name.startswith("refs/tags/") for name in remote):
        raise ReleaseError(f"Remote tag already exists: {tag}")
    if run("git", "tag", "--list", tag):
        raise ReleaseError(f"Local tag already exists: {tag}")
    origin = run("git", "remote", "get-url", "origin")
    match = re.fullmatch(
        r"(?:git@([^:]+):|https://([^/]+)/)([^/]+/[^/]+?)(?:\.git)?", origin
    )
    if not match:
        raise ReleaseError("origin must be a GitHub SSH or HTTPS repository URL")
    host, slug = match[1] or match[2], match[3]
    return commit, host, slug


class _ReleaseAsset(TypedDict):
    name: str
    state: str
    size: int
    digest: NotRequired[str | None]
    id: NotRequired[int]
    updated_at: NotRequired[str]


class _RemoteRelease(TypedDict):
    id: int
    tag_name: str
    draft: bool
    prerelease: bool
    target_commitish: str
    assets: list[_ReleaseAsset]


def _is_release_asset(value: object) -> TypeGuard[_ReleaseAsset]:
    return (
        isinstance(value, dict)
        and isinstance(value.get("name"), str)
        and isinstance(value.get("state"), str)
        and type(value.get("size")) is int
        and isinstance(value.get("digest"), str | None)
        and ("id" not in value or type(value["id"]) is int)
        and ("updated_at" not in value or isinstance(value["updated_at"], str))
    )


def _is_remote_release(value: object) -> TypeGuard[_RemoteRelease]:
    return (
        isinstance(value, dict)
        and type(value.get("id")) is int
        and isinstance(value.get("tag_name"), str)
        and isinstance(value.get("draft"), bool)
        and isinstance(value.get("prerelease"), bool)
        and isinstance(value.get("target_commitish"), str)
        and isinstance(value.get("assets"), list)
        and all(_is_release_asset(asset) for asset in value["assets"])
    )


def _release(
    repo: str, tag: str, release_id: int | str | None = None
) -> _RemoteRelease | None:
    host, slug = repo.split("/", 1)
    args = ["gh", "api", "--hostname", host]
    if release_id is None:
        # The by-tag endpoint does not find unpublished drafts. A failed
        # auth/network request must remain an error, never evidence of absence.
        args += [
            f"repos/{slug}/releases?per_page=100",
            "--paginate",
            "--jq",
            f'.[] | select(.tag_name == "{tag}")',
        ]
    else:
        args += [f"repos/{slug}/releases/{release_id}"]
    result = run(*args)
    if not result:
        return None
    try:
        remote: object = json.loads(result)
    except ValueError as exc:
        raise ReleaseError(f"Unreadable GitHub release for {tag}: {exc}") from exc
    if not _is_remote_release(remote):
        raise ReleaseError(f"Invalid GitHub release data for {tag}")
    return remote


def _check_draft(remote: Mapping[str, object], tag: str, commit: str) -> None:
    if (
        remote.get("draft") is not True
        or remote.get("tag_name") != tag
        or remote.get("target_commitish") != commit
    ):
        raise ReleaseError(
            "Existing release must be an unpublished draft of this exact commit; "
            "inspect it before retrying"
        )


def preflight(version: str) -> tuple[str, str, _RemoteRelease | None]:
    commit, host, slug = _git_state(version)
    repo, tag = f"{host}/{slug}", tag_for(version)
    remote = _release(repo, tag)
    if remote is not None:
        _check_draft(remote, tag, commit)
    return commit, repo, remote


def _check_assets(
    remote: _RemoteRelease, bundle: Path, *, complete: bool = False
) -> dict[str, _ReleaseAsset]:
    assets = {asset["name"]: asset for asset in remote["assets"]}
    expected = ASSETS | {MANIFEST}
    if (
        len(assets) != len(remote["assets"])
        or not assets.keys() <= expected
        or (complete and assets.keys() != expected)
    ):
        raise ReleaseError("Draft asset set differs from the verified bundle")
    for name, asset in assets.items():
        if (
            asset["state"] != "uploaded"
            or asset["size"] != (bundle / name).stat().st_size
        ):
            raise ReleaseError(
                f"Draft artifact is incomplete or has the wrong size: {name}"
            )
        if asset.get("digest") and asset["digest"] != f"sha256:{digest(bundle / name)}":
            raise ReleaseError(f"Uploaded artifact checksum mismatch: {name}")
    return assets


def _verify_downloads(
    repo: str, tag: str, bundle: Path, assets: Iterable[_ReleaseAsset]
) -> int:
    """Check the bytes of assets for which GitHub supplied no SHA-256 digest."""
    names = [asset["name"] for asset in assets if not asset.get("digest")]
    if not names:
        return 0
    with tempfile.TemporaryDirectory(prefix="physiclaw-release-check-") as tmp:
        for name in names:
            run(
                "gh",
                "release",
                "download",
                tag,
                "--repo",
                repo,
                "--pattern",
                name,
                "--dir",
                tmp,
                timeout=600,
            )
            downloaded = Path(tmp) / name
            require_artifact(downloaded)
            if digest(downloaded) != digest(bundle / name):
                raise ReleaseError(f"Uploaded artifact checksum mismatch: {name}")
    return len(names)


type _AssetSignature = tuple[str, int | None, int, str, str | None, str | None]


def _asset_signature(remote: _RemoteRelease) -> Counter[_AssetSignature]:
    # Preserve duplicate counts while ignoring order and download statistics.
    return Counter(
        (
            asset["name"],
            asset.get("id"),
            asset["size"],
            asset["state"],
            asset.get("digest"),
            asset.get("updated_at"),
        )
        for asset in remote["assets"]
    )


def _confirm_publication(
    repo: str, tag: str, commit: str, verified: _RemoteRelease
) -> None:
    """Read back the public release, its assets, and the actual Git tag."""
    published = _release(repo, tag, "latest")
    if (
        published is None
        or published.get("id") != verified["id"]
        or published.get("tag_name") != tag
        or published.get("draft") is not False
        or published.get("prerelease") is not False
        or published.get("target_commitish") != commit
        or _asset_signature(published) != _asset_signature(verified)
    ):
        raise ReleaseError(
            "Published latest release does not match the verified draft and assets; "
            "inspect GitHub before retrying"
        )
    host, slug = repo.split("/", 1)
    tagged_commit = run(
        "gh",
        "api",
        "--hostname",
        host,
        f"repos/{slug}/commits/refs/tags/{tag}",
        "--jq",
        ".sha",
    )
    if tagged_commit != commit:
        raise ReleaseError("Published Git tag points to a different commit")


def publish(version: str) -> None:
    bundle, manifest = verify(version)
    commit, repo, remote = preflight(version)
    if commit != manifest["commit"]:
        raise ReleaseError("HEAD changed after bundle verification")
    tag = tag_for(version)
    if remote is None:
        run(
            "gh",
            "release",
            "create",
            tag,
            "--repo",
            repo,
            "--draft",
            "--target",
            commit,
            "--title",
            f"PhysiClaw hardware v{version}",
            "--notes",
            f"Bilingual assembly manual, sourcing guide, extrusion drawings and custom STEP parts.\n\nSource commit: {commit}\nArtifact SHA-256 checksums and build provenance: manifest.json.",
        )
        remote = _release(repo, tag)
        if remote is None:
            raise ReleaseError(
                "Created draft could not be found; inspect it before retrying"
            )
        _check_draft(remote, tag, commit)
    assets = _check_assets(remote, bundle)
    # Check every retained asset before making any changes to an existing draft.
    downloads = _verify_downloads(repo, tag, bundle, assets.values())
    missing = sorted((ASSETS | {MANIFEST}) - assets.keys())
    release_id = remote["id"]
    if missing:
        retained = _asset_signature(remote)
        buildlog.event(
            "release_upload",
            f"Upload {len(missing)} missing assets",
            retained=len(assets),
            missing=missing,
        )
        # On failure, leave the draft. Retrying uploads only missing assets.
        run(
            "gh",
            "release",
            "upload",
            tag,
            *[str(bundle / name) for name in missing],
            "--repo",
            repo,
            timeout=600,
        )
        remote = _release(repo, tag, release_id)
        if remote is None:
            raise ReleaseError("Draft disappeared during upload")
        _check_draft(remote, tag, commit)
        assets = _check_assets(remote, bundle, complete=True)
        if remote["id"] != release_id or not retained <= _asset_signature(remote):
            raise ReleaseError("Draft or retained assets changed during upload")
        downloads += _verify_downloads(
            repo, tag, bundle, (assets[name] for name in missing)
        )
    buildlog.event(
        "release_assets_verified",
        f"Verified {len(assets)} assets",
        downloads=downloads,
    )
    # Re-check source, live origin/main and draft content after transfers.
    _, current = verify(version)
    now, host, slug = _git_state(version)
    if current != manifest or now != commit or f"{host}/{slug}" != repo:
        raise ReleaseError("Release inputs changed during upload")
    latest = _release(repo, tag, release_id)
    if latest is None:
        raise ReleaseError("Draft disappeared before publication")
    _check_draft(latest, tag, commit)
    if latest["id"] != release_id or _asset_signature(latest) != _asset_signature(
        remote
    ):
        raise ReleaseError(
            "Draft assets changed during verification; retry after inspection"
        )
    # Promote this exact draft ID, even if another process replaces its tag.
    run(
        "gh",
        "api",
        "--hostname",
        host,
        "--method",
        "PATCH",
        f"repos/{slug}/releases/{release_id}",
        "-F",
        "draft=false",
        "-F",
        "prerelease=false",
        "-f",
        "make_latest=true",
        "-f",
        f"target_commitish={commit}",
    )
    _confirm_publication(repo, tag, commit, remote)
    buildlog.event("release_published", "Publication verified", tag=tag, commit=commit)
    buildlog.event(
        "docs_verification_started",
        "Deploying docs, waiting up to 15 minutes, then checking both live sites",
        tag=tag,
    )
    try:
        buildlog.event(
            "docs_hook_output",
            run("make", "docs-deploy", f"HW_VERSION={version}", timeout=3600),
            level="debug",
        )
    except (subprocess.SubprocessError, OSError) as exc:
        raise ReleaseError(
            "Hardware release is published, but docs deployment or site verification failed. "
            "See hardware/output/site-asset-report/ for the failure. "
            f"Retry verification only: make check-site-assets HW_VERSION={version}. "
            f"If the hook/build failed: make docs-deploy HW_VERSION={version}. "
            "Do not publish the release again."
        ) from exc
    # Reject a release changed during deployment or the live asset audit.
    _confirm_publication(repo, tag, commit, remote)
    buildlog.event(
        "release_deployed", "Docs deployment and site assets verified", tag=tag
    )


@locked_main
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action", choices=("prepare", "verify", "preflight", "publish", "deploy")
    )
    parser.add_argument("--version", default=os.environ.get("HW_VERSION", ""))
    buildlog.add_arguments(parser)
    args = parser.parse_args(argv)
    try:
        with buildlog.command(
            f"Hardware release / {args.action}", args, name="release"
        ) as run:
            version = validate_version(args.version)
            if args.action == "deploy":
                preflight(version)
                prepare(version)
                publish(version)
            else:
                {
                    "prepare": prepare,
                    "verify": verify,
                    "preflight": preflight,
                    "publish": publish,
                }[args.action](version)
            run.summary = tag_for(version)
            if args.action in ("prepare", "verify", "deploy", "publish"):
                run.output_dir = RELEASE_DIR / tag_for(version)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else int(exc.code is not None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
