"""Exercise release failure boundaries without CAD or GitHub mutations."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile
from collections.abc import Callable
from importlib.metadata import version as package_version
from inspect import unwrap
from pathlib import Path
from typing import Any, TypedDict

import pytest

from hardware import buildlog, release_bundle, scheme
from hardware import release as rel
from hardware.release_bundle import (
    ASSETS,
    DOCUMENTS,
    FRAME_STEP,
    FRAME_ZIP,
    MANIFEST,
    PRINT_ZIP,
    ReleaseError,
)
from tests.symlink_helpers import symlink_to

VERSION = "1.2"
DOCS_COMMAND = ("make", "docs-deploy", f"HW_VERSION={VERSION}")
COMMIT = "a" * 40
PDF = b"%PDF-1.7\nfixture\n%%EOF\n"
STEP = b"ISO-10303-21;\nfixture\nEND-ISO-10303-21;\n"
HTML = b"<!DOCTYPE html><html><body>fixture</body></html>"


def write_zip(path, members):
    path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(path, "w") as archive:
        for name, data in members.items():
            archive.writestr(name, data)


def rewrite_zip_and_rehash(bundle, archive, members):
    path = bundle / archive
    write_zip(path, members)
    manifest = json.loads((bundle / MANIFEST).read_text(encoding="utf-8"))
    manifest["artifacts"][archive] = rel.digest(path)
    (bundle / MANIFEST).write_text(json.dumps(manifest), encoding="utf-8")


def build_outputs(root):
    for directory, mapping, pdf in (
        ("manual", rel.MANUALS, True),
        ("sourcing", rel.SOURCING, False),
        ("drawing", rel.DRAWINGS, True),
    ):
        (root / directory).mkdir(parents=True, exist_ok=True)
        for name in mapping.values():
            path = root / directory / name
            path.write_bytes(HTML)
            if pdf:
                path.with_suffix(".pdf").write_bytes(PDF)
    (root / "step").mkdir()
    (root / "step" / FRAME_STEP).write_bytes(STEP)
    write_zip(
        root / "print_3d" / PRINT_ZIP,
        {
            "part_x1.step": STEP,
            "3d_printed_parts_guide.txt": b"part_x1.step  1  Part\n",
            "3d打印零件说明.txt": "part_x1.step  1  零件\n".encode(),
        },
    )


@pytest.fixture
def preparation(tmp_path, monkeypatch):
    monkeypatch.setattr(scheme, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(rel, "RELEASE_DIR", tmp_path / "release")
    cache_dir = tmp_path / "cache"
    monkeypatch.setattr(rel, "CACHE_DIR", cache_dir)
    monkeypatch.setattr(rel, "source_digest", lambda: "source-digest")
    monkeypatch.setattr(rel, "find_browser", lambda: "/fake/chrome")
    monkeypatch.setattr(rel, "render_pdf", lambda *args: True)
    monkeypatch.setattr(rel, "run_tests", lambda: None)
    monkeypatch.setattr(rel, "run", lambda *args, **kwargs: COMMIT)
    calls = []

    def stage(output, *args):
        calls.append((output, args))
        if args[0] == "build":
            assert (output / ".cache").samefile(cache_dir)
            assert (output / ".cache").resolve() == cache_dir
            assert not (output / "step").exists()
            (output / ".cache" / "marker").write_text("retained", encoding="utf-8")
            build_outputs(output)

    monkeypatch.setattr(rel, "_stage", stage)
    return calls


@pytest.fixture
def bundle(preparation):
    return rel.prepare(VERSION)


@pytest.mark.parametrize(
    "value",
    [
        "",
        "../1.2",
        "1",
        "01.2",
        "1.2;echo bad",
        "$(echo bad)",
        "1.2\n",
        "v1.2",
        "1.2-rc1",
    ],
)
def test_invalid_version_is_rejected_before_commands(value, monkeypatch):
    monkeypatch.setattr(rel, "run", lambda *a: pytest.fail("must validate first"))
    with pytest.raises(ReleaseError, match="HW_VERSION"):
        rel.tag_for(value)


def test_prepare_builds_in_private_tree_and_seals_exact_assets(
    bundle, preparation, tmp_path
):
    verified, manifest = rel.verify(VERSION)
    assert verified == bundle
    assert manifest["commit"] == COMMIT
    assert manifest["artifacts"].keys() == ASSETS
    assert manifest["toolchain"] == {
        name: package_version(name)
        for name in ("build123d", "cadquery-ocp-novtk", "shapely")
    }
    roots = {root for root, _ in preparation}
    assert len(roots) == 1 and not next(iter(roots)).exists()
    assert [args for _, args in preparation] == [
        ("check",),
        ("build",),
        ("print",),
        ("manual", "--pdf"),
        ("sourcing",),
        ("drawing", "--pdf"),
        ("check",),
    ]
    assert (tmp_path / "cache" / "marker").read_text(encoding="utf-8") == "retained"
    count = len(preparation)
    assert rel.prepare(VERSION) == bundle
    assert len(preparation) == count


def test_prepare_excludes_unrelated_files_but_keeps_referenced_assets(
    preparation, monkeypatch
):
    stage = rel._stage
    svg = b'<svg xmlns="http://www.w3.org/2000/svg"/>'
    assets = {
        f"manual/assets/{name}": svg
        for name in ("shared.svg", "detail view.svg", "assembled.svg")
    }

    def stage_with_extras(output, *args):
        stage(output, *args)
        if args[0] != "manual":
            return
        for name, data in {
            **assets,
            "manual/visual-review.json": b'{"result":"pass"}',
            "manual/.DS_Store": b"Finder metadata",
            "manual/preview.html": HTML,
            "manual/assets/unused.svg": svg,
            "manual/assets/visual-review.json": b"{}",
            "sourcing/debug.log": b"debug output",
            "sourcing/preview.html": HTML,
            "drawing/visual-review.json": b"{}",
            "drawing/screenshots/preview.png": b"preview",
            "review/cache-build-profile.json": b'{"timing":2.0}',
            "logs/user-created.log": b"local log",
            "svg/user_created.svg": svg,
            "step/user_created.step": STEP,
            "print_3d/user_created.step": STEP,
            "print_3d/user_notes.txt": b"local notes",
            "manual/assets/.DS_Store": b"Finder metadata",
            ".cache/complete-build.json": b'{"schema":2}',
        }.items():
            path = output / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        for lang, image in [("en", "detail%20view.svg"), ("zh", "assembled.svg")]:
            (output / "manual" / rel.MANUALS[lang]).write_text(
                '<html><head><link rel="preload" href="assets/shared.svg"></head>'
                f'<body><img src="assets/{image}"><img src="assets/shared.svg">'
                '<img src="data:image/svg+xml;base64,PHN2Zy8+"></body></html>',
                encoding="utf-8",
            )

    monkeypatch.setattr(rel, "_stage", stage_with_extras)
    bundle = rel.prepare(VERSION)
    manual = release_bundle._read_zip(bundle / rel.MANUAL_ZIP)
    assert set(manual) == DOCUMENTS[rel.MANUAL_ZIP] | assets.keys()
    assert all(manual[name] == data for name, data in assets.items())
    assert (
        set(release_bundle._read_zip(bundle / rel.SOURCING_ZIP))
        == DOCUMENTS[rel.SOURCING_ZIP]
    )
    assert set(release_bundle._read_zip(bundle / PRINT_ZIP)) == {
        "part_x1.step",
        "3d_printed_parts_guide.txt",
        "3d打印零件说明.txt",
    }
    assert set(release_bundle._read_zip(bundle / FRAME_ZIP)) == {FRAME_STEP}
    rel.verify(VERSION)


def test_stage_failure_never_leaves_a_publishable_bundle(preparation, monkeypatch):
    def fail(*args):
        raise subprocess.CalledProcessError(1, "manual --pdf")

    monkeypatch.setattr(rel, "_stage", fail)
    with pytest.raises(subprocess.CalledProcessError):
        rel.prepare(VERSION)
    assert list(rel.RELEASE_DIR.iterdir()) == []


def test_sources_changed_mid_build_cannot_be_sealed(preparation, monkeypatch):
    values = iter(["before", "after"])
    monkeypatch.setattr(rel, "source_digest", lambda: next(values))
    with pytest.raises(ReleaseError, match="changed during"):
        rel.prepare(VERSION)
    assert not (rel.RELEASE_DIR / rel.tag_for(VERSION)).exists()


def test_missing_chrome_fails_before_build(preparation, monkeypatch):
    monkeypatch.setattr(rel, "find_browser", lambda: None)
    with pytest.raises(ReleaseError, match="requires Chrome"):
        rel.prepare(VERSION)
    assert preparation == []


def test_failed_regression_gate_blocks_build(preparation, monkeypatch):
    def fail():
        raise subprocess.CalledProcessError(1, "pytest")

    monkeypatch.setattr(rel, "run_tests", fail)
    with pytest.raises(subprocess.CalledProcessError):
        rel.prepare(VERSION)
    assert preparation == []


@pytest.mark.parametrize("probe", ["utf8", "cancellation"])
def test_regression_gate_isolates_test_environment(tmp_path, monkeypatch, probe):
    marker = tmp_path / "release.cancel"
    monkeypatch.setenv("PHYSICLAW_HW_CANCEL_FILE", str(marker))
    monkeypatch.setenv("PYTHONUTF8", "0")
    monkeypatch.setattr(scheme, "OUTPUT_DIR", tmp_path / "output")
    source = tmp_path / "utf8.txt"
    source.write_text("硬件", encoding="utf-8")
    scripts = {
        "utf8": (
            "import sys; from pathlib import Path; "
            "assert sys.flags.utf8_mode == 1; "
            f"assert Path({str(source)!r}).read_text() == '硬件'"
        ),
        "cancellation": (
            "import signal\n"
            "from hardware.port.processes import CancellationEvent, cancel_on_interrupt\n"
            "cancelled = CancellationEvent()\n"
            "with cancel_on_interrupt(cancelled):\n"
            "    signal.raise_signal(signal.SIGINT)\n"
            "    assert cancelled.is_set()\n"
        ),
    }
    run_process = buildlog.run_process

    def run_probe(args, **kwargs):
        return run_process([sys.executable, "-c", scripts[probe]], **kwargs)

    monkeypatch.setattr(buildlog, "run_process", run_probe)
    with buildlog.command("Release regression gate"):
        rel.run_tests()
    assert not marker.exists()


def test_installed_but_unusable_browser_fails_before_build(preparation, monkeypatch):
    monkeypatch.setattr(rel, "render_pdf", lambda *args: False)
    with pytest.raises(ReleaseError, match="preflight PDF"):
        rel.prepare(VERSION)
    assert preparation == []


@pytest.mark.parametrize(
    "damage", ["changed", "deleted", "empty", "extra", "symlink", "manifest"]
)
def test_bundle_damage_blocks_verification(bundle, damage):
    asset = bundle / PRINT_ZIP
    if damage == "changed":
        asset.write_bytes(b"changed")
    elif damage == "deleted":
        asset.unlink()
    elif damage == "empty":
        asset.write_bytes(b"")
    elif damage == "extra":
        (bundle / "unexpected.zip").write_bytes(b"extra")
    elif damage == "symlink":
        asset.unlink()
        symlink_to(asset, bundle / FRAME_ZIP)
    else:
        (bundle / MANIFEST).write_text("[]", encoding="utf-8")
    with pytest.raises(ReleaseError):
        rel.prepare(VERSION)


@pytest.mark.parametrize("linked", ["manual", "assets"])
def test_packaging_rejects_linked_document_directories(tmp_path, linked):
    output = tmp_path / "output"
    manual = output / "manual"
    assets = manual / "assets"
    assets.mkdir(parents=True)
    (manual / "index.html").write_bytes(b'<html><img src="assets/view.svg"></html>')
    figure = assets / "view.svg"
    figure.write_bytes(b"<svg/>")
    directory = manual if linked == "manual" else assets
    external = directory.rename(tmp_path / "external")
    symlink_to(directory, external, target_is_directory=True)

    with pytest.raises(ReleaseError, match="linked output directory"):
        release_bundle.document_files(output, {"manual/index.html"})
    with pytest.raises(ReleaseError, match="linked output directory"):
        release_bundle.write_zip(tmp_path / "manual.zip", output, [figure])
    assert not (tmp_path / "manual.zip").exists()


def test_stale_source_bundle_is_rejected(bundle, monkeypatch):
    monkeypatch.setattr(rel, "source_digest", lambda: "different")
    with pytest.raises(ReleaseError, match="different sources"):
        rel.prepare(VERSION)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema", True),
        ("schema", 1.0),
        ("python", None),
        ("toolchain", {"build123d": "0.13.0"}),
        ("artifacts", []),
    ],
)
def test_incomplete_or_mistyped_manifest_fails_verification(bundle, field, value):
    path = bundle / MANIFEST
    manifest = json.loads(path.read_text(encoding="utf-8"))
    manifest[field] = value
    path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ReleaseError, match="manifest"):
        rel.verify(VERSION)


def test_manifest_cannot_bless_broken_offline_document(bundle):
    members = release_bundle._read_zip(bundle / rel.MANUAL_ZIP)
    name = f"manual/{rel.MANUALS['en']}"
    members[name] = b'<html><img src="assets/missing.svg"></html>'
    rewrite_zip_and_rehash(bundle, rel.MANUAL_ZIP, members)
    with pytest.raises(ReleaseError, match="Missing or unsafe"):
        rel.verify(VERSION)


@pytest.mark.parametrize(
    ("archive", "name", "data"),
    [
        (rel.MANUAL_ZIP, "manual/visual-review.json", b"{}"),
        (rel.MANUAL_ZIP, "manual/preview.html", HTML),
        (rel.MANUAL_ZIP, "manual/assets/unused.svg", b"<svg/>"),
        (rel.SOURCING_ZIP, "sourcing/visual-review.json", b"{}"),
        (rel.SOURCING_ZIP, "drawing/preview.html", HTML),
        (PRINT_ZIP, "visual-review.json", b"{}"),
        (PRINT_ZIP, "nested/part_x1.step", STEP),
        (PRINT_ZIP, "user_created_x1.step", STEP),
        (PRINT_ZIP, "stale_part_x99.step", STEP),
        (FRAME_ZIP, "extra.txt", b"unrelated"),
    ],
)
def test_manifest_cannot_bless_unexpected_archive_files(bundle, archive, name, data):
    members = release_bundle._read_zip(bundle / archive)
    members[name] = data
    rewrite_zip_and_rehash(bundle, archive, members)
    with pytest.raises(ReleaseError, match="unexpected|exactly"):
        rel.verify(VERSION)


@pytest.mark.parametrize(
    "guide",
    [
        b"no inventory",
        b"part_x1.step  2  Wrong quantity\n",
        b"part_x1.step  1  Part\npart_x1.step  1  Duplicate\n",
        b"part_x1.step  1  Part\nextra_x2.step  invalid quantity\n",
        b"part_x2.step  2  Different part\n",
        b"\xffinvalid UTF-8",
    ],
)
def test_print_inventory_must_match_bilingual_guides(bundle, guide):
    members = release_bundle._read_zip(bundle / PRINT_ZIP)
    members["3d_printed_parts_guide.txt"] = guide
    rewrite_zip_and_rehash(bundle, PRINT_ZIP, members)

    with pytest.raises(ReleaseError, match="guide"):
        rel.verify(VERSION)


@pytest.mark.parametrize(
    ("name", "data"),
    [
        ("x.pdf", b"%PDF-1.7 partial"),
        ("x.step", b"ISO-10303-21; partial"),
        ("x.svg", b"<svg>"),
        ("x.svg", b'<?xml version="1.0" encoding="bogus"?><svg/>'),
        ("x.html", b"<html>"),
    ],
)
def test_truncated_formats_are_rejected(name, data):
    with pytest.raises(ReleaseError):
        release_bundle._validate_bytes(name, data)


@pytest.mark.parametrize("name", ["../outside.txt", "C:/outside.txt", "C:outside.txt"])
def test_archive_traversal_rejected(tmp_path, name):
    path = tmp_path / "bad.zip"
    write_zip(path, {name: b"bad"})
    with pytest.raises(ReleaseError, match="Unsafe archive"):
        release_bundle._read_zip(path)


@pytest.mark.parametrize(
    "data",
    [
        b'<html><img src="C%3A/outside.svg"></html>',
        b'<html><img src="%2E%2E/outside.svg"></html>',
        b'<html><img src="https://[broken"></html>',
        b"<!-- <html> --><body>fixture</body></html>",
        b"<![broken]></html>",
        b"<html>\xff</html>",
    ],
)
def test_invalid_document_asset_fails_during_packaging(data):
    with pytest.raises(ReleaseError):
        release_bundle._document_assets("manual/index.html", data)


def draft(bundle, names=None):
    names = sorted(ASSETS | {MANIFEST}) if names is None else names
    return {
        "id": 42,
        "tag_name": rel.tag_for(VERSION),
        "draft": True,
        "prerelease": False,
        "target_commitish": COMMIT,
        "assets": [
            {
                "id": index,
                "name": name,
                "state": "uploaded",
                "size": (bundle / name).stat().st_size,
                "digest": f"sha256:{rel.digest(bundle / name)}",
                "updated_at": "2026-10-15T00:00:00Z",
            }
            for index, name in enumerate(names)
        ],
    }


class ReleaseState(TypedDict):
    branch: str
    dirty: str
    head: str
    remote: str
    tags: str
    release: dict[str, Any] | None
    failure: str | None
    after_upload: Callable[[], None] | None
    before_final_check: Callable[[], None] | None
    remote_checks: int
    tag_commit: str
    after_publish: Callable[[], None] | None
    after_docs: Callable[[], None] | None
    latest_id: int


@pytest.fixture
def github(bundle, monkeypatch):
    calls = []
    state: ReleaseState = {
        "branch": "main",
        "dirty": "",
        "head": COMMIT,
        "remote": COMMIT,
        "tags": "",
        "release": None,
        "failure": None,
        "after_upload": None,
        "before_final_check": None,
        "remote_checks": 0,
        "tag_commit": COMMIT,
        "after_publish": None,
        "after_docs": None,
        "latest_id": 42,
    }

    def run(*args, **kwargs):
        calls.append(args)
        if args[:3] == ("git", "rev-parse", "HEAD"):
            return state["head"]
        if args[:3] == ("git", "branch", "--show-current"):
            return state["branch"]
        if args[:2] == ("git", "status"):
            return state["dirty"]
        if args[:2] == ("git", "ls-remote"):
            state["remote_checks"] += 1
            if state["remote_checks"] == 2 and state["before_final_check"]:
                state["before_final_check"]()
            return f"{state['remote']}\trefs/heads/main\n" + state["tags"]
        if args[:2] == ("git", "tag"):
            return ""
        if args[:2] == ("git", "remote"):
            return "git@github.com:physiclaw/PhysiClaw.git"
        if args[:2] == ("gh", "api"):
            if state["failure"] == "auth" or (
                state["failure"] == "view" and state["release"]
            ):
                raise subprocess.CalledProcessError(1, args)
            if "PATCH" in args:
                if state["failure"] == "publish":
                    raise subprocess.CalledProcessError(1, args)
                assert "repos/physiclaw/PhysiClaw/releases/42" in args
                assert state["release"] is not None
                state["release"]["draft"] = False
                state["release"]["prerelease"] = False
                if state["after_publish"]:
                    state["after_publish"]()
            if any("/commits/refs/tags/" in a for a in args):
                if state["failure"] == "tag-read":
                    raise subprocess.CalledProcessError(1, args)
                return state["tag_commit"]
            if args[-1].endswith("/releases/latest"):
                if state["failure"] == "published-read":
                    raise subprocess.CalledProcessError(1, args)
                assert state["release"] is not None
                remote = dict(state["release"], id=state["latest_id"])
                return json.dumps(remote)
            return json.dumps(state["release"]) if state["release"] else ""
        if args[:2] == ("gh", "release"):
            action = args[2]
            if state["failure"] == action:
                raise subprocess.CalledProcessError(1, args)
            if action == "create":
                assert state["release"] is None
                state["release"] = draft(bundle, [])
            if action == "upload":
                assert kwargs["timeout"] == 600
                paths = args[4 : args.index("--repo")]
                assets = draft(bundle, [Path(p).name for p in paths])["assets"]
                if state["failure"] == "partial-upload":
                    assert state is not None
                    assert state["release"] is not None
                    state["release"]["assets"].append(assets[0])
                    raise subprocess.TimeoutExpired(args, 600)
                if state["failure"] == "missing-asset":
                    assets.pop()
                assert state is not None
                assert state["release"] is not None
                state["release"]["assets"].extend(assets)
                if state["after_upload"]:
                    state["after_upload"]()
            if action == "download":
                assert kwargs["timeout"] == 600
                target = Path(args[args.index("--dir") + 1])
                name = args[args.index("--pattern") + 1]
                shutil.copyfile(bundle / name, target / name)
                if state["failure"] == "checksum":
                    with (target / name).open("r+b") as downloaded:
                        downloaded.write(b"!")
                assert state is not None
                assert state["release"] is not None
                for asset in state["release"]["assets"]:
                    asset["download_count"] = asset.get("download_count", 0) + 1
            return ""
        if args == DOCS_COMMAND:
            assert kwargs["timeout"] == 3600
            assert state is not None
            assert state["release"] is not None
            assert state["release"]["draft"] is False
            if state["failure"] == "docs":
                raise subprocess.CalledProcessError(1, args)
            if state["after_docs"]:
                state["after_docs"]()
            return "docs-site deploy triggered"
        pytest.fail(f"Unexpected command: {args}")

    monkeypatch.setattr(rel, "run", run)
    return state, calls


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("branch", "feature"),
        ("branch", ""),
        ("dirty", " M hardware/scheme.py"),
        ("remote", "b" * 40),
        ("tags", f"{COMMIT}\trefs/tags/{rel.tag_for(VERSION)}"),
        ("failure", "auth"),
    ],
)
def test_preflight_fails_closed(github, field, value):
    state, calls = github
    state[field] = value
    with pytest.raises((ReleaseError, subprocess.CalledProcessError)):
        rel.publish(VERSION)
    assert not any(c[:2] == ("gh", "release") for c in calls)


@pytest.mark.parametrize("response", ["null", "[]", "{}", "{", "{}\n{}"])
def test_invalid_github_response_is_never_a_missing_draft(monkeypatch, response):
    monkeypatch.setattr(rel, "run", lambda *args: response)
    with pytest.raises(ReleaseError, match="GitHub release"):
        rel._release("github.com/physiclaw/PhysiClaw", rel.tag_for(VERSION))


@pytest.mark.parametrize(
    ("field", "value"),
    [("id", True), ("assets", {}), ("assets", [None]), ("assets", [{"name": []}])],
)
def test_invalid_draft_fields_prevent_any_mutation(github, bundle, field, value):
    state, calls = github
    remote = state["release"] = draft(bundle)
    remote[field] = value
    with pytest.raises(ReleaseError, match="GitHub release"):
        rel.publish(VERSION)
    assert not any(c[:2] == ("gh", "release") or "PATCH" in c for c in calls)


def test_head_moving_before_preflight_cannot_create_a_mismatched_draft(
    github, monkeypatch
):
    state, calls = github
    verify = rel.verify

    def move_head_after_verification(version):
        verified = verify(version)
        state["head"] = state["remote"] = "b" * 40
        return verified

    monkeypatch.setattr(rel, "verify", move_head_after_verification)
    with pytest.raises(ReleaseError, match="HEAD changed"):
        rel.publish(VERSION)
    assert not any(c[:2] == ("gh", "release") for c in calls)


def test_publish_uses_exact_commit_and_server_checksums_without_download(github):
    _, calls = github
    rel.publish(VERSION)
    releases = [c for c in calls if c[:2] == ("gh", "release")]
    assert [c[2] for c in releases] == ["create", "upload"]
    create = releases[0]
    assert "--draft" in create and create[create.index("--target") + 1] == COMMIT
    assert create[create.index("--repo") + 1] == "github.com/physiclaw/PhysiClaw"
    api = [c for c in calls if c[:2] == ("gh", "api")]
    assert "--paginate" in api[0]  # Includes unpublished drafts.
    publish = next(c for c in api if "PATCH" in c)
    assert "repos/physiclaw/PhysiClaw/releases/42" in publish
    assert {
        "draft=false",
        "prerelease=false",
        "make_latest=true",
        f"target_commitish={COMMIT}",
    } <= set(publish)
    latest_reads = [
        i for i, c in enumerate(calls) if c[-1].endswith("/releases/latest")
    ]
    hook_index = calls.index(DOCS_COMMAND)
    assert len(latest_reads) == 2 and latest_reads[0] < hook_index < latest_reads[1]
    assert calls[-1][-3:] == (
        f"repos/physiclaw/PhysiClaw/commits/refs/tags/{rel.tag_for(VERSION)}",
        "--jq",
        ".sha",
    )


def test_docs_failure_leaves_published_release_and_gives_specific_retry(github):
    state, calls = github
    state["failure"] = "docs"
    with pytest.raises(
        ReleaseError,
        match="published.*Retry verification only: make check-site-assets",
    ):
        rel.publish(VERSION)
    assert state["release"]["draft"] is False
    assert calls[-1] == DOCS_COMMAND


@pytest.mark.parametrize("count", [0, 3, 7])
def test_resume_matching_draft_uploads_only_missing_assets(github, bundle, count):
    state, calls = github
    names = sorted(ASSETS | {MANIFEST})
    state["release"] = draft(bundle, names[:count])
    rel.publish(VERSION)
    assert not any(c[:3] == ("gh", "release", "create") for c in calls)
    uploads = [c for c in calls if c[:3] == ("gh", "release", "upload")]
    if count == len(names):
        assert uploads == []
    else:
        assert len(uploads) == 1
        assert uploads[0][4 : uploads[0].index("--repo")] == tuple(
            str(bundle / n) for n in names[count:]
        )
    assert state["release"]["draft"] is False


def test_partial_upload_timeout_can_resume_without_duplicate_upload(github):
    state, calls = github
    state["failure"] = "partial-upload"
    with pytest.raises(subprocess.TimeoutExpired):
        rel.publish(VERSION)
    retained = state["release"]["assets"][0]["name"]
    assert state["release"]["draft"] is True
    calls.clear()
    state["failure"] = None
    rel.publish(VERSION)
    upload = next(c for c in calls if c[:3] == ("gh", "release", "upload"))
    assert retained not in [Path(p).name for p in upload[4 : upload.index("--repo")]]


@pytest.mark.parametrize(
    "damage",
    ["published", "target", "tag", "extra", "duplicate", "size", "state", "digest"],
)
def test_conflicting_draft_is_never_modified(github, bundle, damage):
    state, calls = github
    remote = state["release"] = draft(bundle)
    asset = remote["assets"][0]
    if damage == "published":
        remote["draft"] = False
    elif damage == "target":
        remote["target_commitish"] = "b" * 40
    elif damage == "tag":
        remote["tag_name"] = "unexpected"
    elif damage == "extra":
        asset["name"] = "unexpected.zip"
    elif damage == "duplicate":
        remote["assets"].append(asset.copy())
    elif damage == "size":
        asset["size"] += 1
    elif damage == "state":
        asset["state"] = "starter"
    else:
        asset["digest"] = "sha256:" + "0" * 64
    with pytest.raises(ReleaseError):
        rel.publish(VERSION)
    assert not any(c[:2] == ("gh", "release") for c in calls)


@pytest.mark.parametrize(
    "failure", ["create", "upload", "view", "missing-asset", "publish"]
)
def test_upload_failure_never_publishes_or_deletes_draft(github, failure):
    state, calls = github
    state["failure"] = failure
    with pytest.raises((ReleaseError, subprocess.CalledProcessError)):
        rel.publish(VERSION)
    assert state["release"] is None or state["release"]["draft"] is True
    assert DOCS_COMMAND not in calls
    assert not any(c[:3] == ("gh", "release", "delete") for c in calls)


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("failure", [None, "download", "checksum"])
def test_download_fallback_only_for_asset_without_server_digest(
    github, bundle, failure, partial
):
    state, calls = github
    state["release"] = draft(bundle, [FRAME_ZIP] if partial else None)
    asset = state["release"]["assets"][0]
    asset["digest"] = None
    state["failure"] = failure
    if failure:
        with pytest.raises((ReleaseError, subprocess.CalledProcessError)):
            rel.publish(VERSION)
        assert state["release"]["draft"] is True
        assert not any(
            c[:3] == ("gh", "release", "upload") or "PATCH" in c for c in calls
        )
    else:
        rel.publish(VERSION)
        assert state["release"]["draft"] is False
    downloads = [c for c in calls if c[:3] == ("gh", "release", "download")]
    assert len(downloads) == 1
    assert downloads[0][downloads[0].index("--pattern") + 1] == asset["name"]


def test_resume_checks_retained_and_new_assets_without_digests_once(github, bundle):
    state, calls = github
    remote = state["release"] = draft(bundle, [FRAME_ZIP])
    remote["assets"][0].pop("digest")

    def omit_new_digest():
        new = next(asset for asset in remote["assets"] if asset["name"] == MANIFEST)
        new["digest"] = None

    state["after_upload"] = omit_new_digest
    rel.publish(VERSION)

    transfers = [c for c in calls if c[:2] == ("gh", "release")]
    assert [c[2] for c in transfers] == ["download", "upload", "download"]
    assert transfers[0][transfers[0].index("--pattern") + 1] == FRAME_ZIP
    assert transfers[2][transfers[2].index("--pattern") + 1] == MANIFEST
    assert remote["draft"] is False


@pytest.mark.parametrize("changed", ["draft_id", "asset_id", "updated_at"])
def test_changed_retained_asset_blocks_publication(github, bundle, changed):
    state, calls = github
    remote = state["release"] = draft(bundle, [FRAME_ZIP])
    retained = remote["assets"][0]
    retained["digest"] = None

    def replace_during_upload():
        if changed == "draft_id":
            remote["id"] += 1
        elif changed == "asset_id":
            retained["id"] += 100
        else:
            retained["updated_at"] = "2026-10-16T00:00:00Z"

    state["after_upload"] = replace_during_upload
    with pytest.raises(ReleaseError, match="changed during upload"):
        rel.publish(VERSION)
    assert remote["draft"] is True
    assert not any("PATCH" in c for c in calls)


@pytest.mark.parametrize(
    "change", ["head", "remote", "source", "local-asset", "draft", "asset"]
)
def test_changes_during_transfer_block_publication(github, bundle, monkeypatch, change):
    state, calls = github

    def mutate():
        if change in {"head", "remote"}:
            state[change] = "b" * 40
        elif change == "source":
            monkeypatch.setattr(rel, "source_digest", lambda: "changed")
        elif change == "local-asset":
            (bundle / FRAME_ZIP).write_bytes(b"changed")
        elif change == "draft":
            state["release"]["target_commitish"] = "b" * 40
        else:
            state["release"]["assets"][0]["id"] += 100

    state["before_final_check" if change in {"draft", "asset"} else "after_upload"] = (
        mutate
    )
    with pytest.raises(ReleaseError):
        rel.publish(VERSION)
    assert not any("PATCH" in c for c in calls)


@pytest.mark.parametrize("when", ["after_publish", "after_docs"])
@pytest.mark.parametrize(
    "change",
    [
        "latest",
        "tag",
        "draft",
        "prerelease",
        "target",
        "missing",
        "extra",
        "duplicate",
        "bytes",
        "replacement",
        "manifest",
    ],
)
def test_deploy_cannot_succeed_with_wrong_published_assets_or_tag(github, when, change):
    state, calls = github

    def mutate():
        remote = state["release"]
        if change == "latest":
            state["latest_id"] = 99
        elif change == "tag":
            state["tag_commit"] = "b" * 40
        elif change in {"draft", "prerelease"}:
            remote[change] = True
        elif change == "target":
            remote["target_commitish"] = "b" * 40
        elif change == "missing":
            remote["assets"].pop()
        elif change == "extra":
            remote["assets"].append(dict(remote["assets"][0], name="extra.zip"))
        elif change == "duplicate":
            remote["assets"].append(remote["assets"][0].copy())
        elif change == "replacement":
            remote["assets"][0]["id"] += 100
        else:
            asset = next(
                a
                for a in remote["assets"]
                if a["name"] == (MANIFEST if change == "manifest" else FRAME_ZIP)
            )
            asset["digest"] = "sha256:" + "0" * 64

    state[when] = mutate
    # Exercise the actual deploy entry point and its exit status, not just a helper.
    assert unwrap(rel.main)(["deploy", "--version", VERSION]) == 1
    assert (DOCS_COMMAND in calls) == (when == "after_docs")


@pytest.mark.parametrize("failure", ["published-read", "tag-read"])
def test_unreadable_published_state_never_reports_success_or_triggers_docs(
    github, failure
):
    state, calls = github
    state["failure"] = failure
    assert unwrap(rel.main)(["deploy", "--version", VERSION]) == 1
    assert DOCS_COMMAND not in calls


def test_deploy_success_requires_published_assets_tag_and_docs(github):
    state, calls = github
    assert unwrap(rel.main)(["deploy", "--version", VERSION]) == 0
    assert state["release"]["draft"] is False
    assert calls.count(DOCS_COMMAND) == 1


@pytest.mark.parametrize(
    "name",
    [
        "model.py",
        "hardware/documents/assets/icon/report.svg",
        "hardware/documents/assets/figure/wire_splice.svg",
        "文档/硬件 🚀.py",
        " leading.py",
    ],
)
def test_source_digest_includes_untracked_files_and_renames(
    tmp_path, monkeypatch, name
):
    monkeypatch.setattr(rel, "REPO_ROOT", tmp_path)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    source = tmp_path / name
    source.parent.mkdir(parents=True, exist_ok=True)
    source.write_text("SIZE = 1", encoding="utf-8")
    first = rel.source_digest()
    source.write_text("SIZE = 2", encoding="utf-8")
    assert rel.source_digest() != first
    second = rel.source_digest()
    source.rename(tmp_path / "renamed.py")
    assert rel.source_digest() != second


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="Windows filenames cannot contain control or undecodable bytes",
)
@pytest.mark.parametrize(
    "name", [b"part-\xff.py", b"line\r\nbreak.py", b"line\rbreak.py", b"line\nbreak.py"]
)
def test_source_digest_keeps_posix_filename_bytes(tmp_path, monkeypatch, name):
    monkeypatch.setattr(rel, "REPO_ROOT", tmp_path)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    source = tmp_path / os.fsdecode(name)
    try:
        source.write_bytes(b"SIZE = 1")
    except OSError as error:
        # APFS rejects invalid UTF-8 even though macOS is POSIX. Probe the
        # actual filesystem; keep control-byte cases and all other errors live.
        if name == b"part-\xff.py" and error.errno == errno.EILSEQ:
            pytest.skip("filesystem rejects undecodable filename bytes")
        raise
    first = rel.source_digest()
    content_digest = hashlib.sha256(b"SIZE = 1").hexdigest().encode()
    assert first == hashlib.sha256(name + b"\0" + content_digest + b"\0").hexdigest()
    source.write_bytes(b"SIZE = 2")
    assert rel.source_digest() != first


def test_source_digest_with_python_utf8_mode_disabled(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "中文.py").write_bytes(b"fixture")
    root = Path(__file__).resolve().parents[2]
    code = (
        "from pathlib import Path;from hardware import release;"
        f"release.REPO_ROOT=Path({str(tmp_path)!r});"
        "print(release.source_digest())"
    )
    result = subprocess.run(
        [
            sys.executable,
            "-X",
            "utf8=0",
            "-X",
            "warn_default_encoding",
            "-W",
            "error::EncodingWarning",
            "-c",
            code,
        ],
        env={**os.environ, "PYTHONPATH": str(root)},
        capture_output=True,
        encoding="utf-8",
        check=True,
    )
    assert len(result.stdout.strip()) == 64
    assert "UnicodeDecodeError" not in result.stderr


@pytest.mark.parametrize("failed", [False, True])
def test_preparation_retains_child_logs_once_before_cleanup(
    preparation, tmp_path, monkeypatch, failed
):
    monkeypatch.setattr(scheme, "OUTPUT_DIR", tmp_path / "run")
    original_stage = rel._stage

    def logged_stage(output, *args):
        original_stage(output, *args)
        logs = output / "logs"
        logs.mkdir(exist_ok=True)
        stem = f"build-child-{len(preparation)}"
        (logs / f"{stem}.jsonl").write_text(
            '{"event":"build_started"}\n', encoding="utf-8"
        )
        (logs / f"{stem}.crash.log").write_text(
            "Native crash stack\n", encoding="utf-8"
        )
        if failed and args[0] == "build":
            raise subprocess.CalledProcessError(1, "build")

    monkeypatch.setattr(rel, "_stage", logged_stage)
    if failed:
        with (
            pytest.raises(SystemExit, match="1"),
            buildlog.command("Hardware release", name="release"),
        ):
            rel.prepare(VERSION)
    else:
        with buildlog.command("Hardware release", name="release"):
            rel.prepare(VERSION)
    assert all(not output.exists() for output, _ in preparation)
    parent_log = next((scheme.OUTPUT_DIR / "logs").glob("*.jsonl"))
    retained = parent_log.with_suffix(".children")
    assert len(list(retained.glob("*.jsonl"))) == len(preparation)
    for path in retained.glob("*.crash.log"):
        assert path.read_text(encoding="utf-8") == "Native crash stack\n"
    events = [
        json.loads(line) for line in parent_log.read_text(encoding="utf-8").splitlines()
    ]
    assert len(
        [event for event in events if event["event"] == "diagnostic_saved"]
    ) == 2 * len(preparation)
    assert events[-1]["status"] == ("failed" if failed else "success")
