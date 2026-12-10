"""Prepare versions, start releases, and review CI publication; CI owns PyPI uploads."""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypedDict

VERSION_PATTERN = (
    r"(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)(?:(a|b|rc)(0|[1-9][0-9]*))?"
)
REPOSITORY = "physiclaw/PhysiClaw"


def version_key(version: str) -> tuple[int, int, int, int, int]:
    """Our public version policy: X.Y.Z, optionally followed by aN/bN/rcN."""
    match = re.fullmatch(VERSION_PATTERN, version)
    if match is None:
        raise ReleaseError(f"Invalid version: {version}; use X.Y.Z or X.Y.ZrcN")
    major, minor, patch, stage, number = match.groups()
    return (
        int(major),
        int(minor),
        int(patch),
        {"a": 0, "b": 1, "rc": 2, None: 3}[stage],
        int(number or 0),
    )


class _Repository(TypedDict):
    full_name: str


class _ReleaseRun(TypedDict):
    id: int
    run_attempt: int
    repository: _Repository
    path: str
    event: str
    head_branch: str | None
    head_sha: str
    status: str
    conclusion: str | None
    html_url: str


class ReleaseError(Exception):
    def __init__(self, message: str, code: int = 1) -> None:
        super().__init__(message)
        self.code = code


def read_version() -> str:
    with Path("pyproject.toml").open("rb") as source:
        version = tomllib.load(source).get("project", {}).get("version")
    if not isinstance(version, str):
        raise ReleaseError("Couldn't read version from pyproject.toml")
    version_key(version)
    return version


def artifact_paths(version: str) -> tuple[Path, Path]:
    return (
        Path(f"dist/physiclaw-{version}-py3-none-any.whl"),
        Path(f"dist/physiclaw-{version}.tar.gz"),
    )


class Release:
    def __init__(self) -> None:
        self.verbose = os.environ.get("VERBOSE") == "1"
        self.json_output = os.environ.get("JSON") == "1"
        self.color = (
            sys.stdout.isatty()
            and "NO_COLOR" not in os.environ
            and os.environ.get("TERM") != "dumb"
        )
        self.started = time.monotonic()

    def style(self, text: str, code: int) -> str:
        return f"\033[{code}m{text}\033[0m" if self.color else text

    def stage(self, text: str) -> None:
        self.started = time.monotonic()
        print(f"\n  {self.style(text, 36)}", flush=True)

    def done(self, text: str) -> None:
        elapsed = int(time.monotonic() - self.started)
        print(f"        {self.style('OK', 32)} {text} ({elapsed}s)", flush=True)

    def run(
        self,
        *command: str,
        capture: bool = False,
        check: bool = True,
        stream: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        """Pass argument lists directly; show successful logs only with VERBOSE=1."""
        if self.verbose:
            print(
                f"        $ {' '.join(command)}",
                flush=True,
                file=sys.stderr if self.json_output else sys.stdout,
            )
        result = subprocess.run(
            command,
            stdout=subprocess.PIPE
            if capture or (not stream and not self.verbose)
            else None,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if check and result.returncode:
            if result.stdout:
                print(result.stdout, end="", file=sys.stderr)
            raise ReleaseError(
                f"Failed (exit {result.returncode}): {' '.join(command)}",
                result.returncode,
            )
        return result

    def check_tag(self, version: str, *, expected_head: str | None = None) -> bool:
        """Reject existing tags unless annotated and directly targeting expected_head.

        Return False for a missing tag and True for an accepted tag.
        """
        result = self.run(
            "git",
            "rev-parse",
            "--verify",
            "--quiet",
            f"refs/tags/v{version}",
            capture=True,
            check=False,
        )
        if result.returncode == 1:
            return False
        if result.returncode:
            if result.stdout:
                print(result.stdout, end="", file=sys.stderr)
            raise ReleaseError("Couldn't check release tag", result.returncode)
        if expected_head is None:
            raise ReleaseError(f"Tag v{version} already exists")
        # Require a tag object directly targeting HEAD; peeling would also
        # accept lightweight or nested tags that publication approval rejects.
        tag = self.run(
            "git", "cat-file", "tag", result.stdout.strip(), capture=True, check=False
        )
        if tag.returncode or tag.stdout.splitlines()[:2] != [
            f"object {expected_head}",
            "type commit",
        ]:
            raise ReleaseError(
                f"Local tag v{version} must be an annotated tag pointing directly to HEAD"
            )
        return True

    def check_checkout(self, *, main: bool = False) -> None:
        if self.run("git", "status", "--porcelain", capture=True).stdout.strip():
            raise ReleaseError("Working tree dirty - commit or stash first")
        branch = self.run("git", "rev-parse", "--abbrev-ref", "HEAD", capture=True)
        if branch.stdout.strip() == "HEAD":
            raise ReleaseError("Detached HEAD - switch to a branch first")
        if main and branch.stdout.strip() != "main":
            raise ReleaseError("Not on main branch")

    def bump(self) -> None:
        self.check_checkout()
        current = read_version()
        new = os.environ.get("VERSION")
        if not new:
            prefix, separator, last = current.rpartition(".")
            if not re.fullmatch(r"[0-9]+", last):
                raise ReleaseError(
                    f"Can't auto-bump '{current}'; use make bump VERSION=X.Y.Z"
                )
            new = f"{prefix}{separator}{int(last) + 1}"
        if version_key(new) <= version_key(current):
            raise ReleaseError(f"Version must increase: {current} -> {new}")
        self.check_tag(new)
        self.stage(f"Version {current} -> {new}")
        path = Path("pyproject.toml")
        with path.open(encoding="utf-8", newline="") as source:
            text = source.read()
        # Edit only [project].version, retaining comments and line endings.
        project = re.search(
            r"(?ms)^\[project\][^\S\r\n]*(?:#[^\r\n]*)?\r?\n(.*?)(?=^\[|\Z)", text
        )
        version = (
            re.search(
                r"""(?m)^[ \t]*version[ \t]*=[ \t]*(["'])([^"'\r\n]*)\1""", project[1]
            )
            if project
            else None
        )
        if project is None or version is None or version[2] != current:
            raise ReleaseError("Couldn't update [project].version in pyproject.toml")
        start = project.start(1) + version.start(2)
        end = project.start(1) + version.end(2)
        updated = text[:start] + new + text[end:]
        expected = tomllib.loads(text)
        expected["project"]["version"] = new
        # A regex can also match examples inside TOML multiline strings. Validate
        # the semantic change before writing or running any release commands.
        if tomllib.loads(updated) != expected:
            raise ReleaseError("Couldn't update [project].version in pyproject.toml")
        self.run("uv", "lock", "--check")
        lock = Path("uv.lock")
        original_project, original_lock = path.read_bytes(), lock.read_bytes()
        expected_lock = tomllib.loads(original_lock.decode("utf-8"))
        packages = [
            package
            for package in expected_lock.get("package", [])
            if package.get("name") == expected["project"]["name"]
            and package.get("source") in ({"editable": "."}, {"virtual": "."})
        ]
        if len(packages) != 1 or packages[0].get("version") != current:
            raise ReleaseError("Lockfile must contain this project's current version")
        packages[0]["version"] = new
        try:
            with path.open("w", encoding="utf-8", newline="") as target:
                target.write(updated)
            self.run("uv", "lock")
            if tomllib.loads(lock.read_text(encoding="utf-8")) != expected_lock:
                raise ReleaseError(
                    "Version bump changed dependencies or lockfile metadata; "
                    "retry with CI's uv version (see RELEASING.md), or update "
                    "and commit the lockfile separately before releasing"
                )
        except (ReleaseError, OSError, ValueError, KeyboardInterrupt):
            path.write_bytes(original_project)
            lock.write_bytes(original_lock)
            raise
        self.run("git", "add", "pyproject.toml", "uv.lock")
        self.run("git", "commit", "-m", f"chore: bump version to {new}")
        self.done("Lockfile updated; version committed locally")
        print(
            "\n  Next: push the version commit to main, then run make release-start on main.\n"
        )

    def build(self) -> None:
        current = read_version()
        artifacts = artifact_paths(current)
        self.stage(f"Build packages - {current}")
        for path in artifacts:
            path.unlink(missing_ok=True)
        self.run("uv", "build", "--no-sources")
        for path in artifacts:
            if not path.is_file():
                raise ReleaseError(f"Expected artifact missing: {path.as_posix()}")
            size = path.stat().st_size
            label = (
                f"{size / 1048576:.1f} MiB"
                if size >= 1048576
                else f"{size / 1024:.1f} KiB"
            )
            print(f"        {path.as_posix()}  {self.style(label, 2)}")
        self.done("Built wheel + source archive")
        print(
            "\n  Local build only. CI builds and tests the distributions uploaded to PyPI.\n"
        )

    def release_preflight(self) -> tuple[str, str, bool]:
        """Check everything possible before creating an immutable public tag."""
        if os.environ.get("VERSION"):
            raise ReleaseError(
                "Release does not bump versions; use make bump VERSION=X.Y.Z first"
            )
        current = read_version()
        self.check_checkout(main=True)
        official_urls = {
            f"https://github.com/{REPOSITORY}",
            f"git@github.com:{REPOSITORY}",
        }
        for options in ((), ("--push", "--all")):
            urls = self.run(
                "git", "remote", "get-url", *options, "origin", capture=True
            ).stdout.splitlines()
            if not urls or any(
                url.removesuffix(".git") not in official_urls for url in urls
            ):
                raise ReleaseError(
                    f"origin fetch and push URLs must be the official {REPOSITORY} repository"
                )
        self.run("git", "fetch", "--no-tags", "origin", "main")
        head = self.run("git", "rev-parse", "HEAD", capture=True).stdout.strip()
        upstream = self.run(
            "git", "rev-parse", "FETCH_HEAD", capture=True
        ).stdout.strip()
        if head != upstream:
            raise ReleaseError(
                "HEAD must equal origin/main; push local commits or update main first"
            )
        tag = f"refs/tags/v{current}"
        remote_tag = self.run(
            "git",
            "ls-remote",
            "--exit-code",
            "--tags",
            "origin",
            tag,
            capture=True,
            check=False,
        )
        if remote_tag.returncode == 0:
            raise ReleaseError(
                f"Remote tag v{current} already exists; inspect or rerun its workflow"
            )
        if remote_tag.returncode != 2:
            raise ReleaseError(
                "Couldn't check remote release tag", remote_tag.returncode
            )
        reuse_tag = self.check_tag(current, expected_head=head)
        self.run("uv", "lock", "--check")
        runs = self.github(
            f"repos/{REPOSITORY}/actions/workflows/ci.yml/runs"
            f"?event=push&branch=main&head_sha={head}&per_page=1"
        ).get("workflow_runs", [])
        run = runs[0] if len(runs) == 1 else {}
        if (
            run.get("head_sha") != head
            or run.get("head_branch") != "main"
            or run.get("event") != "push"
            or run.get("path") != ".github/workflows/ci.yml"
            or run.get("status") != "completed"
            or run.get("conclusion") != "success"
        ):
            raise ReleaseError(
                f"Latest main CI must succeed for {head[:12]} before tagging "
                f"(status: {run.get('conclusion') or run.get('status') or 'not found'}). "
                "Wait for CI or fix it, then rerun make release-check"
            )
        # A slow CI/API lookup must not accidentally release a moving checkout.
        self.check_checkout(main=True)
        if self.run("git", "rev-parse", "HEAD", capture=True).stdout.strip() != head:
            raise ReleaseError("HEAD changed during release preflight; retry")
        return current, head, reuse_tag

    def release_check(self) -> None:
        current, head, _ = self.release_preflight()
        print(f"Ready to tag v{current} at {head}; main CI and lockfile passed.")

    def publish(self) -> None:
        current, head, reuse_tag = self.release_preflight()
        self.stage(f"Request CI release - {current}")
        if reuse_tag:
            print(f"        Reusing local annotated tag v{current}", flush=True)
        else:
            self.run(
                "git", "tag", "-a", f"v{current}", head, "-m", f"physiclaw v{current}"
            )
        self.run("git", "push", "origin", f"refs/tags/v{current}")
        self.done(f"Pushed v{current}; CI must pass and publication must be approved")
        self.summary()

    def github(self, endpoint: str, *options: str) -> Any:
        """Use the local reviewer's gh credentials, always against github.com."""
        result = self.run(
            "gh", "api", "--hostname", "github.com", endpoint, *options, capture=True
        )
        # gh returns an endpoint-specific object, an array, or a list of pages with --slurp.
        return json.loads(result.stdout)

    def release_run(self) -> tuple[str, _ReleaseRun]:
        run_id = os.environ.get("RUN_ID", "")
        if not run_id:
            tag = f"v{read_version()}"
            head = self.run("git", "rev-parse", "HEAD", capture=True).stdout.strip()
            result = self.github(
                f"repos/{REPOSITORY}/actions/workflows/release.yml/runs"
                f"?event=push&branch={tag}&head_sha={head}&per_page=2"
            )
            runs = result["workflow_runs"]
            if not runs:
                raise ReleaseError(
                    f"No release run found for {tag} at {head[:12]}; "
                    "start it with make release-start, or retry if the tag was just pushed"
                )
            if len(runs) != 1 or result["total_count"] != 1:
                raise ReleaseError("Multiple matching runs; select one with RUN_ID=ID")
            run_id = str(runs[0]["id"])
        if not re.fullmatch(r"[1-9][0-9]*", run_id):
            raise ReleaseError("Set RUN_ID to the specific GitHub Actions run ID")
        endpoint = f"repos/{REPOSITORY}/actions/runs/{run_id}"
        return endpoint, self.github(endpoint)

    def release_status(self) -> None:
        """Read-only release summary; JSON=1 provides structured agent output."""
        endpoint, run = self.release_run()
        pending = self.github(f"{endpoint}/pending_deployments")
        if not self.json_output:
            selector = f" RUN_ID={run['id']}" if os.environ.get("RUN_ID") else ""
            print(f"Release: {run['head_branch']}")
            print(f"Run:     {run['id']} (attempt {run['run_attempt']})")
            print(f"Commit:  {run['head_sha']}")
            print(f"Status:  {run.get('conclusion') or run['status']}")
            for item in pending:
                name = item["environment"]["name"]
                allowed = item["current_user_can_approve"]
                print(f"{name}: waiting for approval (you can approve: {allowed})")
                if name == "pypi" and allowed:
                    print(
                        f"Next: make release-approve{selector} — allows CI to publish to PyPI"
                    )
            if not pending and run["status"] != "completed":
                print(f"Next: make release-watch{selector}")
            return
        status = {
            key: run.get(key)
            for key in (
                "id",
                "run_attempt",
                "path",
                "event",
                "head_branch",
                "head_sha",
                "status",
                "conclusion",
                "html_url",
            )
        }
        status["pending_deployments"] = [
            {
                "environment": item["environment"]["name"],
                "can_approve": item["current_user_can_approve"],
            }
            for item in pending
        ]
        print(json.dumps(status, indent=2))

    def release_approve(self) -> None:
        """Approve only this checkout's tagged release; never bypass GitHub rules."""
        endpoint, run = self.release_run()
        pending = self.github(f"{endpoint}/pending_deployments")
        tag = f"v{read_version()}"
        head = self.run("git", "rev-parse", "HEAD", capture=True).stdout.strip()
        if (
            run.get("repository", {}).get("full_name") != REPOSITORY
            or run.get("path") != ".github/workflows/release.yml"
            or run.get("event") != "push"
            or run.get("head_branch") != tag
            or run.get("head_sha") != head
        ):
            raise ReleaseError(
                "Run must be release.yml for this checkout's tag and commit"
            )
        deployments = [p for p in pending if p["environment"]["name"] == "pypi"]
        if len(deployments) != 1 or not deployments[0]["current_user_can_approve"]:
            raise ReleaseError("No pending pypi deployment this gh user can approve")
        ref = self.github(f"repos/{REPOSITORY}/git/ref/tags/{tag}")["object"]
        if ref["type"] != "tag":
            raise ReleaseError("Release requires an annotated tag")
        target = self.github(f"repos/{REPOSITORY}/git/tags/{ref['sha']}")["object"]
        if target["type"] != "commit" or target["sha"] != head:
            raise ReleaseError("Remote release tag no longer matches the run commit")
        # Failed-job retries can reuse successful dependencies from an earlier
        # attempt. Inspect the newest prepublish execution, never an older success
        # in preference to a newer failure.
        prepublish = []
        for attempt in range(run["run_attempt"], 0, -1):
            pages = self.github(
                f"{endpoint}/attempts/{attempt}/jobs?per_page=100",
                "--paginate",
                "--slurp",
            )
            prepublish = [
                job
                for page in pages
                for job in page["jobs"]
                if job["name"] == "prepublish"
            ]
            if prepublish:
                break
        if (
            len(prepublish) != 1
            or prepublish[0]["status"] != "completed"
            or prepublish[0]["conclusion"] != "success"
        ):
            raise ReleaseError("The latest prepublish checks must pass before approval")
        self.github(
            f"{endpoint}/pending_deployments",
            "--method",
            "POST",
            "-F",
            f"environment_ids[]={deployments[0]['environment']['id']}",
            "-f",
            "state=approved",
            "-f",
            f"comment=Approve {tag} at {head} after release checks passed.",
        )
        if self.json_output:
            print(
                json.dumps(
                    {"approved": True, "run_id": run["id"], "tag": tag, "sha": head}
                )
            )
        else:
            print(f"Approved {tag} (run {run['id']}); CI can now publish to PyPI.")
            selector = f" RUN_ID={run['id']}" if os.environ.get("RUN_ID") else ""
            print(f"Next: make release-watch{selector}")

    def release_watch(self) -> None:
        """Stream progress and return failure if the selected run fails."""
        _, run = self.release_run()
        self.run(
            "gh",
            "run",
            "watch",
            str(run["id"]),
            "--repo",
            f"github.com/{REPOSITORY}",
            "--exit-status",
            stream=True,
        )

    def validate_tag(self) -> None:
        """Release CI checks the immutable tag before granting publishing access."""
        current = read_version()
        if os.environ.get("GITHUB_REPOSITORY") != REPOSITORY:
            raise ReleaseError("Releases must run in the official repository")
        if os.environ.get("GITHUB_REF") != f"refs/tags/v{current}":
            raise ReleaseError("Release tag must match pyproject.toml version")
        head = self.run("git", "rev-parse", "HEAD", capture=True).stdout.strip()
        if not self.check_tag(current, expected_head=head):
            raise ReleaseError(f"Release tag v{current} is missing from the checkout")
        self.run("git", "fetch", "--no-tags", "origin", "main")
        self.run("git", "merge-base", "--is-ancestor", head, "FETCH_HEAD")
        self.run("uv", "lock", "--check")

    def summary(self) -> None:
        current = read_version()
        print(f"\n  {self.style(f'Release requested for physiclaw {current}', 32)}\n")
        print(
            f"  Workflow https://github.com/{REPOSITORY}/actions/workflows/release.yml"
        )
        print(f"  Git tag  https://github.com/{REPOSITORY}/tree/v{current}\n")
        print("  Next: make release-status\n")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "bump",
            "build",
            "publish",
            "release",
            "release-start",
            "release-check",
            "validate-tag",
            "release-status",
            "release-approve",
            "release-watch",
        ),
    )
    args = parser.parse_args(argv)
    release = Release()
    try:
        action = (
            "publish"
            if args.action in {"release", "release-start"}
            else args.action.replace("-", "_")
        )
        getattr(release, action)()
    except (ReleaseError, OSError, ValueError) as exc:
        print(f"\n  ERROR {exc}", file=sys.stderr)
        return exc.code if isinstance(exc, ReleaseError) else 1
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())
