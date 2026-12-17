"""Build self-contained scenes from CAD, and render those scenes with Blender."""

import hashlib
import os
import subprocess
from collections.abc import Iterable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hardware.blender.animation import camera, opener, timeline
from hardware.blender.chapters import (
    CHAPTERS,
    OPENER,
    RAILS,
    Chapter,
)
from hardware.port.filesystem import sha256_file
from hardware.scheme import BLENDER_DIR, REPO_ROOT

SOURCE = Path(__file__).resolve().parent
SCENES = BLENDER_DIR / "scenes"
CACHE = BLENDER_DIR / ".cache"


def blender(script: str, *args: str | Path, scene: Path | None = None) -> None:
    subprocess.run(
        [
            os.environ.get("BLENDER", "blender"),
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "-noaudio",
            *([scene] if scene else []),
            "--python-exit-code",
            "1",
            "--python",
            SOURCE / script,
            "--",
            *args,
        ],
        check=True,
        env={**os.environ, "ALSOFT_DRIVERS": "null"},
    )


def digest(paths: Iterable[Path], settings: str = "") -> str:
    h = hashlib.sha256(settings.encode())
    for path in paths:
        h.update(path.name.encode())
        h.update(bytes.fromhex(sha256_file(path)))
    return h.hexdigest()


def scene_inputs() -> str:
    # Include the actual CAD definitions and the manual's shared crab mark.
    hardware = SOURCE.parent
    files = [
        REPO_ROOT / "uv.lock",
        opener.CRAB,
        SOURCE / "chapters.py",
        SOURCE / "render.py",
        Path(__file__),
    ]
    for directory in (
        hardware / "parts",
        hardware / "assembly",
        SOURCE / "scene",
        SOURCE / "animation",
    ):
        files.extend(sorted(directory.rglob("*.py")))
    return digest(files)


def stamp(path: Path) -> Path:
    return CACHE / path.relative_to(BLENDER_DIR).with_suffix(path.suffix + ".sha256")


def current(path: Path, inputs: str) -> bool:
    """A hand-edited or incomplete output must not become a build input."""
    marker = stamp(path)
    return (
        path.is_file()
        and marker.is_file()
        and marker.read_text(encoding="ascii") == digest([path], inputs)
    )


def publish(source: Path, path: Path, inputs: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    source.replace(path)
    marker = stamp(path)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(digest([path], inputs), encoding="ascii")


def scene_path(chapter: Chapter) -> Path:
    return SCENES / f"{chapter.stem}.blend"


def build(chapters: Iterable[Chapter], force: bool = False) -> None:
    """Build once per invocation. The phone display comes from the actual rail scene."""
    selected = list(chapters)
    if OPENER in selected:
        selected.insert(0, RAILS)
    inputs = scene_inputs()
    needed = [
        chapter
        for chapter in dict.fromkeys(selected)
        if force or not current(scene_path(chapter), inputs)
    ]
    if not needed:
        return
    from hardware.blender.scene import cad

    CACHE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=CACHE) as work:
        root = Path(work)
        print("Building assembly parts from CAD", flush=True)
        cad.export(root)
        blender("scene/build.py", root)
        bounds = np.load(root / "bounds.npy")
        if bounds.shape != (timeline.PART_COUNT, 2, 3) or not np.isfinite(bounds).all():
            raise ValueError("Invalid part geometry in the assembly")
        # One continuous camera track keeps transitions smooth across cuts.
        clock = np.concatenate([c.times() for c in CHAPTERS[1:]])
        cameras = camera.cameras(clock, bounds, timeline.poses)
        for chapter in needed:
            print(f"Building {chapter.id} · {chapter.title}", flush=True)
            folder = root / chapter.id
            folder.mkdir()
            if chapter == OPENER:
                blender("render.py", "display", folder, scene=scene_path(RAILS))
                views, states = opener.tracks(chapter.times(), bounds, clock[-1])
                times = np.full(chapter.frames, clock[-1])
            else:
                start = chapter.offset - OPENER.frames
                frames = slice(start, start + chapter.frames)
                views, times = cameras[frames], clock[frames]
                states = timeline.poses(times, bounds)
            np.savez(
                folder / "poses.npz",
                views=views,
                states=states,
                bounds=bounds,
                times=times,
            )
            blender("animation/bake.py", folder, scene=root / "parts.blend")
            publish(folder / "animation.blend", scene_path(chapter), inputs)
            (folder / "poses.npz").unlink()


def render(chapter: Chapter, mode: str, folder: Path, final: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    blender(
        "render.py",
        mode,
        folder,
        *(["--final"] if final else []),
        scene=scene_path(chapter),
    )
