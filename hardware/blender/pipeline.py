"""Build self-contained scenes from CAD, and render those scenes with Blender."""

import hashlib
import os
import shutil
import subprocess
from collections.abc import Iterable
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from hardware.blender import artwork
from hardware.blender.animation import camera, handset, opener, timeline
from hardware.blender.chapters import END_CARD, OPENER, RAILS, Chapter, assembly_clock
from hardware.blender.scene.render import Settings
from hardware.port.desktop import find_blender
from hardware.port.filesystem import sha256_file
from hardware.scheme import BLENDER_DIR, REPO_ROOT

SOURCE = Path(__file__).resolve().parent
SCENES = BLENDER_DIR / "scenes"
CACHE = BLENDER_DIR / ".cache"


def _blender_executable() -> str:
    override = os.environ.get("BLENDER")
    executable = shutil.which(override.strip('"')) if override else find_blender()
    if not executable:
        source = f" at BLENDER={override}" if override else ""
        raise FileNotFoundError(
            f"Blender not found{source}. Install Blender 5.x or set BLENDER to its executable path."
        )
    return executable


def blender(
    stage: str,
    folder: Path,
    *,
    scene: Path | None = None,
    settings: Settings | None = None,
    quiet: bool = False,
) -> None:
    """Run one build or render stage in Blender's embedded Python."""
    quiet = quiet and os.environ.get("VERBOSE") != "1"
    subprocess.run(
        [
            _blender_executable(),
            # Quiet must precede -b to suppress the startup banner as well.
            *(["--quiet"] if quiet else []),
            "-b",
            "--factory-startup",
            "--disable-autoexec",
            "-noaudio",
            *([scene] if scene else []),
            "--python-exit-code",
            "1",
            "--python",
            SOURCE / "worker.py",
            "--",
            stage,
            folder,
            *([str(settings.height), settings.quality] if settings else []),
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
    """Hash the sources shared by all scenes."""
    hardware = SOURCE.parent
    files = [REPO_ROOT / "uv.lock"]
    for directory in (hardware / "parts", hardware / "assembly"):
        files.extend(sorted(directory.rglob("*.py")))
    files.extend(
        path
        for path in sorted(SOURCE.rglob("*.py"))
        if path.relative_to(SOURCE).parts[0]
        not in {"__main__.py", "artwork.py", "music", "progress.py", "video.py"}
    )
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


def build(
    chapters: Iterable[Chapter], force: bool = False, *, for_video: bool = False
) -> None:
    """Build once per invocation. The phone display comes from the actual rail scene."""
    selected = list(chapters)
    if OPENER in selected:
        selected.insert(0, RAILS)
    sources = scene_inputs()
    converter = None
    artwork_inputs = sources
    if OPENER in selected or END_CARD in selected:
        converter = shutil.which("rsvg-convert")
        artwork_inputs = digest(
            [SOURCE / "artwork.py", handset.CRAB],
            f"{sources}:{converter or 'resvg-py'}",
        )
    needed = {}
    unique = dict.fromkeys(selected)
    for chapter in unique:
        inputs = artwork_inputs if chapter in (OPENER, END_CARD) else sources
        if force or not current(scene_path(chapter), inputs):
            needed[chapter] = inputs
    if for_video:
        print(
            f"Scenes      {len(needed)} to build, {len(unique) - len(needed)} cached",
            flush=True,
        )
    if not needed:
        return
    # Fail before exporting the full CAD assembly on a misconfigured machine.
    _blender_executable()
    run = partial(blender, quiet=True) if for_video else blender
    CACHE.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=CACHE) as work:
        root = Path(work)
        # The end card needs only the artwork, even on a fresh checkout.
        if END_CARD in needed:
            print(f"  Building scene {END_CARD.id} · {END_CARD.title}", flush=True)
            inputs = needed.pop(END_CARD)
            folder = root / END_CARD.id
            folder.mkdir()
            artwork.render("end", folder, converter)
            run("bake", folder)
            publish(folder / "animation.blend", scene_path(END_CARD), inputs)
            if not needed:
                return

        from hardware.blender import cad

        print("  Building assembly parts from CAD...", flush=True)
        cad.export(root)
        run("build", root)
        bounds = np.load(root / "bounds.npy")
        if bounds.shape != (timeline.PART_COUNT, 2, 3) or not np.isfinite(bounds).all():
            raise ValueError("Invalid part geometry in the assembly")
        # One continuous camera track keeps transitions smooth across cuts.
        clock = assembly_clock()
        cameras = camera.cameras(clock, bounds)
        for chapter, inputs in needed.items():
            print(f"  Building scene {chapter.id} · {chapter.title}", flush=True)
            folder = root / chapter.id
            folder.mkdir()
            if chapter == OPENER:
                artwork.render("home", folder, converter)
                artwork.render("icon", folder, converter)
                run("display", folder, scene=scene_path(RAILS))
                views, states = opener.tracks(
                    chapter.times(), bounds, clock[-1], cameras[-1]
                )
                times = np.full(chapter.frames, clock[-1])
            else:
                frames = chapter.assembly_slice
                views, times = cameras[frames], clock[frames]
                states = timeline.poses(times, bounds)
            np.savez(
                folder / "poses.npz",
                views=views,
                states=states,
                bounds=bounds,
                times=times,
            )
            run("bake", folder, scene=root / "parts.blend")
            publish(folder / "animation.blend", scene_path(chapter), inputs)
            (folder / "poses.npz").unlink()


def render(chapter: Chapter, mode: str, folder: Path, settings: Settings) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    blender(
        mode,
        folder,
        scene=scene_path(chapter),
        settings=settings,
        quiet=mode == "movie",
    )
