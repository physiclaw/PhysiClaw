"""Exercise the film build graph without requiring Blender or a GPU."""

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from hardware.blender import parts, pipeline, video
from hardware.blender.__main__ import chapter_id, main
from hardware.blender.animation import camera, handset, opener, timeline, timing
from hardware.blender.chapters import (
    ASSEMBLY,
    CHAPTERS,
    FPS,
    OPENER,
    RAILS,
    TOTAL_FRAMES,
    assembly_clock,
)


def test_chapter_order_and_motion_keys():
    assert OPENER.id == "01"
    assert RAILS.id == "02"
    assert ASSEMBLY.id == "23"
    assert OPENER.frames / FPS == 9.5
    assert len(set(parts.NAMES)) == timeline.PART_COUNT
    assert len(parts.CAD_CHANNELS) == 334
    assert parts.CAD_CHANNELS[71] == ("linear_10_y", "Linear rail")
    assert parts.CAD_CHANNELS[277] == ("camera_20_gooseneck", "neck")
    assert parts.CAD_CHANNELS[287] == ("board_30_pcb", "pcb")
    assert parts.CAD_CHANNELS[324] == ("wire_10_tmc2209", "carrier")
    cursor = 0
    for number, chapter in enumerate(CHAPTERS, 1):
        assert chapter.id == f"{number:02d}"
        assert chapter.stem == f"chapter-{number:02d}"
        assert chapter.offset == cursor
        assert chapter.keys[0][0] == 0
        assert np.all(np.diff(chapter.keys, axis=0) > 0)
        assert len(chapter.times()) == chapter.frames
        cursor += chapter.frames
    assert cursor == TOTAL_FRAMES
    assert np.all(np.diff(assembly_clock()) > 0)


@pytest.fixture(scope="module")
def part_bounds():
    return np.tile([[-1.0] * 3, [1.0] * 3], (timeline.PART_COUNT, 1, 1))


@pytest.fixture(scope="module")
def camera_track(part_bounds):
    time = assembly_clock()
    return time, camera.cameras(time, part_bounds)


def test_assembly_cuts_hold_the_same_view(camera_track):
    _, views = camera_track
    for chapter in CHAPTERS[2:]:
        cut = chapter.assembly_slice.start
        # Leave a stationary frame either side for the motion blur shutter.
        assert not np.diff(views[cut - 2 : cut + 2], axis=0).any(), chapter.title


def test_overviews_keep_the_same_screen_direction(camera_track):
    _, views = camera_track
    # Return to the same side of the frame as more hardware is added.
    for number in (*range(2, 14), 16, 18, 19, 20):
        start = CHAPTERS[number - 1].assembly_slice.start
        np.testing.assert_allclose(views[start, :9], views[-1, :9])


def test_opener_matches_finished_machine_and_rail_display(camera_track, part_bounds):
    time, views = camera_track
    opening, _ = opener.tracks(OPENER.times(), part_bounds, time[-1], views[-1])
    np.testing.assert_allclose(opening[0], views[-1], atol=1e-6)
    np.testing.assert_allclose(
        opening[-1, :9].reshape(3, 3), np.diag([1, -1, 1]), atol=1e-6
    )
    np.testing.assert_allclose(
        opening[-1, 9:],
        [handset.CX, handset.CY, handset.TOP, handset.SCREEN_W * 9 / 16],
    )


def test_camera_holds_for_insertions(camera_track, part_bounds):
    time, views = camera_track
    # Read the action frames from the part tracks so the test follows edits.
    for number, components, channel in (
        (7, [222, 223, 224, 225], 6),  # Motor A screw turns
        (8, [232, 233, 234, 235], 6),  # Motor B screw turns
        (9, [241, 242, 244, 245], 6),  # Pulley set screws
        (17, [258, 259], 2),  # Housing screws
        # Motor plugs move along X, board plugs along Y, then both leads descend.
        (22, [440, 432, 442, 434, 426, 427], [1, 1, 2, 2, 10, 10]),
    ):
        chapter = CHAPTERS[number - 1]
        span = chapter.assembly_slice
        poses = timeline.poses(time[span], part_bounds)
        moving = np.diff(poses[:, components, channel], axis=0) != 0
        assert moving.any(axis=0).all()
        assert not np.diff(views[span], axis=0)[moving.any(axis=1)].any(), chapter.title


def test_camera_motion_uses_playback_frames(camera_track, part_bounds):
    time, views = camera_track
    # Change the pace of the assembly inside a zoom and a frame flip,
    # leaving the frames at either end of each camera move unchanged.
    retimed = time.copy()
    for start, end in ((13.996, 14.053), (44.967, 45.164)):
        section = retimed[slice(*time.searchsorted([start, end]))]
        progress = np.linspace(0, 1, len(section)) ** 2
        section[:] = section[0] + (section[-1] - section[0]) * progress
    np.testing.assert_allclose(camera.cameras(retimed, part_bounds), views)


def test_camera_tracks_the_loaded_rails(camera_track, part_bounds):
    time, views = camera_track
    start, end = time.searchsorted(timing.RAIL_TRANSFER)
    span = slice(start - 1, end + 1)
    rail_y = timeline.poses(time[span], part_bounds)[:, 71, 2]
    camera_y = views[span, 10]

    def progress(y):
        return (y - y[0]) / (y[-1] - y[0])

    np.testing.assert_allclose(progress(camera_y), progress(rail_y), atol=1e-6)


def test_chapter_selection():
    assert chapter_id("1") == chapter_id("01") == OPENER
    assert chapter_id(ASSEMBLY.id) == ASSEMBLY
    for invalid in ("00", "-1", "24", "intro"):
        with pytest.raises(argparse.ArgumentTypeError):
            chapter_id(invalid)


def test_pictures_use_final_chapter(monkeypatch, tmp_path):
    from hardware.blender import __main__ as command

    calls = []
    monkeypatch.setattr(command, "BLENDER_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["blender", "--pictures", "--final"])
    monkeypatch.setattr(
        pipeline, "build", lambda chapters, force: calls.append(chapters)
    )
    monkeypatch.setattr(pipeline, "render", lambda *args: calls.append(args))
    main()
    assert calls == [
        [ASSEMBLY],
        (ASSEMBLY, "pictures", tmp_path / "final/pictures", True),
    ]


def test_worker_receives_the_scene_and_render_settings(monkeypatch, tmp_path):
    commands = []
    monkeypatch.setattr(
        subprocess, "run", lambda command, **kwargs: commands.append(command)
    )
    output = tmp_path / "render frames"
    pipeline.render(RAILS, "movie", output, final=True)
    (command,) = commands
    assert pipeline.scene_path(RAILS) in command
    assert command[command.index("--python") + 1] == pipeline.SOURCE / "worker.py"
    assert command[command.index("--") + 1 :] == ["movie", output, "--final"]


def test_scene_cache_tracks_nested_modules_independently_of_music(
    monkeypatch, tmp_path
):
    source = tmp_path / "blender"
    monkeypatch.setattr(pipeline, "SOURCE", source)
    before = pipeline.scene_inputs()
    for name in ("animation/shots/frame.py", "bake/belts.py", "scene/studio.py"):
        module = source / name
        module.parent.mkdir(parents=True)
        module.write_text("settings = 1")
        after = pipeline.scene_inputs()
        assert after != before
        before = after
    (source / "music").mkdir()
    (source / "music/score.py").touch()
    (source / "video.py").touch()
    assert pipeline.scene_inputs() == before


def test_music_phrases_fit_between_picture_cues():
    pytest.importorskip("scipy")
    from hardware.blender.music.arrangement import CHORDS, MOVEMENTS, WIDE_SHOT

    starts = [start for start, _ in MOVEMENTS]
    assert starts[0] == OPENER.frames / FPS
    assert np.all(np.diff([*starts, WIDE_SHOT, TOTAL_FRAMES / FPS]) > 0)
    for _, phrases in MOVEMENTS:
        assert phrases
        for phrase in phrases:
            chords = phrase.chords.split()
            assert len(chords) == 4
            assert all(chord in CHORDS for chord in chords)
            assert all(0 <= beat < 16 for beat, _ in phrase.melody)


def test_music_cache_follows_retimed_cuts_and_rail_motion(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "SOURCE", tmp_path)
    chapters = tmp_path / "chapters.py"
    rails = tmp_path / "animation/timing.py"
    rails.parent.mkdir()
    chapters.write_text("cuts = [24, 48]")
    rails.write_text("RAIL_TRANSFER = (1, 2)")
    keys = []

    def current(path, key):
        assert path == video.MUSIC
        keys.append(key)
        return True

    monkeypatch.setattr(pipeline, "current", current)
    for file, text in (
        (chapters, "cuts = [36, 36]"),
        (rails, "RAIL_TRANSFER = (2, 3)"),
    ):
        video.soundtrack.__wrapped__()
        file.write_text(text)
    video.soundtrack.__wrapped__()
    assert len(set(keys)) == 3


def test_opener_builds_its_display_from_the_rail_scene(
    monkeypatch, tmp_path, part_bounds
):
    pytest.importorskip("build123d")
    from hardware.blender import cad

    monkeypatch.setattr(pipeline, "BLENDER_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "CACHE", tmp_path / ".cache")
    monkeypatch.setattr(pipeline, "SCENES", tmp_path / "scenes")
    monkeypatch.setattr(cad, "export", lambda folder: None)
    calls = []

    def blender(stage, folder, *, scene=None):
        if stage == "build":
            assert scene is None
            np.save(folder / "bounds.npy", part_bounds)
            (folder / "parts.blend").touch()
        elif stage == "display":
            assert scene == pipeline.scene_path(RAILS)
            assert scene.is_file()
            calls.append(stage)
            (folder / "rails.exr").touch()
        else:
            assert stage == "bake"
            assert scene.name == "parts.blend"
            calls.append(folder.name)
            with np.load(folder / "poses.npz") as data:
                assert data["views"].shape == (chapter_id(folder.name).frames, 13)
                if folder.name == OPENER.id:
                    assert (folder / "rails.exr").is_file()
            (folder / "animation.blend").write_bytes(b"generated")

    monkeypatch.setattr(pipeline, "blender", blender)
    pipeline.build([OPENER])
    assert calls == ["02", "display", "01"]
    calls.clear()
    pipeline.build([OPENER])
    assert calls == []
    pipeline.scene_path(OPENER).write_bytes(b"edited")
    pipeline.build([OPENER])
    assert calls == ["display", "01"]
    assert pipeline.scene_path(OPENER).read_bytes() == b"generated"


def test_join_uses_one_continuous_score_and_ordered_chapters(tmp_path, monkeypatch):
    for chapter in CHAPTERS:
        (tmp_path / f"{chapter.stem}.mp4").touch()
    monkeypatch.setattr(video, "soundtrack", lambda: None)
    monkeypatch.setattr(video, "check_video", lambda *args: None)

    def mux(output, frames, *args, chapter_file, ending, height):
        assert frames == TOTAL_FRAMES
        assert height == 540
        assert ending
        files = Path(args[-1]).read_text(encoding="utf-8").splitlines()[::2]
        assert files == [f"file ../{c.stem}.mp4" for c in CHAPTERS]
        lines = chapter_file.read_text(encoding="utf-8").splitlines()
        assert [s for s in lines if s.startswith("START=")] == [
            f"START={c.offset}" for c in CHAPTERS
        ]
        assert lines[-2] == f"END={TOTAL_FRAMES}"
        output.touch()

    monkeypatch.setattr(video, "mux", mux)
    video.join(tmp_path, final=False)
    assert (tmp_path / "PhysiClaw-assembly.mp4").is_file()


def test_join_checks_for_missing_videos_before_generating_music(tmp_path, monkeypatch):
    monkeypatch.setattr(
        video, "soundtrack", lambda: pytest.fail("Unexpected music build")
    )
    with pytest.raises(ValueError, match="chapter-01.mp4"):
        video.join(tmp_path, final=False)
