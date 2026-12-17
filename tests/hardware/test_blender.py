"""Exercise the film build graph without requiring Blender or a GPU."""

import argparse
import sys
from pathlib import Path

import numpy as np
import pytest

from hardware.blender import pipeline, video
from hardware.blender.__main__ import chapter_id, main
from hardware.blender.animation import parts, timeline
from hardware.blender.chapters import (
    ASSEMBLY,
    CHAPTERS,
    FPS,
    OPENER,
    RAILS,
    TOTAL_FRAMES,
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
    assert np.all(np.diff(np.concatenate([c.times() for c in CHAPTERS[1:]])) > 0)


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


def test_opener_builds_its_display_from_the_rail_scene(monkeypatch, tmp_path):
    pytest.importorskip("build123d")
    from hardware.blender.scene import cad

    monkeypatch.setattr(pipeline, "BLENDER_DIR", tmp_path)
    monkeypatch.setattr(pipeline, "CACHE", tmp_path / ".cache")
    monkeypatch.setattr(pipeline, "SCENES", tmp_path / "scenes")
    monkeypatch.setattr(cad, "export", lambda folder: None)
    calls = []

    def blender(script, *args, scene=None):
        folder = args[-1]
        if script == "scene/build.py":
            assert scene is None
            np.save(
                folder / "bounds.npy",
                np.tile(
                    [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]], (timeline.PART_COUNT, 1, 1)
                ),
            )
            (folder / "parts.blend").touch()
        elif script == "render.py":
            assert scene == pipeline.scene_path(RAILS)
            assert scene.is_file()
            calls.append(args[0])
            (folder / "rails.exr").touch()
        else:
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
