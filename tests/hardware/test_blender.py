"""Exercise the film build graph without requiring Blender or a GPU."""

import argparse
import shutil
import subprocess
import sys
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from hardware.blender import artwork, parts, pipeline, video
from hardware.blender.__main__ import chapter_id, main
from hardware.blender.animation import camera, handset, opener, timeline, timing
from hardware.blender.chapters import (
    ASSEMBLY,
    ASSEMBLY_CHAPTERS,
    CHAPTERS,
    CORNERS,
    END_CARD,
    FPS,
    OPENER,
    RAILS,
    TOTAL_FRAMES,
    assembly_clock,
)
from hardware.blender.scene import render
from tests.timing_helpers import PROCESS_TIMEOUT


def test_chapter_order_and_motion_keys():
    assert OPENER.id == "01"
    assert RAILS.id == "02"
    assert ASSEMBLY.id == "23"
    assert END_CARD.id == "24"
    assert END_CARD.title == "PhysiClaw.ai"
    assert END_CARD.frames == 3 * FPS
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
    clock = assembly_clock()
    assert np.all(np.diff(clock) > 0)
    assert len(clock) + OPENER.frames == END_CARD.offset


@pytest.fixture(scope="module")
def part_bounds():
    return np.tile([[-1.0] * 3, [1.0] * 3], (timeline.PART_COUNT, 1, 1))


@pytest.fixture(scope="module")
def camera_track(part_bounds):
    time = assembly_clock()
    return time, camera.cameras(time, part_bounds)


def test_assembly_cuts_hold_the_same_view(camera_track):
    _, views = camera_track
    for chapter in ASSEMBLY_CHAPTERS[1:]:
        cut = chapter.assembly_slice.start
        # Leave a stationary frame either side for the motion blur shutter.
        assert not np.diff(views[cut - 2 : cut + 2], axis=0).any(), chapter.title


def test_part_visibility_matches_across_assembly_cuts(part_bounds):
    time = assembly_clock()
    cuts = np.array([c.assembly_slice.start for c in ASSEMBLY_CHAPTERS[1:]])
    pairs = np.column_stack((cuts - 1, cuts)).ravel()
    opacity = timeline.poses(time[pairs], part_bounds)[:, :, 4]
    np.testing.assert_array_equal(opacity[::2], opacity[1::2])


def test_overviews_look_down_from_the_front_left(camera_track):
    _, views = camera_track
    # The eye is left of the centre, in front of the frame and above the bench.
    x, y, z = views[-1, 6:9]
    assert x < 0 and y < 0 and z > 0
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
        (2, [0, 3], 1),  # Both long rails close against the crossbars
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


def test_corner_plate_screws_seat_before_the_nuts_go_on(part_bounds):
    poses = timeline.poses(CORNERS.times(), part_bounds)
    for second, screw in ((3, 23), (4, 24)):
        # The screw and plate share the same lift once the head touches.
        lifted = poses[second * FPS :, :, 3]
        np.testing.assert_allclose(lifted[:, screw], lifted[:, 20], atol=1e-5)

    # Keep each nut in its slot-entry orientation until the plate lands.
    np.testing.assert_allclose(poses[6 * FPS : 15 * FPS, 21:23, 6], np.pi / 2)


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


def test_camera_closes_in_during_final_motor_tightening(camera_track):
    time, views = camera_track
    first = timing.MOUNT_TURNS[0][1]
    last = timing.MOUNT_TURNS[-1][1] + timing.TURN_DURATION
    # The short socket turns are hard to see at the tensioning distance.
    heights = views[(time >= first) & (time <= last), 12]
    assert np.all(np.diff(heights) < 0)


def test_prepared_leads_remain_visible_while_threading(part_bounds):
    chapter = CHAPTERS[16]
    leads = timeline.poses(chapter.times(), part_bounds)[:, 426:428]
    assert np.all(leads[:, :, 4] == 1)
    assert np.all(leads[:, :, 5] > 0)


def test_chapter_selection():
    assert chapter_id("1") == chapter_id("01") == OPENER
    assert chapter_id(ASSEMBLY.id) == ASSEMBLY
    assert chapter_id("24") == END_CARD
    for invalid in ("00", "-1", "25", "intro"):
        with pytest.raises(argparse.ArgumentTypeError):
            chapter_id(invalid)


def test_pictures_use_assembled_machine(monkeypatch, tmp_path):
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


@pytest.mark.parametrize("override", ["", sys.executable])
def test_worker_command(monkeypatch, mocker, tmp_path, override):
    monkeypatch.setattr(pipeline, "find_blender", lambda: "/bin/blender")
    monkeypatch.setenv("BLENDER", f'"{override}"' if override else "")
    run = mocker.patch.object(subprocess, "run")
    output = tmp_path / "render 测试"
    pipeline.render(RAILS, "movie", output, final=True)
    run.assert_called_once()
    (command,) = run.call_args.args
    assert command[0] == (override or "/bin/blender")
    assert pipeline.scene_path(RAILS) in command
    assert command[command.index("--python") + 1] == pipeline.SOURCE / "worker.py"
    assert command[command.index("--") + 1 :] == ["movie", output, "--final"]


@pytest.mark.parametrize("override", ["", "missing.exe"])
def test_missing_blender_stops_before_cad(scene_output, monkeypatch, override):
    monkeypatch.setenv("BLENDER", override)
    monkeypatch.setattr(pipeline, "find_blender", lambda: None)
    with pytest.raises(FileNotFoundError, match=override or "set BLENDER"):
        pipeline.build([RAILS])
    assert not pipeline.CACHE.exists()


@pytest.mark.parametrize("missing", ["ffmpeg", "ffprobe", "libx264"])
def test_video_preflight_runs_before_scene_build(monkeypatch, mocker, capsys, missing):
    monkeypatch.setattr(sys, "argv", ["blender", "--video", "24"])
    monkeypatch.setattr(shutil, "which", lambda name: None if name == missing else name)
    mocker.patch.object(subprocess, "check_output", return_value=b" V....D libx264rgb")
    build = mocker.patch.object(pipeline, "build")
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 1
    assert missing in capsys.readouterr().err
    build.assert_not_called()


def test_video_commands_use_the_discovered_executables(tmp_path, monkeypatch, mocker):
    tools = {
        name: str(tmp_path / "Video 工具" / name) for name in ("ffmpeg", "ffprobe")
    }
    monkeypatch.setattr(shutil, "which", tools.get)
    probe = mocker.patch.object(
        subprocess, "check_output", return_value=b" V....D libx264"
    )
    run = mocker.patch.object(subprocess, "run")
    video.require_tools(encode=False)
    probe.assert_not_called()
    video.require_tools(encode=True)
    assert probe.call_args.args[0][0] == tools["ffmpeg"]
    video.ffmpeg("-version")
    assert run.call_args.args[0][0] == tools["ffmpeg"]
    probe.return_value = b'{"streams":[]}'
    with pytest.raises(ValueError, match="one video track"):
        video.check_video(tmp_path / "chapter.mp4", 72, 540)
    assert probe.call_args.args[0][0] == tools["ffprobe"]


def test_cached_scene_path_on_legacy_output_stream(scene_output, tmp_path, monkeypatch):
    source = tmp_path / "test.blend"
    source.touch()
    pipeline.publish(source, pipeline.scene_path(RAILS), pipeline.scene_inputs())
    monkeypatch.setenv("PYTHONIOENCODING", "cp1252:strict")
    monkeypatch.setenv("BLENDER", str(tmp_path / "missing.exe"))
    output = subprocess.check_output(
        [sys.executable, "-m", "hardware", "blender", RAILS.id],
        timeout=PROCESS_TIMEOUT,
    )
    assert b"chapter-02.blend" in output


def _cycles_device(backend, *, final=False, driver=True, oidn=True):
    bpy = MagicMock()
    prefs = bpy.context.preferences.addons["cycles"].preferences
    gpu = SimpleNamespace(type=backend, name="GPU", meets_driver_requirement=driver)
    cpu = SimpleNamespace(type="CPU", name="CPU", use=True)
    prefs.get_device_types.return_value = [(backend,)]
    prefs.get_devices_for_type.return_value = [gpu, cpu]
    prefs.has_oidn_gpu_devices.return_value = oidn
    scene = bpy.context.scene
    scene.get.return_value = False
    render.configure(scene)
    assert scene.cycles.device == "CPU"
    modules = {
        "hardware.blender.scene.api": SimpleNamespace(bpy=bpy),
        "hardware.blender.scene.studio": MagicMock(),
    }
    with patch.dict(sys.modules, modules):
        render.run("movie", Path("frames"), final=final)
    bpy.ops.render.render.assert_called_once_with(animation=True)
    assert scene.render.resolution_y == (1080 if final else 540)
    if scene.cycles.device == "GPU":
        prefs.get_devices_for_type.assert_called_once_with(backend)
        assert prefs.compute_device_type == backend
        assert gpu.use and not cpu.use
    cycles = scene.cycles
    return cycles.device, cycles.denoiser, cycles.denoising_use_gpu


def test_metal_denoising():
    expected = ("GPU", "OPENIMAGEDENOISE", True)
    assert _cycles_device("METAL") == expected
    assert _cycles_device("METAL", final=True) == expected
    assert _cycles_device("METAL", oidn=False) == ("GPU", "OPENIMAGEDENOISE", False)


def test_optix_denoising():
    assert _cycles_device("OPTIX", oidn=False) == ("GPU", "OPTIX", True)
    assert _cycles_device("OPTIX", final=True) == ("GPU", "OPENIMAGEDENOISE", True)


def test_cycles_without_a_usable_gpu():
    expected = ("CPU", "OPENIMAGEDENOISE", False)
    assert _cycles_device("NONE") == expected
    assert _cycles_device("METAL", driver=False) == expected


def test_shared_scene_cache_excludes_artwork_music_and_video(monkeypatch, tmp_path):
    source = tmp_path / "blender"
    monkeypatch.setattr(pipeline, "SOURCE", source)
    before = pipeline.scene_inputs()
    for name in ("animation/shots/frame.py", "bake/belts.py", "scene/studio.py"):
        module = source / name
        module.parent.mkdir(parents=True)
        module.write_text("settings = 1", encoding="utf-8")
        after = pipeline.scene_inputs()
        assert after != before
        before = after
    (source / "music").mkdir()
    (source / "music/score.py").touch()
    (source / "artwork.py").touch()
    (source / "video.py").touch()
    assert pipeline.scene_inputs() == before


def test_music_phrases_fit_between_picture_cues():
    pytest.importorskip("scipy")
    from hardware.blender.music.arrangement import CHORDS, MOVEMENTS, WIDE_SHOT

    starts = [start for start, _ in MOVEMENTS]
    assert starts[0] == OPENER.frames / FPS
    assert np.all(np.diff([*starts, WIDE_SHOT, END_CARD.offset / FPS]) > 0)
    for _, phrases in MOVEMENTS:
        assert phrases
        for phrase in phrases:
            chords = phrase.chords.split()
            assert len(chords) == 4
            assert all(chord in CHORDS for chord in chords)
            for line in (phrase.melody, phrase.answer):
                assert all(0 <= beat < 16 and 0 <= pitch <= 127 for beat, pitch in line)
                assert all(a < b for (a, _), (b, _) in pairwise(line))


def test_music_cache_follows_retimed_cuts_and_rail_motion(monkeypatch, tmp_path):
    monkeypatch.setattr(pipeline, "SOURCE", tmp_path)
    chapters = tmp_path / "chapters.py"
    rails = tmp_path / "animation/timing.py"
    rails.parent.mkdir()
    chapters.write_text("cuts = [24, 48]", encoding="utf-8")
    rails.write_text("RAIL_TRANSFER = (1, 2)", encoding="utf-8")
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
        file.write_text(text, encoding="utf-8")
    video.soundtrack.__wrapped__()
    assert len(set(keys)) == 3


@pytest.fixture
def scene_output(tmp_path, monkeypatch):
    root = tmp_path / "Windows 测试" / "blender"
    monkeypatch.setenv("PHYSICLAW_HW_OUTPUT", str(root.parent))
    monkeypatch.setenv("BLENDER", sys.executable)
    monkeypatch.setattr(pipeline, "BLENDER_DIR", root)
    monkeypatch.setattr(pipeline, "CACHE", root / ".cache")
    monkeypatch.setattr(pipeline, "SCENES", root / "scenes")
    monkeypatch.setattr(
        artwork,
        "render",
        lambda name, folder, converter: (folder / f"{name}.png").touch(),
    )


def test_opener_builds_its_display_from_the_rail_scene(
    monkeypatch, scene_output, part_bounds
):
    pytest.importorskip("build123d")
    from hardware.blender import cad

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
                    assert (folder / "home.png").is_file()
                    assert (folder / "icon.png").is_file()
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


def test_librsvg_keeps_original_artwork(tmp_path, mocker):
    converter = "/opt/homebrew/bin/rsvg-convert"
    run = mocker.patch.object(subprocess, "run")
    artwork.render("home", tmp_path, converter)
    run.assert_called_once()
    assert run.call_args.args[0] == [converter, "-o", tmp_path / "home.png"]
    svg = run.call_args.kwargs["input"].decode()
    assert 'font-family="Adwaita Sans,sans-serif"' in svg
    assert "@CRAB@" not in svg
    assert "#6e240c" in svg


@pytest.mark.parametrize(
    "name, size", [("home", (1320, 2868)), ("icon", (660, 660)), ("end", (3840, 2160))]
)
def test_artwork_without_librsvg(tmp_path, name, size):
    artwork.render(name, tmp_path, None)
    with Image.open(tmp_path / f"{name}.png") as image:
        assert image.size == size
        image.verify()


def test_end_card_builds_without_the_parts_scene(scene_output, monkeypatch):
    calls = []

    def blender(stage, folder, *, scene=None):
        assert (folder / "end.png").is_file()
        calls.append((stage, folder.name, scene))
        (folder / "animation.blend").touch()

    monkeypatch.setattr(pipeline, "blender", blender)
    pipeline.build([END_CARD])
    pipeline.build([END_CARD])
    assert calls == [("bake", END_CARD.id, None)]
    assert pipeline.scene_path(END_CARD).is_file()


def test_artwork_changes_only_rebuild_scenes_that_use_it(
    scene_output, monkeypatch, tmp_path
):
    crab = tmp_path / "crab.svg"
    crab.write_text("first", encoding="utf-8")
    monkeypatch.setattr(handset, "CRAB", crab)
    rails = tmp_path / "rails.blend"
    rails.touch()
    pipeline.publish(rails, pipeline.scene_path(RAILS), pipeline.scene_inputs())
    converters = []
    monkeypatch.setattr(
        artwork, "render", lambda name, folder, converter: converters.append(converter)
    )
    monkeypatch.setattr(
        pipeline, "blender", lambda stage, folder: (folder / "animation.blend").touch()
    )
    tools: dict[str, str | None] = {sys.executable: sys.executable}
    monkeypatch.setattr(shutil, "which", tools.get)
    for converter in (None, "/bin/rsvg-convert", None):
        tools["rsvg-convert"] = converter
        pipeline.build([END_CARD, RAILS])
        pipeline.build([END_CARD, RAILS])
    crab.write_text("second", encoding="utf-8")
    pipeline.build([END_CARD, RAILS])
    assert converters == [None, "/bin/rsvg-convert", None, None]


def test_resume_keeps_complete_frames_unless_forced(scene_output, monkeypatch):
    pipeline.CACHE.mkdir(parents=True)
    pipeline.SCENES.mkdir()
    pipeline.scene_path(RAILS).touch()
    monkeypatch.setattr(video, "soundtrack", lambda: None)
    seen = []

    def interrupt(chapter, mode, folder, final):
        seen.append(sorted(frame.name for frame in folder.glob("shot-*.bmp")))
        Image.new("RGB", (960, 540), "white").save(folder / "shot-0001.bmp")
        (folder / "shot-0002.bmp").write_bytes(b"BM")
        raise InterruptedError

    monkeypatch.setattr(pipeline, "render", interrupt)
    for force in (False, False, True):
        with pytest.raises(InterruptedError):
            video.chapter_video(
                RAILS, pipeline.CACHE.parent / "draft", final=False, force=force
            )
    assert seen == [[], ["shot-0001.bmp"], []]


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
        assert lines[-1] == "title=24 · PhysiClaw.ai"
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
