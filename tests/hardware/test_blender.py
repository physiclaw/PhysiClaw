"""Exercise the film build graph without requiring Blender or a GPU."""

import argparse
import io
import shutil
import subprocess
import sys
from collections.abc import Callable
from dataclasses import replace
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from hardware.blender import artwork, parts, pipeline, progress, video
from hardware.blender.__main__ import chapter_id, main
from hardware.blender.animation import camera, handset, opener, timeline, timing
from hardware.blender.animation.motion.tracks import Motion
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
from hardware.blender.scene.render import Settings
from tests.timing_helpers import PROCESS_TIMEOUT

DEFAULT_SETTINGS = Settings()
RENDER_CASES = [
    ([], 540, "high"),
    (["--resolution", "1080p"], 1080, "high"),
    (["--quality", "low"], 540, "low"),
    (["--resolution", "1080p", "--quality", "low"], 1080, "low"),
]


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


def test_contact_shadows_follow_staged_parts_only_during_fades(part_bounds):
    states = Motion(np.arange(4, dtype=float), part_bounds).state
    # The loose beam starts in front of its installed position.
    states[:3, 133, 1:4] = timing.BEAM_STAGE
    states[:, 133, 4] = [0, 0.1, 0.8, 1]
    # All four parts of the USB plug must share one footprint.
    states[:, 379:383, 1] = [10, 20, 30, 40]
    states[:, 379:383, 4] = [[0.0], [0.0], [0.25], [1.0]]
    beam, plug = timeline.contact_fades(states, part_bounds)
    center = np.array(timing.BEAM_STAGE[:2]) * 0.001
    np.testing.assert_allclose(beam[0], [center - 0.031, center + 0.031])
    np.testing.assert_allclose(beam[1], [1, 0.1, 0.8, 1])
    np.testing.assert_allclose(plug[0], [[0.009, -0.001], [0.041, 0.001]])
    np.testing.assert_allclose(plug[1], [1, 1, 0.25, 1])
    assert not timeline.contact_fades(states[[0, 3]], part_bounds)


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


@pytest.mark.parametrize(
    ("wheel", "side", "tighten"), [(240, 1, 17.42), (243, -1, 18.39)]
)
def test_set_screws_follow_the_drive_pulley(part_bounds, wheel, side, tighten):
    bounds = part_bounds.copy()
    screws = slice(wheel + 1, wheel + 3)
    offsets = side * np.array([[4.5, 0], [0, -5]])
    bounds[screws, :, :2] += offsets[:, None]
    # Chapter 09 tightens each screw on its own axis. The travel checks
    # in chapters 15 and 21 turn the entire hub around the motor shaft.
    tightening, belt, tube = timeline.poses(np.array([tighten, 35.43, 50.36]), bounds)
    assert tightening[wheel + 1, 6] != 0
    np.testing.assert_array_equal(tightening[screws, 7], [1, 2])
    for pose in (belt, tube):
        angle = pose[wheel, 6]
        assert angle != 0
        c, s = np.cos(angle), np.sin(angle)
        np.testing.assert_allclose(
            offsets + pose[screws, 1:3], offsets @ [[c, s], [-s, c]], atol=1e-6
        )
        np.testing.assert_array_equal(pose[screws, 6], angle)
        np.testing.assert_array_equal(pose[screws, 7], 3)


def test_prepared_leads_remain_visible_while_threading(part_bounds):
    chapter = CHAPTERS[16]
    leads = timeline.poses(chapter.times(), part_bounds)[:, 426:428]
    assert np.all(leads[:, :, 4] == 1)
    assert np.all(leads[:, :, 5] > 0)


def test_motor_cables_follow_both_plug_insertions(part_bounds):
    poses = timeline.poses(CHAPTERS[21].times(), part_bounds)
    for plug in (432, 440):
        motor, board = poses[:, plug, 1], poses[:, plug + 2, 2]
        assert motor.any() and board.any()
        assert motor[-1] == board[-1] == 0
        np.testing.assert_array_equal(poses[:, plug + 1, 1], motor)
        np.testing.assert_array_equal(poses[:, plug + 3, 2], board)
        for wire in range(plug + 4, plug + 8):
            np.testing.assert_array_equal(poses[:, wire, 1], motor)
            np.testing.assert_array_equal(poses[:, wire, 9], board)


def test_chapter_selection():
    assert chapter_id("1") == chapter_id("01") == OPENER
    assert chapter_id(ASSEMBLY.id) == ASSEMBLY
    assert chapter_id("24") == END_CARD
    for invalid in ("00", "-1", "25", "intro"):
        with pytest.raises(argparse.ArgumentTypeError):
            chapter_id(invalid)


@pytest.mark.parametrize(("flags", "height", "quality"), RENDER_CASES)
def test_pictures_use_assembled_machine(monkeypatch, tmp_path, flags, height, quality):
    from hardware.blender import __main__ as command

    calls = []
    monkeypatch.setattr(command, "BLENDER_DIR", tmp_path)
    monkeypatch.setattr(sys, "argv", ["blender", "--pictures", *flags])
    monkeypatch.setattr(
        pipeline, "build", lambda chapters, force: calls.append(chapters)
    )
    monkeypatch.setattr(pipeline, "render", lambda *args: calls.append(args))
    main()
    folder = tmp_path / f"{height}p" / quality / "pictures"
    assert calls == [
        [ASSEMBLY],
        (ASSEMBLY, "pictures", folder, Settings(height, quality)),
    ]


@pytest.mark.parametrize("override", ["", sys.executable])
@pytest.mark.parametrize("verbose", ["", "1"])
def test_worker_command(monkeypatch, mocker, tmp_path, override, verbose):
    monkeypatch.setattr(pipeline, "find_blender", lambda: "/bin/blender")
    monkeypatch.setenv("BLENDER", f'"{override}"' if override else "")
    monkeypatch.setenv("VERBOSE", verbose)
    run = mocker.patch.object(subprocess, "run")
    output = tmp_path / "render 测试"
    pipeline.render(RAILS, "movie", output, Settings(1080, "low"))
    run.assert_called_once()
    (command,) = run.call_args.args
    assert command[0] == (override or "/bin/blender")
    if verbose:
        assert "--quiet" not in command
    else:
        assert command[1:3] == ["--quiet", "-b"]
    assert pipeline.scene_path(RAILS) in command
    assert command[command.index("--python") + 1] == pipeline.SOURCE / "worker.py"
    assert command[command.index("--") + 1 :] == ["movie", output, "1080", "low"]


def terminal(monkeypatch, encoding, columns):
    stream = io.TextIOWrapper(io.BytesIO(), encoding=encoding, newline="")
    monkeypatch.setattr(sys, "stdout", stream)
    monkeypatch.setattr(stream, "isatty", lambda: True)
    monkeypatch.setenv("COLUMNS", str(columns))
    monkeypatch.setenv("TERM", "xterm")
    monkeypatch.delenv("CI", raising=False)
    monkeypatch.delenv("VERBOSE", raising=False)
    monkeypatch.setenv("NO_COLOR", "1")
    return stream


def report_frames(folder, total, *, interrupt_after=None):
    handlers: list[Callable[..., None]] = []
    try:
        with progress.frame_progress(handlers, folder, total):
            for _ in range(interrupt_after or total):
                handlers[0]()
            if interrupt_after:
                raise InterruptedError
    finally:
        assert not handlers


def test_live_frame_progress_after_resume(monkeypatch, mocker, tmp_path):
    stream = terminal(monkeypatch, "utf-8", 80)
    mocker.patch.object(progress, "time").monotonic.side_effect = [0, 2, 4, 6]
    (tmp_path / "shot-0001.bmp").touch()
    (tmp_path / "shot-0004.bmp").touch()
    with pytest.raises(InterruptedError):
        report_frames(tmp_path, 8, interrupt_after=3)
    stream.seek(0)
    output = stream.read()
    assert "Reusing 2/8 frames" in output
    assert "5/8 frames  Elapsed 00:00:06  ETA 00:00:06" in output
    assert output.count("\r") == 3 and output.endswith("\n")


@pytest.mark.parametrize("columns", [24, 40, 60, 80, 120])
@pytest.mark.parametrize("encoding", ["utf-8", "ascii"])
def test_progress_fits_and_aligns(monkeypatch, mocker, tmp_path, columns, encoding):
    stream = terminal(monkeypatch, encoding, columns)
    mocker.patch.object(progress, "time").monotonic.side_effect = range(0, 4400, 400)
    report_frames(tmp_path, 10)
    stream.seek(0)
    rows = stream.read().splitlines()[1:]
    assert len(rows) == 10
    assert all(len(row) < columns and "\033" not in row for row in rows)
    assert len({row.index("/10") for row in rows}) == 1
    assert "100%  10/10" in rows[-1]
    if columns >= 80:
        assert "ETA --:--:--" in rows[0]
        assert "Elapsed 01:00:00  ETA 00:06:40" in rows[8]
        assert ("━" if encoding == "utf-8" else "=") in rows[-1]


@pytest.mark.parametrize("encoding", ["utf-8", "ascii"])
def test_scene_preparation_stays_on_one_line(
    monkeypatch, mocker, encoding, scene_output
):
    stream = terminal(monkeypatch, encoding, 42)
    launch = mocker.patch.object(subprocess, "Popen")
    child = launch.return_value.__enter__.return_value
    child.stdout = [
        "Scenes      2 to build, 0 cached\n",
        "  Building assembly parts from CAD...\n",
        "  Building scene 02 · Frame rails and slide-in T-nuts\n",
        "  Building scene 01 · PhysiClaw in action\n",
        "  Cycles rendering on METAL · Apple M2\n",
    ]
    child.wait.return_value = 0
    video._prepare_scenes([OPENER], True)
    assert launch.call_args.args[0][-2:] == ["--force", "01"]
    stream.seek(0)
    output = stream.read()
    assert output.count("\n") == 1
    assert "CAD" in output and "METAL" in output
    assert ("02 · Frame" if encoding == "utf-8" else "02 | Frame") in output
    rows = output.rstrip("\n").split("\r")[1:]
    assert all(len(row) <= 41 for row in rows)
    assert rows[-1].strip().startswith("Scenes      Ready")
    assert all(len(cur) >= len(prev.rstrip()) for prev, cur in pairwise(rows))


def test_scene_failure_keeps_diagnostics(mocker, capsys):
    child = mocker.Mock()
    child.stdout = ["Building scene 01 · Test\n", "Error: Blender failed\n"]
    child.wait.return_value = 1
    with pytest.raises(SystemExit) as failure:
        progress.scene_progress(child)
    output = capsys.readouterr()
    assert failure.value.code == 1
    assert output.out.endswith("\n") and "Ready" not in output.out
    assert output.err == "Error: Blender failed\n"


def test_redirected_progress_reports_only_milestones(monkeypatch, tmp_path, capsys):
    monkeypatch.delenv("VERBOSE", raising=False)
    report_frames(tmp_path, 8)
    output = capsys.readouterr().out
    assert "\r" not in output and "\033" not in output
    milestones = [line.split()[0] for line in output.splitlines()]
    assert milestones == ["25%", "50%", "75%", "100%"]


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
    probe.side_effect = subprocess.CalledProcessError(1, ["ffprobe"])
    with pytest.raises(ValueError, match="ffprobe could not read .*chapter-02.mp4"):
        video.check_video(tmp_path / "chapter-02.mp4", RAILS.frames, 540)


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
    assert b"Scenes" not in output


def _cycles_device(
    backend, *, settings=DEFAULT_SETTINGS, driver=True, oidn=True, persistent=True
):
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
    with patch.dict(
        sys.modules, {"hardware.blender.scene.api": SimpleNamespace(bpy=bpy)}
    ):
        render.run("movie", Path("frames"), settings)
    bpy.ops.render.render.assert_called_once_with(animation=True)
    assert scene.render.resolution_y == settings.height
    assert scene.render.resolution_x == settings.height * 16 // 9
    assert scene.render.use_motion_blur is settings.high
    assert scene.cycles.use_adaptive_sampling is settings.high
    assert scene.render.use_persistent_data is persistent
    if scene.cycles.device == "GPU":
        prefs.get_devices_for_type.assert_called_once_with(backend)
        assert prefs.compute_device_type == backend
        assert gpu.use and not cpu.use
    cycles = scene.cycles
    return cycles.device, cycles.denoiser, cycles.denoising_use_gpu


def test_metal_denoising():
    expected = ("GPU", "OPENIMAGEDENOISE", True)
    assert _cycles_device("METAL") == expected
    assert _cycles_device("METAL", settings=Settings(1080, "low")) == expected
    assert _cycles_device("METAL", oidn=False) == ("GPU", "OPENIMAGEDENOISE", False)


@pytest.mark.parametrize("height", [540, 1080])
def test_quality_is_independent_of_resolution(height, monkeypatch):
    monkeypatch.delenv("PHYSICLAW_SAMPLES", raising=False)
    low = Settings(height, "low")
    high = Settings(height, "high")
    assert low.samples(card=False) == 6
    assert high.samples(card=False) == low.samples(card=True) == 64
    assert _cycles_device("OPTIX", settings=low, oidn=False) == ("GPU", "OPTIX", True)
    device = _cycles_device("OPTIX", settings=high, persistent=False)
    assert device == ("GPU", "OPENIMAGEDENOISE", True)


def test_cycles_without_a_usable_gpu():
    expected = ("CPU", "OPENIMAGEDENOISE", False)
    assert _cycles_device("NONE") == expected
    assert _cycles_device("METAL", driver=False) == expected
    assert _cycles_device("OPTIX", driver=False) == expected


@pytest.mark.parametrize(
    ("label", "degrees"), [("Motor pulley", 60), ("Pulley2GT20T", 32)]
)
def test_pulley_bevel_preserves_the_set_screw_chamfers(label, degrees):
    with patch.dict(sys.modules, {"hardware.blender.scene.api": MagicMock()}):
        from hardware.blender.scene.solids import _bevel

        obj = MagicMock()
        _bevel(obj, label)
    assert obj.modifiers.new.return_value.angle_limit == pytest.approx(
        np.radians(degrees)
    )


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
    (source / "progress.py").touch()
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
    return root


THREAD_SIZES = {
    "M3": (3, 0.5),
    "M4": (4, 0.7),
    "M5": (5, 0.8),
    "M6": (6, 1),
    "1/4-20": (6.35, 1.27),
}


def test_threads_cover_all_fasteners_and_only_tapped_mounts():
    pytest.importorskip("build123d")
    from hardware.blender import cad

    mounts = {
        **dict.fromkeys(
            ("Grub screw", "Tip", "Nema17Motor", "Carriage"), THREAD_SIZES["M3"]
        ),
        "Solenoid body": (2.8, 0.5),
        "Extrusion2040_190mm": THREAD_SIZES["M6"],
    }
    empty = np.empty((0, 3))
    for label in {label for _, label in parts.CAD_CHANNELS} - {"Nut"}:
        if label.startswith(("Screw_", "TNut_")):
            expected = THREAD_SIZES[label.split("_")[-1].split("x")[0]]
        else:
            expected = mounts.get(label, (0, 0))
        assert cad.thread_spec(label, empty) == expected, label


@pytest.mark.parametrize("size", ["M3", "M4", "M5", "1/4-20"])
def test_nut_threads_follow_the_cad_bore(size):
    pytest.importorskip("build123d")
    from hardware.blender import cad
    from hardware.parts.standard.nut import Nut

    shape = "hex" if size == "1/4-20" else "square"
    points, _ = cad._mesh(Nut(shape, size).build())
    points -= (points.min(axis=0) + points.max(axis=0)) / 2
    assert cad.thread_spec("Nut", points) == THREAD_SIZES[size]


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


@pytest.fixture
def video_output(scene_output, monkeypatch):
    from hardware.blender import __main__ as command

    monkeypatch.setattr(command, "BLENDER_DIR", scene_output)
    pipeline.CACHE.mkdir(parents=True)
    pipeline.SCENES.mkdir()
    pipeline.scene_path(RAILS).touch()
    music = scene_output / "music.flac"
    music.touch()
    monkeypatch.setattr(video, "MUSIC", music)
    monkeypatch.setattr(video, "soundtrack", lambda: None)
    monkeypatch.setattr(video, "require_tools", lambda *, encode: None)
    return scene_output


@pytest.mark.parametrize(
    ("failure", "code", "message"),
    [
        (KeyboardInterrupt, 130, "Render interrupted"),
        (subprocess.CalledProcessError(1, ["Blender"]), 1, "Blender failed"),
        (None, 1, "incomplete frame (shot-0001.bmp)"),
    ],
)
def test_failed_render_offers_resume_before_encoding(
    video_output, monkeypatch, mocker, capsys, failure, code, message
):
    monkeypatch.setattr(sys, "argv", ["blender", "--video", "02", "--force"])
    monkeypatch.delenv("VERBOSE", raising=False)
    mocker.patch.object(pipeline, "build")
    mocker.patch.object(pipeline, "render", side_effect=failure)
    mux = mocker.patch.object(video, "mux")
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == code
    output = capsys.readouterr()
    assert message in output.err and "without --force" in output.err
    assert "Ready in" not in output.out
    mux.assert_not_called()


def test_resume_keeps_complete_frames_unless_forced(tmp_path, monkeypatch):
    seen = []
    frame = io.BytesIO()
    Image.new("RGB", (16, 9), "white").save(frame, format="BMP")
    bmp = frame.getvalue()
    row = 16 * 3

    def interrupt(chapter, mode, folder, settings):
        seen.append(sorted(frame.name for frame in folder.glob("shot-*.bmp")))
        (folder / "shot-0001.bmp").write_bytes(bmp)
        (folder / "shot-0002.bmp").write_bytes(b"BM")
        (folder / "shot-0003.bmp").write_bytes(b"XX" + bmp[2:])
        (folder / "shot-0004.bmp").write_bytes(bmp[:-row] + bytes(row))
        (folder / "shot-9999.bmp").write_bytes(bmp)
        raise InterruptedError

    monkeypatch.setattr(pipeline, "render", interrupt)
    for force in (False, False, True):
        with pytest.raises(InterruptedError):
            video._render_frames(RAILS, tmp_path, settings=Settings(9), force=force)
    assert seen == [[], ["shot-0001.bmp"], []]


def test_resume_after_forced_render_and_encoder_failures(
    video_output, monkeypatch, mocker
):
    chapter = replace(RAILS, keys=((0, 0.0), (2, 1.0)))
    movie = video_output / f"{chapter.stem}.mp4"
    image = Image.new("RGB", (16, 9), "white")

    def build(*, force=False):
        video.chapter_video(chapter, video_output, settings=Settings(9), force=force)

    def render_frames(chapter, mode, work, settings):
        image.save(work / "shot-0001.bmp")
        image.save(work / "shot-0002.bmp")

    render = mocker.patch.object(pipeline, "render", side_effect=render_frames)
    mux = mocker.patch.object(
        video, "mux", side_effect=lambda path, *a, **kw: path.write_bytes(b"old")
    )
    build()
    render.side_effect = InterruptedError
    with pytest.raises(InterruptedError):
        build(force=True)
    render.side_effect = render_frames
    mux.side_effect = subprocess.CalledProcessError(1, ["ffmpeg"])
    with pytest.raises(subprocess.CalledProcessError):
        build()
    assert movie.read_bytes() == b"old"

    # A retry with different encoder settings still has all the frames.
    monkeypatch.setattr(video, "H264", (*video.H264, "-threads", "2"))
    mux.side_effect = lambda path, *a, **kw: path.write_bytes(b"new")
    build()
    assert movie.read_bytes() == b"new"
    assert not mux.call_args.args[0].parent.exists()
    build()
    assert render.call_count == mux.call_count == 3


def test_frame_cache_inputs(video_output, monkeypatch, mocker):
    render_frames = mocker.patch.object(
        video, "_render_frames", side_effect=InterruptedError
    )

    def work_folder(settings=DEFAULT_SETTINGS, *, samples="6", scene=b"original"):
        pipeline.scene_path(RAILS).write_bytes(scene)
        monkeypatch.setenv("PHYSICLAW_SAMPLES", samples)
        with pytest.raises(InterruptedError):
            video.chapter_video(RAILS, video_output, settings=settings, force=False)
        return render_frames.call_args.args[1]

    original = work_folder()
    assert work_folder(Settings(1080)) != original
    assert work_folder(Settings(540, "low")) != original
    assert work_folder(samples="8") != original
    assert work_folder(scene=b"changed") != original
    assert work_folder() == original


@pytest.mark.parametrize(("flags", "height", "quality"), RENDER_CASES)
def test_video_reports_fresh_and_cached_chapter(
    video_output, monkeypatch, mocker, capsys, flags, height, quality
):
    def blender(stage, folder, **kwargs):
        if stage == "bake":
            (folder / "animation.blend").touch()
        else:
            assert stage == "movie"
            assert kwargs["settings"] == Settings(height, quality)
            image = Image.new("RGB", (height * 16 // 9, height), "white")
            image.save(folder / "shot-0001.bmp")

    monkeypatch.setattr(sys, "argv", ["blender", "--video", *flags, "24"])
    worker = mocker.patch.object(pipeline, "blender", side_effect=blender)
    mocker.patch.object(video, "mux", side_effect=lambda path, *a, **kw: path.touch())
    main()
    output = capsys.readouterr().out
    assert f"{height}p  ·  {quality.capitalize()} quality  ·  24 fps" in output
    assert (video_output / f"{height}p" / quality / "chapter-24.mp4").is_file()
    assert "Chapter 24" in output and END_CARD.title in output
    assert "Encoding chapter-24.mp4" in output
    assert "Ready in" in output and output.strip().endswith("chapter-24.mp4")
    main()
    cached = capsys.readouterr().out
    assert "Cached" in cached and "Encoding" not in cached
    assert cached.strip().endswith("chapter-24.mp4")
    assert [call.args[0] for call in worker.call_args_list] == ["bake", "movie"]


def test_join_uses_one_continuous_score_and_ordered_chapters(
    tmp_path, monkeypatch, capsys
):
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
    monkeypatch.setattr(video, "require_tools", lambda *, encode: None)
    video.build([], tmp_path, settings=DEFAULT_SETTINGS, force=False, join_only=True)
    assert (tmp_path / "PhysiClaw-assembly.mp4").is_file()
    output = capsys.readouterr().out
    assert "Join only" in output and "Checking 24 chapter videos" in output
    assert output.strip().endswith("PhysiClaw-assembly.mp4")


@pytest.mark.parametrize(
    ("settings", "command"),
    [
        (DEFAULT_SETTINGS, "make video"),
        (Settings(1080), "make video-hd"),
        (Settings(540, "low"), 'make video ARGS="--quality low"'),
    ],
)
def test_join_checks_for_missing_videos_before_generating_music(
    tmp_path, monkeypatch, settings, command
):
    monkeypatch.setattr(
        video, "soundtrack", lambda: pytest.fail("Unexpected music build")
    )
    with pytest.raises(ValueError, match="chapter-01.mp4") as error:
        video.join(tmp_path, settings=settings)
    assert f"Run {command} to render the film" in str(error.value)
