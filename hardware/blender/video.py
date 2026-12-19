"""Render numbered chapters and assemble the film with a continuous score."""

import json
import os
import shutil
import struct
import subprocess
import sys
import time
from collections.abc import Sequence
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from hardware.blender import pipeline, progress
from hardware.blender.chapters import (
    CHAPTERS,
    END_CARD,
    FPS,
    SAMPLE_RATE,
    TOTAL_FRAMES,
    Chapter,
)
from hardware.blender.scene.render import Settings
from hardware.log_style import display_path
from hardware.scheme import BLENDER_DIR

TITLE = "PhysiClaw.ai"
MUSIC = BLENDER_DIR / "music.flac"
RESUME_HINT = "Rerun the same command without --force to resume."


def _prepare_scenes(chapters: Sequence[Chapter], force: bool) -> None:
    if not progress.live():
        pipeline.build(chapters, force, for_video=True)
        return

    # CAD and Blender both write to the terminal during scene preparation.
    command = [sys.executable, "-m", "hardware.blender", "--prepare-scenes"]
    if force:
        command.append("--force")
    command.extend(chapter.id for chapter in chapters)
    with subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env={**os.environ, "PYTHONIOENCODING": "utf-8:backslashreplace"},
        encoding="utf-8",
        errors="replace",
    ) as child:
        progress.scene_progress(child)


def build(
    chapters: Sequence[Chapter],
    folder: Path,
    *,
    settings: Settings,
    force: bool,
    join_only: bool,
) -> None:
    started = time.monotonic()
    preset = f"{settings.height}p  ·  {settings.quality.capitalize()} quality"
    selected = chapters or CHAPTERS
    single = chapters[0] if len(chapters) == 1 else None
    scope = f"Chapter {single.id}" if single else f"{len(selected)} chapters"
    if join_only:
        scope = "Join only"
    elif force:
        scope += "  ·  Force rebuild"
    progress.heading(f"PhysiClaw assembly video  ·  {preset}  ·  {FPS} fps  ·  {scope}")

    require_tools(encode=not join_only)
    if not join_only:
        _prepare_scenes(selected, force)
        for chapter in selected:
            chapter_video(chapter, folder, settings=settings, force=force)

    if not chapters:
        output = join(folder, settings=settings)
    elif single:
        output = folder / f"{single.stem}.mp4"
    else:
        output = folder
    elapsed = progress.duration(time.monotonic() - started)
    progress.heading(f"\nReady in {elapsed}", success=True)
    progress.message(f"  {display_path(output)}")


def _executable(name: str) -> str:
    executable = shutil.which(name)
    if not executable:
        raise FileNotFoundError(
            f"{name} not found. Add the FFmpeg bin directory to PATH."
        )
    return executable


def require_tools(*, encode: bool) -> None:
    """Check the video toolchain before building CAD or synthesizing the score."""
    encoder = _executable("ffmpeg")
    _executable("ffprobe")
    if encode:
        encoders = subprocess.check_output([encoder, "-v", "error", "-encoders"])
        if b"libx264" not in encoders.split():
            raise ValueError("Install an FFmpeg build with the libx264 encoder.")


# One score per command, shared by all chapter encodes and the full film.
@cache
def soundtrack() -> None:
    """Rebuild when the score, chapter cuts or motion cues change."""
    key = pipeline.digest(
        [
            *sorted((pipeline.SOURCE / "music").glob("*.py")),
            pipeline.SOURCE / "chapters.py",
            pipeline.SOURCE / "animation/timing.py",
        ],
    )
    if pipeline.current(MUSIC, key):
        progress.message("Soundtrack  Cached")
        return
    progress.message("Soundtrack  Generating audio")
    from hardware.blender import music

    with TemporaryDirectory(dir=BLENDER_DIR) as temp:
        output = Path(temp) / MUSIC.name
        music.generate(output, TOTAL_FRAMES, ffmpeg=_executable("ffmpeg"))
        pipeline.publish(output, MUSIC, key)


def check_video(path: Path, frames: int, height: int) -> None:
    shown = display_path(path)
    command: list[str | Path] = [
        _executable("ffprobe"),
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,codec_name,height,width,nb_frames,duration,avg_frame_rate,time_base,sample_rate,channels",
        "-of",
        "json",
        path,
    ]
    try:
        raw = subprocess.check_output(command)
    except subprocess.CalledProcessError as error:
        raise ValueError(f"ffprobe could not read {shown}.") from error
    streams = json.loads(raw)["streams"]
    video = [s for s in streams if s["codec_type"] == "video"]
    audio = [s for s in streams if s["codec_type"] == "audio"]
    if (
        len(video) != 1
        or len(audio) != 1
        or any(s["codec_type"] == "subtitle" for s in streams)
    ):
        raise ValueError(f"Expected one video track and one audio track in {shown}")
    v, a = video[0], audio[0]
    if (
        v["codec_name"] != "h264"
        or v["height"] != height
        or v["width"] != height * 16 // 9
        or v["avg_frame_rate"] != f"{FPS}/1"
        or int(v.get("nb_frames", -1)) != frames
        or v["time_base"] != "1/24000"
        or a["codec_name"] != "aac"
        or a["channels"] != 2
        or int(a["sample_rate"]) != SAMPLE_RATE
        or abs(float(a.get("duration", -1)) - frames / FPS) > 0.002
    ):
        details = f"\n{streams}" if os.environ.get("VERBOSE") == "1" else ""
        raise ValueError(
            f"Unexpected video or audio format in {shown}. "
            f"Expected {frames} frames of {height}p H.264 at {FPS} fps "
            f"and {SAMPLE_RATE} Hz stereo AAC audio.{details}"
        )


def ffmpeg(*args: str | Path) -> None:
    subprocess.run(
        [_executable("ffmpeg"), "-v", "error", "-nostdin", "-y", *args], check=True
    )


def music_filter(frames: int, *, ending: bool = False) -> str:
    """Trim on exact sample boundaries and soften the two audio edges."""
    samples = frames * (SAMPLE_RATE // FPS)
    edge = round(0.012 * SAMPLE_RATE)
    fade = min(samples, round(1.5 * SAMPLE_RATE)) if ending else edge
    return (
        f"atrim=end_sample={samples},asetpts=N/SR/TB,afade=t=in:ns={edge}:curve=hsin,"
        f"afade=t=out:ss={samples - fade}:ns={fade}:curve=hsin"
    )


# fmt: off
H264 = (
    "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
    "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709",
    "-c:v", "libx264", "-preset", "fast", "-crf", "15", "-bf", "2", "-g", "120",
)
# fmt: on


def mux(
    output: Path,
    frames: int,
    *video_input: str | Path,
    offset: int = 0,
    ending: bool = False,
    height: int,
    chapter_file: Path | None = None,
    encode: bool = False,
) -> None:
    """Map only the picture and the corresponding span of the stereo score."""
    ffmpeg(
        *video_input,
        "-ss",
        f"{offset / FPS:.9f}",
        "-i",
        MUSIC,
        *(["-f", "ffmetadata", "-i", str(chapter_file)] if chapter_file else []),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map_chapters",
        "2" if chapter_file else "-1",
        *(H264 if encode else ("-c:v", "copy")),
        "-af",
        music_filter(frames, ending=ending),
        "-c:a",
        "aac",
        "-ar",
        str(SAMPLE_RATE),
        "-ac",
        "2",
        "-b:a",
        "192k",
        "-video_track_timescale",
        "24000",
        "-metadata",
        f"title={TITLE}",
        "-movflags",
        "+faststart",
        output,
    )
    check_video(output, frames, height)


def complete(path: Path, height: int) -> bool:
    """A cancelled BMP write can leave full-sized, zero-filled rows."""
    width = height * 16 // 9
    line = width * 3
    size = 54 + line * height
    if not path.is_file() or path.stat().st_size != size:
        return False
    with path.open("rb") as file:
        # Blender writes a 40-byte DIB header and uncompressed 24-bit RGB.
        header = struct.pack(
            "<2sI4xIIiiHHI", b"BM", size, 54, 40, width, height, 1, 24, 0
        )
        if not file.read(54).startswith(header):
            return False
        bottom = file.read(line)
        file.seek(-line, 2)
        top = file.read(line)
    # The studio backdrop is always visible, even at the tightest close-up.
    return any(bottom) and any(top)


def _render_frames(
    chapter: Chapter, work: Path, *, settings: Settings, force: bool
) -> None:
    # The end card loops a single still. Other chapters need one BMP per frame.
    count = 1 if chapter == END_CARD else chapter.frames
    # Keep frame order so a failed render identifies the first missing file.
    missing = dict.fromkeys(work / f"shot-{i:04}.bmp" for i in range(1, count + 1))
    for frame in work.glob("shot-*.bmp"):
        if not force and frame in missing and complete(frame, settings.height):
            del missing[frame]
        else:
            frame.unlink()
    if not missing:
        progress.message("  All frames cached. Skipping Blender.")
        return

    left = len(missing)
    subject = "the end card" if chapter == END_CARD else f"{count} frames"
    if left < count:
        subject = "1 remaining frame" if left == 1 else f"{left} remaining frames"
    progress.message(f"  Rendering {subject}")
    pipeline.render(chapter, "movie", work, settings)
    # A cancelled Blender job can return success despite an unfinished sequence.
    for frame in missing:
        if not complete(frame, settings.height):
            raise ValueError(
                f"Chapter {chapter.id} has an incomplete frame ({frame.name}). {RESUME_HINT}"
            )


def chapter_video(
    chapter: Chapter, folder: Path, *, settings: Settings, force: bool
) -> None:
    soundtrack()
    movie = folder / f"{chapter.stem}.mp4"
    # A change to logging, music or encoding must not strand interrupted frames.
    samples = settings.samples(card=chapter == END_CARD)
    frame_key = pipeline.digest(
        [pipeline.scene_path(chapter), pipeline.SOURCE / "scene/render.py"],
        f"{settings.height}:{settings.quality}:{samples}",
    )
    # Bump the mux version for format changes outside these settings.
    movie_key = f"mux-v1:{frame_key}:{chapter.offset}:{chapter.frames}:{FPS}:{SAMPLE_RATE}:{H264}"
    reuse = not force and pipeline.current(movie, movie_key)
    title = f"Chapter {chapter.id}/{len(CHAPTERS)}  ·  {chapter.title}  ·  {chapter.frames / FPS:.1f}s"
    if reuse and movie.stat().st_mtime_ns >= MUSIC.stat().st_mtime_ns:
        progress.message(f"{title}  ·  Cached")
        return
    progress.heading(f"\n{title}")
    work = pipeline.CACHE / f"{chapter.stem}-{frame_key[:16]}"
    work.mkdir(exist_ok=True)
    if force:
        # Keep the old file playable, but don't let it mask an interrupted rebuild.
        pipeline.stamp(movie).unlink(missing_ok=True)
    if reuse:
        # An updated score only needs the existing video stream.
        progress.message(f"  Updating audio in {movie.name}")
        source: tuple[str | Path, ...] = ("-i", movie)
    else:
        _render_frames(chapter, work, settings=settings, force=force)
        progress.message(f"  Encoding {movie.name}")
        source = ("-framerate", str(FPS))
        if chapter == END_CARD:
            source += ("-loop", "1", "-t", str(chapter.frames / FPS))
        source += ("-start_number", "1", "-i", work / "shot-%04d.bmp")
    output = work / "chapter.mp4"
    mux(
        output,
        chapter.frames,
        *source,
        encode=not reuse,
        offset=chapter.offset,
        ending=chapter == END_CARD,
        height=settings.height,
    )
    pipeline.publish(output, movie, movie_key)
    shutil.rmtree(work)


def join(folder: Path, *, settings: Settings) -> Path:
    """Keep the encoded video frames and mix the entire score in one pass."""
    progress.heading(f"\nChecking {len(CHAPTERS)} chapter videos")
    playlist: list[str] = []
    metadata = [";FFMETADATA1", f"title={TITLE}"]
    for chapter in CHAPTERS:
        path = folder / f"{chapter.stem}.mp4"
        if not path.is_file():
            command = "make video-hd" if settings.height == 1080 else "make video"
            if not settings.high:
                command += ' ARGS="--quality low"'
            raise ValueError(
                f"Missing {display_path(path)}. Run {command} to render the film."
            )
        check_video(path, chapter.frames, settings.height)
        playlist.extend(
            (f"file ../{path.name}", f"duration {chapter.frames / FPS:.9f}")
        )
        metadata.extend(
            (
                "[CHAPTER]",
                f"TIMEBASE=1/{FPS}",
                f"START={chapter.offset}",
                f"END={chapter.offset + chapter.frames}",
                f"title={chapter.id} · {chapter.title}",
            )
        )

    soundtrack()
    progress.message("  Joining chapters and mixing audio")
    with TemporaryDirectory(dir=folder) as work:
        listing = Path(work) / "playlist.ffconcat"
        listing.write_text("\n".join(playlist) + "\n", encoding="utf-8")
        markers = Path(work) / "chapters.ffmeta"
        markers.write_text("\n".join(metadata) + "\n", encoding="utf-8")
        output = Path(work) / "PhysiClaw-assembly.mp4"
        mux(
            output,
            TOTAL_FRAMES,
            "-copyts",
            "-f",
            "concat",
            "-safe",
            "0",
            "-i",
            listing,
            ending=True,
            height=settings.height,
            chapter_file=markers,
        )
        return output.replace(folder / output.name)
