"""Render numbered chapters and assemble the film with a continuous score."""

import json
import os
import shutil
import subprocess
from functools import cache
from pathlib import Path
from tempfile import TemporaryDirectory

from hardware.blender import pipeline
from hardware.blender.chapters import (
    CHAPTERS,
    END_CARD,
    FPS,
    SAMPLE_RATE,
    TOTAL_FRAMES,
    Chapter,
)
from hardware.scheme import BLENDER_DIR

TITLE = "PhysiClaw.ai"
MUSIC = BLENDER_DIR / "music.flac"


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


# One score per command, shared by all chapter encodes and the final join.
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
        return
    from hardware.blender import music

    with TemporaryDirectory(dir=BLENDER_DIR) as temp:
        output = Path(temp) / MUSIC.name
        music.generate(output, TOTAL_FRAMES, ffmpeg=_executable("ffmpeg"))
        pipeline.publish(output, MUSIC, key)


def check_video(path: Path, frames: int, height: int) -> None:
    raw = subprocess.check_output(
        [
            _executable("ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "stream=codec_type,codec_name,height,width,nb_frames,duration,avg_frame_rate,time_base,sample_rate,channels",
            "-of",
            "json",
            path,
        ]
    )
    streams = json.loads(raw)["streams"]
    video = [s for s in streams if s["codec_type"] == "video"]
    audio = [s for s in streams if s["codec_type"] == "audio"]
    if (
        len(video) != 1
        or len(audio) != 1
        or any(s["codec_type"] == "subtitle" for s in streams)
    ):
        raise ValueError(f"Expected one video track and one audio track in {path}")
    v, a = video[0], audio[0]
    if (
        v["codec_name"] != "h264"
        or v["height"] != height
        or v["width"] != height * 16 // 9
        or v["avg_frame_rate"] != f"{FPS}/1"
        or int(v["nb_frames"]) != frames
        or v["time_base"] != "1/24000"
        or a["codec_name"] != "aac"
        or a["channels"] != 2
        or int(a["sample_rate"]) != SAMPLE_RATE
        or abs(float(a["duration"]) - frames / FPS) > 0.002
    ):
        raise ValueError(f"Unexpected video or audio timing in {path}: {streams}")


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
    line = height * 16 // 9 * 3
    if path.stat().st_size != 54 + line * height:
        return False
    with path.open("rb") as file:
        file.seek(54)
        bottom = file.read(line)
        file.seek(-line, 2)
        top = file.read(line)
    # The studio backdrop is always visible, even at the tightest close-up.
    return any(bottom) and any(top)


def chapter_video(chapter: Chapter, folder: Path, *, final: bool, force: bool) -> None:
    soundtrack()
    movie = folder / f"{chapter.stem}.mp4"
    height = 1080 if final else 540
    key = pipeline.digest(
        [pipeline.scene_path(chapter), Path(__file__)],
        f"{chapter.offset}:{height}:{os.environ.get('PHYSICLAW_SAMPLES')}",
    )
    reuse = not force and pipeline.current(movie, key)
    if reuse and movie.stat().st_mtime_ns >= MUSIC.stat().st_mtime_ns:
        return
    work = pipeline.CACHE / f"{chapter.stem}-{key[:16]}"
    work.mkdir(exist_ok=True)
    if reuse:
        # An updated score only needs the existing video stream.
        source: tuple[str | Path, ...] = ("-i", movie)
    else:
        for frame in work.glob("shot-*.bmp"):
            if force or not complete(frame, height):
                frame.unlink()
        pipeline.render(chapter, "movie", work, final)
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
        height=height,
    )
    pipeline.publish(output, movie, key)
    shutil.rmtree(work)
    print(movie, flush=True)


def join(folder: Path, *, final: bool) -> None:
    """Keep the encoded video frames and mix the entire score in one pass."""
    height = 1080 if final else 540
    playlist: list[str] = []
    metadata = [";FFMETADATA1", f"title={TITLE}"]
    for chapter in CHAPTERS:
        path = folder / f"{chapter.stem}.mp4"
        if not path.is_file():
            raise ValueError(f"Missing {path}. Run make hw-video to render the film.")
        check_video(path, chapter.frames, height)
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
            height=height,
            chapter_file=markers,
        )
        print(output.replace(folder / output.name))
