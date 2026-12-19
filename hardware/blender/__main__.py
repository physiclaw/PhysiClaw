"""Build the assembly scenes, render pictures or produce the chaptered film."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

from hardware.blender import pipeline, video
from hardware.blender.chapters import ASSEMBLY, CHAPTERS, FPS, TOTAL_FRAMES, Chapter
from hardware.blender.scene.render import Settings
from hardware.scheme import BLENDER_DIR


def chapter_id(value: str) -> Chapter:
    last = len(CHAPTERS)
    if not value.isdecimal() or not 1 <= int(value) <= last:
        raise argparse.ArgumentTypeError(f"Expected a chapter from 01 to {last:02}")
    return CHAPTERS[int(value) - 1]


def main() -> None:
    defaults = Settings()
    parser = argparse.ArgumentParser(
        prog="python -m hardware blender",
        description=__doc__,
        epilog=(
            f"Video renders reuse saved frames. {video.RESUME_HINT} "
            "Set VERBOSE=1 for Blender logs or NO_COLOR=1 to disable color."
        ),
    )
    parser.add_argument(
        "chapters",
        nargs="*",
        metavar="CHAPTER",
        type=chapter_id,
        help="chapter numbers in playback order (default: all scenes)",
    )
    parser.add_argument(
        "--list", action="store_true", help="show chapter numbers, titles and durations"
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare-scenes", action="store_true", help=argparse.SUPPRESS)
    mode.add_argument(
        "--pictures",
        action="store_true",
        help=f"render the assembled machine from chapter {ASSEMBLY.id}",
    )
    mode.add_argument(
        "--video",
        action="store_true",
        help="render selected chapters, or all chapters and the full film",
    )
    parser.add_argument(
        "--join",
        action="store_true",
        help="assemble existing chapter videos without rendering",
    )
    parser.add_argument(
        "--resolution",
        choices=("540p", "1080p"),
        help=f"output resolution (default: {defaults.height}p)",
    )
    parser.add_argument(
        "--quality",
        choices=("low", "high"),
        help=f"render quality (default: {defaults.quality})",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="rebuild selected scenes and discard cached frames for requested renders",
    )
    args = parser.parse_args()
    if args.list:
        for c in CHAPTERS:
            print(f"{c.id}  {c.frames / FPS:5.1f}s  {c.title}")
        print(f"Total  {TOTAL_FRAMES / FPS:.2f}s")
        return
    if args.pictures and args.chapters:
        parser.error(f"Pictures use chapter {ASSEMBLY.id}. Omit chapter numbers.")
    if args.join and (
        args.chapters or args.pictures or args.force or args.prepare_scenes
    ):
        parser.error(
            "--join requires existing videos and takes no chapter numbers or --force"
        )
    video_mode = args.video or args.join
    if (args.resolution or args.quality) and not (video_mode or args.pictures):
        parser.error("--resolution and --quality apply to video and picture output")
    height = int(args.resolution[:-1]) if args.resolution else defaults.height
    settings = Settings(height, args.quality or defaults.quality)
    folder = BLENDER_DIR / f"{height}p" / settings.quality
    rendering = (args.video or args.prepare_scenes) and not args.join
    try:
        if args.prepare_scenes:
            pipeline.build(args.chapters or CHAPTERS, args.force, for_video=True)
            return
        if video_mode:
            video.build(
                args.chapters,
                folder,
                settings=settings,
                force=args.force,
                join_only=args.join,
            )
            return
        selected = [ASSEMBLY] if args.pictures else args.chapters or CHAPTERS
        pipeline.build(selected, args.force)
        if args.pictures:
            pipeline.render(ASSEMBLY, "pictures", folder / "pictures", settings)
            print(folder / "pictures")
        else:
            for chapter in selected:
                print(pipeline.scene_path(chapter))
    except KeyboardInterrupt:
        if rendering:
            parser.exit(130, f"\nRender interrupted. {video.RESUME_HINT}\n")
        raise
    except (OSError, ValueError) as error:
        parser.exit(1, f"Error: {error}\n")
    except subprocess.CalledProcessError as error:
        message = str(error)
        if (rendering or args.join) and os.environ.get("VERBOSE") != "1":
            tool = Path(error.cmd[0]).name
            message = (
                f"{tool} failed (exit {error.returncode}). Set VERBOSE=1 for details."
            )
        if rendering:
            message += f"\n{video.RESUME_HINT}"
        parser.exit(1, f"Error: {message}\n")


if __name__ == "__main__":
    # Match Blender's UTF-8 output unless the caller chose a different encoding.
    if hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty():
        encoding = None if os.environ.get("PYTHONIOENCODING") else "utf-8"
        sys.stdout.reconfigure(encoding=encoding, errors="backslashreplace")
    main()
