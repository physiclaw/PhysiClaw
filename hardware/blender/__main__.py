"""Build the assembly scenes, render pictures or produce the chaptered film."""

import argparse
import os
import subprocess
import sys

from hardware.blender import pipeline, video
from hardware.blender.chapters import ASSEMBLY, CHAPTERS, FPS, TOTAL_FRAMES, Chapter
from hardware.scheme import BLENDER_DIR


def chapter_id(value: str) -> Chapter:
    last = len(CHAPTERS)
    if not value.isdecimal() or not 1 <= int(value) <= last:
        raise argparse.ArgumentTypeError(f"Expected a chapter from 01 to {last:02}")
    return CHAPTERS[int(value) - 1]


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="python -m hardware blender", description=__doc__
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
        "--final",
        action="store_true",
        help="render at 1080p with up to 64 samples (default: 540p)",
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
    if args.join and (args.chapters or args.pictures or args.force):
        parser.error(
            "--join requires existing videos and takes no chapter numbers or --force"
        )
    if args.final and not (args.video or args.pictures or args.join):
        parser.error("--final applies to video and picture output")
    folder = BLENDER_DIR / ("final" if args.final else "draft")
    selected = [ASSEMBLY] if args.pictures else args.chapters or CHAPTERS
    try:
        if args.video or args.join:
            video.require_tools(encode=not args.join)
        if args.join:
            video.join(folder, final=args.final)
            return
        pipeline.build(selected, args.force)
        if args.pictures:
            pipeline.render(ASSEMBLY, "pictures", folder / "pictures", args.final)
            print(folder / "pictures")
        elif args.video:
            for chapter in selected:
                video.chapter_video(chapter, folder, final=args.final, force=args.force)
            if not args.chapters:
                video.join(folder, final=args.final)
        else:
            for chapter in selected:
                print(pipeline.scene_path(chapter))
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    # Match Blender's UTF-8 output unless the caller chose a different encoding.
    if hasattr(sys.stdout, "reconfigure") and not sys.stdout.isatty():
        encoding = None if os.environ.get("PYTHONIOENCODING") else "utf-8"
        sys.stdout.reconfigure(encoding=encoding, errors="backslashreplace")
    main()
