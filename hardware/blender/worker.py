"""Blender's entry point for part construction, chapter baking and rendering."""

import sys
from pathlib import Path


def main() -> None:
    # Blender runs this file by path with its own Python. Make the same package
    # imports work here as in the host process, regardless of the launch folder.
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    stage, output, *flags = sys.argv[sys.argv.index("--") + 1 :]
    folder = Path(output)
    if stage == "build":
        from hardware.blender.scene import build

        build.build(folder)
    elif stage == "bake":
        from hardware.blender.bake import chapter

        chapter.bake(folder)
    else:
        from hardware.blender.scene import render

        if len(flags) >= 2:
            height, quality = flags
            settings = render.Settings(int(height), quality)
        else:
            # A render already in progress can launch workers with the old single flag.
            settings = render.Settings(1080) if flags else render.SCENE_DEFAULTS
        render.run(stage, folder, settings)


if __name__ == "__main__":
    main()
