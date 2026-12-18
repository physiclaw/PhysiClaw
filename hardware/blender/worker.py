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

        render.run(stage, folder, final="--final" in flags)


if __name__ == "__main__":
    main()
