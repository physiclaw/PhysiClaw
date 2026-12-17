"""Create the temporary part library and measure the geometry for the animation."""

import sys
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

ROOT = Path(__file__).resolve().parent


def bounds(obj: Any) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    mesh = obj.to_mesh()
    try:
        if not mesh.vertices:
            raise ValueError(f"No geometry for {obj.name}")
        vertices = np.empty((len(mesh.vertices), 3), dtype=np.float32)
        mesh.vertices.foreach_get("co", vertices.ravel())
        world = np.asarray(obj.matrix_world, dtype=np.float32)
        points = (vertices @ world[:3, :3].T + world[:3, 3]) * 1000
        return points.min(axis=0), points.max(axis=0)
    finally:
        obj.to_mesh_clear()


def main() -> None:
    folder = Path(sys.argv[-1])
    sys.dont_write_bytecode = True
    sys.path[:0] = [str(ROOT), str(ROOT.parent / "animation"), str(ROOT.parent)]
    bpy = import_module("bpy")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.unit_settings.system = "METRIC"
    scene.unit_settings.length_unit = "MILLIMETERS"
    scene.world = bpy.data.worlds.new("Studio")
    parts = import_module("parts")
    import_module("materials").build()
    import_module("solids").build(folder, parts.NAMES, parts.CAD_CHANNELS)
    import_module("trim").build(parts.NAMES)
    graph = bpy.context.evaluated_depsgraph_get()
    boxes = np.zeros((len(parts.NAMES), 2, 3))
    for i, name in enumerate(parts.NAMES):
        if i not in parts.RESERVED:
            boxes[i] = bounds(scene.objects[name].evaluated_get(graph))
    np.save(folder / "bounds.npy", boxes)
    # Motion uses the original shank dimensions before cutting the threads.
    import_module("threads").build(parts.NAMES, graph)
    # This file lives only for this build. All steps share the same measured parts.
    bpy.ops.wm.save_as_mainfile(filepath=str(folder / "parts.blend"), compress=False)


if __name__ == "__main__":
    main()
