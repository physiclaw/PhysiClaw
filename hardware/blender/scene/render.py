"""Blender-side Cycles renderer for movies, stills and the opening phone display."""

import os
from pathlib import Path
from typing import Any

from hardware.blender.scene import studio
from hardware.blender.scene.api import bpy


def enable_gpu() -> bool:
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if "OPTIX" not in {device[0] for device in prefs.get_device_types(bpy.context)}:
        return False
    prefs.compute_device_type = "OPTIX"
    devices = prefs.get_devices_for_type("OPTIX")
    for device in devices:
        device.use = device.type == "OPTIX"
    return any(d.use for d in devices)


def configure(scene: Any, *, final: bool = False, gpu: bool = False) -> None:
    render = scene.render
    render.engine = "CYCLES"
    render.resolution_x, render.resolution_y = (1920, 1080) if final else (960, 540)
    render.resolution_percentage = 100
    render.use_persistent_data = True
    render.use_motion_blur = final
    render.motion_blur_shutter = 0.18
    render.use_compositing = False
    render.image_settings.file_format = "BMP"
    render.image_settings.color_mode = "RGB"
    render.film_transparent = False
    cycles = scene.cycles
    cycles.device = "GPU" if gpu else "CPU"
    # Flat artwork is cheap to sample. Denoising roughens the letter edges.
    card = scene.get("end_card", False)
    cycles.samples = int(
        os.environ.get("PHYSICLAW_SAMPLES", 64 if final or card else 6)
    )
    cycles.use_adaptive_sampling = final and not card
    cycles.adaptive_min_samples = 8
    cycles.adaptive_threshold = 0.012
    cycles.use_animated_seed = False
    cycles.use_denoising = not card
    cycles.denoiser = "OPTIX" if gpu and not final else "OPENIMAGEDENOISE"
    cycles.denoising_use_gpu = gpu
    cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    cycles.denoising_prefilter = "ACCURATE"
    cycles.denoising_quality = "HIGH"


def run(mode: str, folder: Path, *, final: bool) -> None:
    """Render the current scene in the format requested by the host pipeline."""
    scene = bpy.context.scene
    configure(scene, final=final or mode == "display", gpu=enable_gpu())
    render = scene.render
    if mode == "movie":
        # FFmpeg holds this one picture for the duration of the end card.
        if scene.get("end_card"):
            scene.frame_end = scene.frame_start
        # A cancelled job leaves its completed frames in the build cache.
        render.filepath = str(folder / "shot-")
        render.use_overwrite = False
        bpy.ops.render.render(animation=True)
    elif mode == "display":
        # Keep the light-linear first frame for the emissive phone screen.
        scene.frame_set(scene.frame_start)
        scene.cycles.samples = 24
        render.use_motion_blur = False
        render.image_settings.file_format = "OPEN_EXR"
        render.image_settings.color_depth = "16"
        render.image_settings.exr_codec = "PIZ"
        render.filepath = str(folder / "rails.exr")
        bpy.ops.render.render(write_still=True)
    elif mode == "pictures":
        scene.frame_set(scene.frame_end)
        render.use_motion_blur = False
        render.image_settings.file_format = "PNG"
        render.filepath = str(folder / "assembly.png")
        bpy.ops.render.render(write_still=True)
        # A temporary camera override leaves the saved animation untouched.
        for obj in (scene.camera, scene.camera.data, scene.objects["Work surface"]):
            obj.animation_data_clear()
        for name in studio.VIEWS:
            studio.set_view(scene.camera, name)
            render.filepath = str(folder / f"{name}.png")
            bpy.ops.render.render(write_still=True)
    else:
        raise ValueError(f"Unknown render mode {mode!r}")
