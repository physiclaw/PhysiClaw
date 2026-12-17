"""Finish the CAD assembly with belts, idler shields, motors and camera hardware."""

from importlib import import_module
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING or __package__:
    from hardware.blender.scene.trim_shapes import Components, label, part, turned
else:
    from trim_shapes import Components, label, part, turned

bpy = import_module("bpy")
tools = import_module("scene_tools")


def _belts(names: tuple[str, ...]) -> None:
    """Sweep the 2 mm tooth over the same pulley tangents used during threading."""
    route = import_module("routing")
    pitch = [0, 0.18, 0.26, 0.36, 0.47, 0.58, 0.78, 1.22, 1.42, 1.53, 1.64, 1.74, 1.82]
    thickness = [
        0.645,
        0.645,
        0.67,
        0.77,
        1.04,
        1.2,
        1.38,
        1.38,
        1.2,
        1.04,
        0.77,
        0.67,
        0.645,
    ]
    for upper in (False, True):
        path = route._route(upper, 0, 0, 0)
        length = route._lengths(path)
        teeth = round(length[-1] / 2)
        distance = np.r_[(np.arange(teeth)[:, None] * 2 + pitch).ravel(), length[-1]]
        center = np.column_stack([np.interp(distance, length, p) for p in path.T])
        delta = np.gradient(center, axis=0)
        normal = np.cross([0, 0, 1], delta)
        normal /= np.linalg.norm(normal, axis=1)[:, None]
        if upper:
            normal *= -1
        back = center - 0.69 * normal
        face = back + np.resize(thickness, len(center))[:, None] * normal
        z = np.array([0, 0, 3])
        rings = np.stack([back - z, face - z, face + z, back + z], axis=1)
        obj = part(names[334 + upper], "GT2  |  Neoprene")
        tools.loft(obj, rings)
        if upper:
            obj.data.flip_normals()


def _idlers(names: tuple[str, ...]) -> None:
    # Both runs share the same four concentric bearing details.
    wheels = [
        (-105, 23, 98),
        (-92.1, 10.1, 89),
        (105, 23, 89),
        (92.1, 10.1, 98),
        (-105, 142.5, 98),
        (-105, 118.5, 89),
        (105, 118.5, 98),
        (105, 142.5, 98),
        (-105, -137.5, 89),
        (105, -137.5, 98),
    ]
    for i, (x, y, z) in enumerate(wheels):
        index = 448 + i * 4
        turned(
            names[index],
            "Idler  |  Drawn seal",
            (x, y, z + 0.052),
            [
                (5.74, -0.062),
                (6.69, -0.062),
                (6.69, 0.003),
                (6.58, 0.062),
                (5.88, 0.062),
                (5.74, 0.023),
            ],
        )
        turned(
            names[index + 1],
            "Idler  |  Inner race",
            (x, y, z + 0.0325),
            [
                (4.13, -0.0425),
                (5.66, -0.0425),
                (5.66, 0.0125),
                (5.58, 0.0425),
                (4.2, 0.0425),
                (4.13, -0.0025),
            ],
        )
        turned(
            names[index + 2],
            "Idler  |  Race edge",
            (x, y, z + 0.013),
            [(5.64, -0.023), (5.78, -0.023), (5.78, 0.023), (5.64, 0.023)],
        )
        turned(
            names[index + 3],
            "Steel  |  Hardened nickel",
            (x, y, z + 0.11),
            [
                (2.71, -0.12),
                (4.04, -0.12),
                (4.04, 0.03),
                (3.88, 0.12),
                (2.82, 0.12),
                (2.71, 0.04),
            ],
        )


def _motors(names: tuple[str, ...]) -> None:
    label(
        names[336],
        "DC 12V   0.8A\nSTROKE  10 mm",
        "Steel  |  Laser mark",
        (0, -15.012, 74.8),
        1.95,
        (90, -90, 0),
        1.1,
    )
    for i, x, z in ((337, -47.5, 51), (341, 47.5, 55)):
        caps = Components()
        for height in (z - 9.9, z + 9.9):
            caps.box(x, 130.5, height, 33, 42.22, 0.5)
            caps.box(x, 130.5, height, 42.22, 33, 0.5)
        caps.build(names[i], ["Motor  |  Laminations"], 0.15, 4)
    sticker = Components()
    sticker.box(-47.5, 109.45, 51, 22, 0.1, 12.4)
    sticker.build(names[338], ["Stepper  |  Thermal label"], 0.048, 4)
    label(
        names[339],
        "Stepping Motor",
        "Steel  |  Black enamel",
        (-47.5, 109.38, 54.4),
        2.02,
        (90, 0, 0),
    )
    label(
        names[340],
        "2-PHASE     NEMA 17",
        "Steel  |  Black oxide",
        (-47.5, 109.38, 50.9),
        1.6,
        (90, 0, 0),
        1.14,
    )
    label(
        names[342],
        "42 × 42 mm",
        "Steel  |  Black oxide",
        (-47.5, 109.38, 48.1),
        1.62,
        (90, 0, 0),
    )


def _usb(names: tuple[str, ...]) -> None:
    plastic = "Black ABS  |  Housing"
    rubber = "Rubber  |  Bumpers"
    for i in range(5):
        r = 3.3 - 0.24 * i
        turned(
            names[371 + i],
            plastic,
            (11, -3, 227.765 + 0.93 * i),
            [(0.01, -0.465), (r, -0.465), (r, 0.235), (r - 0.39, 0.455), (0.01, 0.465)],
            40,
        )
    # The two ties hold the lead parallel to the curved jacket.
    points = [
        (11, -3, 228.1),
        (11, -3, 234.25),
        (16, -4, 240.5),
        (34, -11, 240.3),
        (69, -18.2, 221),
        (92.903, -17.73, 178.7),
        (100.447, -17.73, 167.626),
        (107.978, -17.73, 154.239),
        (113.001, -17.73, 143.598),
        (119.495, -17.73, 126.838),
        (125.432, -17.73, 106.104),
        (127.315, -17.73, 97.147),
        (144, -13, 63),
        (151, -8, 25),
        (159, 13, 3.5),
        (160, 26, 1.856),
        (157, 42, 1.92),
        (152, 72, 1.82),
        (151, 88, 1.95),
        (151, 104, 1.99),
        (151, 120, 4.6),
        (151, 133, 5.12),
    ]
    cable = part(names[376], plastic, "CURVE")
    cable.location = np.array(points[0]) * 0.001
    data = cable.data
    data.dimensions = "3D"
    data.bevel_depth = 0.00167
    data.bevel_resolution = 4
    data.resolution_u = 16
    data.use_fill_caps = True
    spline = data.splines.new("BEZIER")
    spline.bezier_points.add(len(points) - 1)
    for b, p in zip(spline.bezier_points, points, strict=True):
        b.co = np.array(p) * 0.001 - cable.location
        b.handle_left_type = b.handle_right_type = "AUTO"
    for i, station, angle in ((377, 6, 0.556), (378, 10, 0.229)):
        center = np.array(points[station]) - [0.4, 5.59, 0.4]
        axis = np.array([np.sin(angle), 0, -np.cos(angle)])
        across = np.array([np.cos(angle), 0, np.sin(angle)])
        theta = np.arange(52) * (2 * np.pi / 52)
        rings = [
            center
            + axis * z
            + (5.48 + t) * np.cos(theta[:, None]) * across
            + (7.29 + t) * np.sin(theta[:, None]) * [0, 1, 0]
            for t, z in [(0, -1.45), (0.42, -1.45), (0.42, 1.45), (0, 1.45)]
        ]
        tools.loft(part(names[i], rubber), rings[::-1], solid=False)
    for i, material, width, length, height, y, bevel in (
        (379, plastic, 16.6, 24, 10.2, 145, 1.85),
        (380, "Steel  |  Ground guide rail", 12, 12.15, 4.6, 163, 0.24),
    ):
        plug = Components()
        plug.box(151, y, 5.12, width, length, height)
        plug.build(names[i], [material], bevel, 4)
    contacts = Components()
    for x in (148, 154):
        contacts.box(x, 163, 7.428, 2.48, 2.3, 0.02)
    contacts.build(names[381], [plastic], 0.04, 4)
    boot = Components()
    for i in range(6):
        w = 6.2 - 0.42 * i
        boot.box(151, 132 - i * 1.55, 5.12, w, 1.29, w)
    boot.build(names[382], [rubber], 0.56, 4)


def _camera(names: tuple[str, ...]) -> None:
    for i, mat in enumerate(
        (
            "Flex arm  |  Coated steel",
            "Steel  |  Black enamel",
            "Steel  |  Black oxide",
            "Steel  |  Black oxide",
        ),
        345,
    ):
        part(names[i], mat)
    for name in names[349:371]:
        part(name, "")
    _usb(names)
    objects = [bpy.data.objects.get(n) for n in names]
    bpy.context.view_layer.update()
    import_module("gooseneck").build(objects)
    import_module("webcam").build(objects)
    # Use each part's centre as the local pivot when screwing on the camera.
    Matrix = import_module("mathutils").Matrix
    bpy.context.view_layer.update()
    for i in (280, 281, *range(345, 371)):
        obj = objects[i]
        obj.name = names[i]
        center = np.mean(obj.bound_box, axis=0)
        obj.location += obj.matrix_world.to_3x3() @ import_module("mathutils").Vector(
            center
        )
        obj.data.transform(Matrix.Translation(-center))


def _group_details(names: tuple[str, ...]) -> None:
    """Keep the editable library grouped independently of animation order."""
    root = bpy.context.scene.collection
    details = bpy.data.collections.new("02   PhysiClaw   ·   Details")
    root.children.link(details)
    groups = {
        "CoreXY belts": (334, 335),
        "Bearing races and seals": range(448, 488),
        "Motor end caps and markings": range(337, 343),
        "Solenoid and stylus wiring": (336, *range(425, 431)),
        "Camera and USB lead": range(345, 383),
        "Controller markings and components": (*range(383, 410), *range(412, 423)),
        "Driver heatsinks": (410, 411),
        "Motor wiring": range(432, 448),
    }
    for title, indices in groups.items():
        group = bpy.data.collections.new(title)
        details.children.link(group)
        for i in indices:
            obj = bpy.data.objects[names[i]]
            group.objects.link(obj)
            root.objects.unlink(obj)


def build(names: tuple[str, ...]) -> None:
    _belts(names)
    _motors(names)
    _camera(names)
    import_module("trim_pcb").build(names)
    import_module("trim_harness").build(names)
    _idlers(names)
    bpy.context.view_layer.update()
    _group_details(names)
    bpy.context.view_layer.update()
