"""Build the editable Blender assembly from the CAD mesh archive."""

import math
from bisect import bisect_left
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from hardware.blender.scene import motion_details, pcb, threads
from hardware.blender.scene.api import Matrix, bmesh, bpy
from hardware.blender.scene.shapes import Components

_GROUPS = {
    "frame": "01   Frame & feet",
    "phone": "02   Phone bed",
    "linear": "03   Linear guides & gantry",
    "idler": "04   Idler stacks",
    "motor": "05   NEMA 17 drives",
    "belt": "06   CoreXY transmission",
    "tapz": "07   Solenoid & stylus",
    "camera": "08   Camera & flexible arm",
    "board": "09   MKS DLC32 & cable support",
    "wire": "10   TMC2209 drivers",
}

# Material indices in _slot follow the order in each tuple.
_STEEL = "Steel  |  Satin"
_NICKEL = "Steel  |  Hardened nickel"
_ENAMEL = "Steel  |  Black enamel"
_OXIDE = "Steel  |  Black oxide"
_ABS = "Black ABS  |  Housing"
_BRASS = "Brass  |  Plated"
_TIN = "PCB • Tin plating"
_NYLON = "Nylon  |  Graphite PA12"
_HEADERS = ("X-Motor", "Y1-Motor", "Y2-Motor", "Z-Motor")
_PRINTS = (
    "PhoneBed",
    "XyJointRight",
    "XyJointLeft",
    "IdlerMountMotor",
    "IdlerMountFront",
    "BeltClamp",
    "SolenoidMount",
    "PcbHolder",
    "TubeHolder",
)
_SLOTS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(_PRINTS, (_NYLON,)),
    **dict.fromkeys(_HEADERS, (_ABS, _TIN)),
    **dict.fromkeys(("TNut", "Nut"), ("Steel  |  Zinc-plated nut",)),
    **dict.fromkeys(("Ring", "Bushing"), (_STEEL,)),
    **dict.fromkeys(("Screw", "Grub screw"), ("Steel  |  Black oxide screw",)),
    **dict.fromkeys(("FlatBracket", "MotorBracket", "CornerBracket"), (_ENAMEL,)),
    "pins": (_NICKEL,),
    "male_stud": ("Flex arm  |  Stud",),
    "female_socket": ("Flex arm  |  Socket",),
    "driver_slot": (_ABS,),
    "plastic": (_ABS, "PCB • Red driver spacer"),
    "esp32": ("PCB • ESP32 shield",),
    "Extrusion1020": ("1020  |  Satin aluminium", "Aluminium  |  Sawn edge"),
    "solder": (_TIN,),
    "dc_input": (_ABS, _TIN),
    "usb_pc": ("USB  |  Steel shield", "PCB • Socket PBT"),
    "spindle": ("PCB • Blue spindle terminal", _NICKEL, _BRASS),
    **dict.fromkeys(("Pulley2GT20T", "Motor pulley"), ("Aluminium  |  Turned pulley",)),
    "Extrusion2040": ("2040  |  Black anodized aluminium", "Aluminium  |  Sawn edge"),
    "Screw_SHOULDER": (_STEEL, _OXIDE),
    "Bumper": ("Rubber  |  Bumpers",),
    "Linear rail": ("Steel  |  Ground guide rail",),
    "Carriage": (
        "Carriage  |  Body",
        "Carriage  |  End caps",
        "Carriage  |  Wiper seal",
        "Carriage  |  Screws",
    ),
    "Nema17Motor": (
        _ENAMEL,
        _TIN,
        "Connector  |  Natural nylon",
        "Motor  |  Mounting boss",
        "Motor  |  Ground shaft",
        "Bearing  |  Race",
        "Bearing  |  Dust shield",
    ),
    "Belt": ("GT2  |  Neoprene",),
    "Spring": ("Solenoid  |  Spring",),
    "Solenoid body": (
        "Solenoid  |  Zinc plated steel",
        "Solenoid  |  Plunger",
        "Solenoid  |  Black coil insulation",
    ),
    "Tip": ("Stylus  |  Polished collar", "Stylus  |  Conductive fabric"),
    "neck": ("Flex arm  |  Coated steel",),
    "body": ("Camera  |  Gunmetal satin", _ABS),
    "lens_glass": ("Optics  |  Multicoated lens",),
    "pcb": ("DLC32  |  Solder mask", "PCB  |  Silkscreen"),
    "dip3": ("PCB • DIP switch housing",),
    "cap": ("Capacitor  |  Aluminium",),
    "Teflon": ("Sleeve  |  PTFE",),
    "carrier": ("TMC2209  |  FR4",),
    "pad": (_BRASS,),
}


def _slot(label: str, face: Any, half_length: float) -> int:
    """Classify faces in centred local millimetres, independent of world pose."""
    x, y, z = face.calc_center_median() * 1000
    if label.startswith("Extrusion"):
        return int(abs(z) > half_length - 0.01)
    if label.startswith("Screw_SHOULDER"):
        return int(z > 8 and all(v.co.xy.length < 0.002 for v in face.verts))
    if label == "Carriage":
        return bisect_left((15, motion_details.WIPER_SEAM, 20), abs(x))
    if label == "Nema17Motor":
        if y < -19.01:
            return 1 if all(abs(v.co.x) < 0.0055 for v in face.verts) else 2
        if z > motion_details.SHAFT_CUTOFF * 1000:
            return 4
        return 3 if z > 7.51 else 0
    if label == "plastic":
        return int(y > 0)  # The upper row of driver spacers is red.
    if label == "dc_input":
        return int(all(v.co.xz.length < 0.0011 for v in face.verts))
    if label == "usb_pc":
        return int(all(0.0011 < v.co.z < 0.0029 for v in face.verts))
    if label == "spindle":
        # The two screw heads sit above the block and the wire bores run along X.
        if z > 3.51:
            return 1
        return 2 if abs(x) < 3.74 and abs(y) < 5 and -3.5 < z < -0.3 else 0
    if label == "Solenoid body":
        if z < -20.01 or z > 10.01:
            return 1
        return 2 if abs(z + 5) < 0.01 and math.hypot(x, y) < 6.1 else 0
    if label == "Tip":
        return int(z < -1.36)
    if label == "body":
        return int(z < -11.01)
    if label == "pcb":
        return int(12 < x < 36 and -18.1 < y < -15.8 and z > 0.2)
    return 0


def _header(mesh: Any) -> None:
    """Add the two keyways and four exposed pins to the board socket."""
    socket = Components()
    socket.box(0, 0, -2.25, 12.52, 5.75, 1.5)
    socket.box(0, -2.5, 0.75, 10.2, 0.75, 4.5)
    socket.box(0, 2.5, -1, 10.2, 0.75, 1)
    socket.box(0, 2.5, 1.25, 6.9, 0.75, 3.5)
    for side in (-1, 1):
        socket.box(side * 5.68, 0, 0.75, 1.16, 5.75, 4.5)
        socket.box(side * 4.85, 2.5, 1.25, 0.5, 0.75, 3.5)
    for x in pcb.XH_PINS:
        socket.box(x, 0, 0.5, 0.64, 0.64, 4, 1)
    mesh.from_pydata((np.vstack(socket.vertices) * 0.001).tolist(), [], socket.faces)
    mesh.polygons.foreach_set("material_index", np.asarray(socket.slots, dtype="i"))


def _motor_socket(bm: Any) -> None:
    """Seat the PH plug inside a 6 mm shroud with two latch windows."""
    lip_y = -25.0  # The motor face is at local Y = -19 mm.
    for v in bm.verts:
        x, y, z = v.co * 1000
        if y < -18.99 and 5.99 < abs(x) < 7.01:
            if y < -22.99:
                v.co.y = lip_y * 0.001
            if abs(z + 22.1) < 0.01:
                v.co.z = -0.023
            elif abs(z + 27.1) < 0.01:
                v.co.z = -0.0277
            elif abs(z + 26.1) < 0.01:
                v.co.z = -0.02696
    # Four rectangular loops around each window, from the outer wall
    # to the inner wall. Each rim stays a single piece under the bevel.
    for side in (-1, 1):
        outer = (4.64, 7, lip_y, -19)
        inner = (5.06, 6.04, -22.83, -21.17)
        loops = []
        for (left, right, front, back), height in (
            (outer, -23.1),
            (outer, -22.3),
            (inner, -22.3),
            (inner, -23.1),
        ):
            corners = [(left, front), (right, front), (right, back), (left, back)]
            loops.append(
                [
                    bm.verts.new((x * side * 0.001, y * 0.001, height * 0.001))
                    for x, y in corners[::side]
                ]
            )
        for i, ring in enumerate(loops):
            prev = loops[i - 1]
            for j in range(4):
                bm.faces.new(
                    (prev[j - 1], prev[j], ring[j], ring[j - 1])
                ).material_index = 2


def _stamping(bm: Any) -> None:
    """Round the sheet folds and form the small lip above the voltage mark."""
    folds = [
        edge
        for edge in bm.edges
        if all(
            abs(v.co.x) > 0.00749 and abs(v.co.z + 0.005) > 0.01499 for v in edge.verts
        )
    ]
    bmesh.ops.bevel(bm, geom=folds, offset=0.00043, segments=5)
    lip = bmesh.ops.create_cube(bm, size=1)["verts"]
    for v in lip:
        x, y, z = v.co
        v.co = (0.00743 + x * 0.00068, y * 0.0046, 0.0091 + z * 0.00176)
    edges = [e for v in lip for e in v.link_edges if e.verts[0] == v]
    bmesh.ops.bevel(bm, geom=edges, offset=0.00019, segments=4)


def _stitches(mesh: Any) -> None:
    """Map the knitted tip continuously from the pole around the hemisphere."""
    uv = mesh.uv_layers.new(name="Stitch layout")
    for loop in mesh.loops:
        x, y, z = mesh.vertices[loop.vertex_index].co * 1000
        height = z + 2.75
        arc = 3.5 * math.atan2(math.hypot(x, y), max(0, -height)) + max(0, height)
        angle = 1.351 - math.atan2(y, x)
        uv.data[loop.index].uv = (
            0.5 + arc * math.cos(angle) / 14,
            0.5 + arc * math.sin(angle) / 14,
        )


def _mesh(label: str, points: NDArray[np.float64], faces: NDArray[np.int32]) -> Any:
    mesh = bpy.data.meshes.new(label)
    family = label
    if label.startswith("Screw_SHOULDER"):
        family = "Screw_SHOULDER"
    elif label.startswith(("Screw_", "TNut_", "Extrusion")):
        family = label.partition("_")[0]
    for slot in _SLOTS[family]:
        mesh.materials.append(bpy.data.materials[slot])
    if label in _HEADERS:
        _header(mesh)
        return mesh
    mesh.from_pydata((points * 0.001).tolist(), [], faces.tolist())
    # Dissolve the triangulation on flat surfaces while retaining the
    # physical edges of the milled contours and the circular shank rings.
    bm = bmesh.new()
    try:
        bm.from_mesh(mesh)
        bm.normal_update()
        bmesh.ops.dissolve_limit(
            bm, angle_limit=math.radians(0.05), verts=bm.verts[:], edges=bm.edges[:]
        )
        if label == "Carriage":
            motion_details.carriage(bm)
        half_length = float(points[:, 2].max())
        for face in bm.faces:
            face.smooth = True
            if len(mesh.materials) > 1:
                face.material_index = _slot(label, face, half_length)
        if label == "Nema17Motor":
            motion_details.shaft(bm)
            _motor_socket(bm)
        elif label == "Solenoid body":
            _stamping(bm)
        bm.to_mesh(mesh)
    finally:
        bm.free()
    mesh.update()
    mesh.set_sharp_from_angle(angle=math.radians(32))
    if label == "Tip":
        _stitches(mesh)
    return mesh


# Travel along the nut's local +Y axis to seat it just under the slot lip.
_SEATING = {
    "frame_30_bracket_tnut": 2.2,
    "frame_40_bumper_tnut": 11.2,
    "phone_10_extrusion": 1.2,
    "phone_20_bed_tnut": 1.1,
    "linear_10_y": 5.2,
    "linear_32_x": 5.1,
    "idler_11_lu": 2.2,
    "idler_21_ru": 2.2,
    "camera_10_bracket": 4.2,
    "board_10_holder_tnut": 1.2,
    "board_31_tube_tnut": 2.7,
}


def _seat(obj: Any, step: str, label: str, pose: Any, foot: bool, lip: float) -> None:
    """Retain the stock CAD dimensions in the basis of each display fit."""
    if lip:
        obj["Original CAD transform"] = [v for row in pose for v in row]
        obj["Display fit"] = (
            "Seated in extrusion. Shape key fits the boss to the slot lip."
        )
        pose @= Matrix.Translation((0, _SEATING[step] * 0.001, 0))
        if step.startswith("phone_"):
            pose @= Matrix.Rotation(math.pi / 2, 4, "Y")
        if not obj.data.shape_keys:
            obj.shape_key_add(name="Original CAD")
            key = obj.shape_key_add(name="Seated in slot")
            for point in key.data:
                point.co.y = min(point.co.y, lip * 0.001)
            key.value = 1
    if foot:
        obj["Display fit"] = (
            "A shape key shortens the hidden tip to clear the corner bolt."
        )
        if not obj.data.shape_keys:
            obj.shape_key_add(name="Original CAD")
            key = obj.shape_key_add(name="Clear corner bolt")
            for point in key.data:
                if point.co.z < 0:
                    point.co.z += threads.EXTENSION
            key.value = 1
    if label == "Grub screw":
        # The first set screw meets the shaft's flat, the second its round side.
        depth = 2 if abs(pose[0][2]) > 0.5 else 1.5
        pose @= Matrix.Translation((0, 0, -0.001 * depth))
    obj.matrix_world = pose


def _bevel(obj: Any, label: str) -> None:
    if label in (
        "Bumper",
        "Belt",
        "Spring",
        "Tip",
        "neck",
        "lens_glass",
        "Teflon",
        "pins",
        "solder",
    ):
        return
    mod = obj.modifiers.new("Edge radius", "BEVEL")
    large = label.startswith("Extrusion2040") or obj.active_material.name in (
        _NYLON,
        _ENAMEL,
    )
    mod.width = 0.00011 if large else 0.000047
    mod.segments = 3
    mod.harden_normals = True
    # The set-screw holes already have CAD chamfers. Beveling their rims
    # pinches the smooth hub, so round only the steeper edges on this part.
    mod.angle_limit = math.radians(60 if label == "Motor pulley" else 32)


def _collection(parent: Any, name: str) -> Any:
    group = bpy.data.collections.new(name)
    parent.children.link(group)
    return group


def build(
    folder: Path, names: tuple[str, ...], channels: tuple[tuple[str, str], ...]
) -> None:
    """Link the CAD solids in the same order as the motion channels."""
    root = _collection(bpy.context.scene.collection, "01   PhysiClaw   ·   CAD")
    groups = {key: _collection(root, name) for key, name in _GROUPS.items()}
    envelopes = _collection(groups["belt"], "GT2   ·   Smooth CAD envelopes")
    envelopes.hide_render = True
    envelopes.hide_viewport = True
    cache: dict[tuple[int, bool, float], Any] = {}
    with np.load(folder / "cad.npz") as cad:
        items = zip(
            channels, cad["instances"], cad["poses"], cad["threads"], strict=True
        )
        for i, ((step, label), index, pose, (diameter, pitch)) in enumerate(items):
            foot = i in threads.FOOT_SCREWS
            lip = 0.0
            if label.startswith("TNut_hammer"):
                lip = 1.15 if step in ("phone_20_bed_tnut", "linear_32_x") else 1.05
            key = (int(index), foot, lip)
            if key not in cache:
                cache[key] = _mesh(label, cad[f"vertices{index}"], cad[f"faces{index}"])
            mesh = cache[key]
            # Each driver receives its own surface-mount components.
            if label == "carrier" and mesh.users:
                mesh = mesh.copy()
            obj = bpy.data.objects.new(names[i], mesh)
            if i in (292, 295, 298):
                # The green and black driver sockets share a mesh.
                obj.material_slots[0].link = "OBJECT"
                obj.material_slots[0].material = bpy.data.materials[
                    "PCB • Green driver socket"
                ]
            group = envelopes if label == "Belt" else groups[step.partition("_")[0]]
            group.objects.link(obj)
            obj["CAD step"], obj["CAD part"] = step, label
            if pitch:
                obj["Thread diameter (mm)"] = float(diameter)
                obj["Thread pitch (mm)"] = float(pitch)
            pose[:, 3] *= 0.001
            _seat(obj, step, label, Matrix((*pose, (0, 0, 0, 1))), foot, lip)
            _bevel(obj, label)
    bpy.context.view_layer.update()
