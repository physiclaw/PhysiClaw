"""Part-aware CAD feature rules returning projected Shapely regions.

Each rule owns one feature family (belt runs, pockets, seats, etc.). Editorial
visibility adjustments live beside that family. All regions share the view's
projection; this module does not draw SVGs, build assemblies or write files.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Iterable, Iterator
from functools import partial

from build123d import Box, Compound, GeomType, Keep, Location, Plane, Shape, Vector
from shapely import union_all
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry

from hardware.assembly.annotation.geometry import (
    Projection,
    descendants,
    disc,
    native_shape,
    select_parts,
    silhouette,
    visible_face_region,
    world_shape,
)
from hardware.assembly.annotation.specs import Highlight
from hardware.assembly.projection import CADShape


def _board_front(part: CADShape, projection: Projection) -> BaseGeometry:
    """Visible board outline and components above its front edge."""
    from hardware.parts.standard.board import board_x, board_y

    location = part.global_location

    # Components behind the PCB's front edge are hidden by the board.
    # Its exposed thickness remains visible along the left outline.
    board_plane = Polygon(
        [
            projection.point((location * Location((x, y, 0))).position)
            for x, y in (
                (-board_x / 2, -board_y / 2),
                (-board_x / 2, board_y / 2),
                (board_x / 2, board_y / 2),
                (board_x / 2, -board_y / 2),
            )
        ]
    )
    return silhouette(part, projection).difference(board_plane)


def _driver_carrier(part: CADShape, projection: Projection) -> BaseGeometry:
    """Include the exposed pin tips and solder, stopping at the PCB underside."""
    carrier, solder, pins = select_parts(part, "carrier|solder|pins")
    # Split only the pins so their contact with the board cannot hide tips.
    tips = world_shape(pins).split(Plane(part.global_location), Keep.TOP)
    assert isinstance(tips, list)
    top = Compound(children=[world_shape(carrier), world_shape(solder), *tips])
    return silhouette(top, projection)


def _exposed_tube(part: CADShape, projection: Projection) -> BaseGeometry:
    """Stop the tube highlight at the socket rim on the moving head."""
    from hardware.parts.custom import solenoid_mount as mount

    assert part.parent is not None
    [holder] = select_parts(part.parent, "**/SolenoidMount")
    # Treat the plate as solid here. A plane would also trim the fixed end.
    plate = Box(mount.length, mount.width, mount.thickness)
    exposed = world_shape(part).cut(plate.move(holder.global_location))
    return silhouette(exposed, projection, tolerance=0.03)


def _joint_pocket(
    part: CADShape, projection: Projection, *, feature: str
) -> BaseGeometry:
    """Nut-pocket opening on a front or slanted joint face."""
    from hardware.parts.custom import xy_joint_left as joint

    location = part.global_location

    slant = feature.startswith("slant")
    if slant:
        center = joint.slant_origin + joint.slant_x_dir * joint.slant_pocket_face_x
        axis = joint.slant_x_dir
    else:
        center = Vector(joint.extra_hole_x, -joint.width / 2, 0)
        axis = Vector(1, 0, 0)
    points = []
    for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        p = center + axis * (u * joint.pocket_w / 2)
        p.Z = joint.pocket_face_y + v * joint.pocket_h / 2
        if feature.endswith("right"):
            p.X = -p.X
        points.append(projection.point((location * Location(p)).position))
    return Polygon(points)


def _top_face(part: CADShape, projection: Projection) -> BaseGeometry:
    """Top face of a driver slot."""
    location = part.global_location
    native = native_shape(part)
    top = native.bounding_box().max.Z
    faces = [
        face.moved(location)
        for face in native.faces()
        if abs(face.center().Z - top) < 1e-5 and face.normal_at().Z > 0.99
    ]
    return union_all([silhouette(face, projection) for face in faces])


def _hosting_extrusion(part: CADShape, center: Vector) -> CADShape:
    """Find the beam containing a seated feature's world-space center."""
    root = part
    while root.parent is not None:
        root = root.parent
    candidates = []
    for beam in descendants(root):
        if not beam.label.startswith("Extrusion"):
            continue
        point = (beam.global_location.inverse() * Location(center)).position
        bounds = native_shape(beam).bounding_box()
        if all(
            getattr(bounds.min, axis)
            <= getattr(point, axis)
            <= getattr(bounds.max, axis)
            for axis in ("X", "Y", "Z")
        ):
            candidates.append(beam)
    [beam] = candidates
    return beam


def _frame_tnut(part: CADShape, projection: Projection) -> BaseGeometry:
    """Visible faces of a seated frame nut, including its exposed shoulders."""
    location = part.global_location
    native = native_shape(part)
    center = (location * Location(native.bounding_box().center())).position
    beam = _hosting_extrusion(part, center)
    occluder = world_shape(beam).moved(location.inverse())
    direction = projection.direction_in(location)
    return union_all(
        [
            visible_face_region(face, occluder, location, projection)
            for face in native.faces().filter_by(GeomType.PLANE)
            if face.normal_at().dot(direction) > 1e-6
        ]
    )


def _frame_head_recess(part: CADShape, projection: Projection) -> BaseGeometry:
    """Counterbore walls exposed through the near T-slot lips.

    The recess intersects the slot, so its visible cut is not a circular disc.
    The deeper walls and seating floor are hidden by the lips in this view.
    """
    from hardware.parts.standard.extrusion_spec import cb_head_d, slot_lip_under_y

    location = part.global_location
    native = native_shape(part)
    direction = projection.direction_in(location)
    if direction.Y <= 0:
        return Polygon()
    return union_all(
        [
            silhouette(face.moved(location), projection, tolerance=0.005)
            for face in native.faces().filter_by(GeomType.CYLINDER)
            if face.radius is not None
            and abs(face.radius - cb_head_d / 2) < 1e-6
            and slot_lip_under_y - 1e-6 <= face.bounding_box().min.Y
            and face.normal_at().dot(direction) > 0
        ]
    )


def _beam_tnut(part: CADShape, projection: Projection) -> BaseGeometry:
    """Exposed crown and near end of a standard nut inside the 1020 beam."""
    assert part.parent is not None
    [beam] = select_parts(part.parent, "Extrusion1020*")
    location = part.global_location
    native = native_shape(part)
    bounds = native.bounding_box()
    beam_native = world_shape(beam).moved(location.inverse())
    regions = []
    for axis in ("Y", "Z"):
        top = getattr(bounds.max, axis)
        faces = [
            face
            for face in native.faces()
            if abs(getattr(face.center(), axis) - top) < 1e-5
            and getattr(face.normal_at(), axis) > 0.99
        ]
        regions.append(
            union_all(
                [
                    visible_face_region(face, beam_native, location, projection)
                    for face in faces
                ]
            )
        )
    return union_all(regions)


def _stack_seat(part: CADShape, projection: Projection) -> BaseGeometry:
    """Receiving bore under an assembled idler stack."""
    from hardware.parts.custom.xy_joint_left import extra_hole_diameter

    return disc(part, projection, extra_hole_diameter / 2)


def _screw_size(label: str) -> str:
    match = re.search(r"_M(\d+(?:\.\d+)?)", label)
    if match is None:
        raise ValueError(f"Missing metric screw size in {label!r}")
    return match[1]


def _countersink(
    part: CADShape, projection: Projection, *, feature: str
) -> BaseGeometry:
    """The plate hides the conical wall outside the projected entry rim."""
    from hardware.parts.standard.screw import FHCS_DIMS, head_skirt

    size = _screw_size(part.label)
    top = FHCS_DIMS[f"M{size}"]["k"] + head_skirt
    if feature == "joint-countersink":
        from hardware.parts.custom import xy_joint_left as joint

        outer = joint.big_csk_head_diameter / 2
        inner = joint.big_csk_hole_diameter / 2
        angle = joint.csk_angle
    else:
        from hardware.parts._fits import CSK_ANGLE, M5_CSK_HEAD, M5_NORMAL

        outer, inner, angle = M5_CSK_HEAD / 2, M5_NORMAL / 2, CSK_ANGLE

    bottom = top - (outer - inner) / math.tan(math.radians(angle / 2))
    return disc(part, projection, outer, top).difference(
        disc(part, projection, inner, bottom)
    )


def _mount_opening(
    part: CADShape, projection: Projection, *, feature: str
) -> BaseGeometry:
    """Visible inner wall of a SolenoidMount plate bore or countersink."""
    from hardware.assembly.procedures.tapz_20_solenoid_mount import (
        FHCS_EXPLODE,
        FHCS_HEAD_HEIGHT,
        SCREW_EXPLODE,
    )
    from hardware.parts.custom import solenoid_mount as mount

    top: float
    bottom: float
    if feature == "plate-bore":
        outer = inner = mount.keyboard_hole_diameter / 2
        top = -SCREW_EXPLODE
        bottom = top - mount.thickness
    else:
        outer = mount.screen_corner_csk_head_diameter / 2
        inner = mount.screen_corner_csk_hole_diameter / 2
        top = FHCS_HEAD_HEIGHT - FHCS_EXPLODE
        bottom = top - (outer - inner) / math.tan(
            math.radians(mount.screen_corner_csk_angle / 2)
        )
    entry = disc(part, projection, outer, top)
    exit = disc(part, projection, inner, bottom)
    location = part.global_location
    axis = (location * Location((0, 0, 1))).position - location.position
    return (
        entry.difference(exit)
        if axis.dot(projection.direction) > 0
        else exit.difference(entry)
    )


def _camera_mount(part: CADShape, projection: Projection) -> BaseGeometry:
    """Camera assembly outline, excluding hardware buried in the frame."""
    shapes = []
    for leaf in descendants(part):
        if leaf.children or leaf.label.startswith("TNut"):
            continue
        if leaf.label.startswith("Screw_BHCS_M5"):
            # The frame-side shank is hidden; its head remains visible.
            native = native_shape(leaf)
            head = native.split(Plane.XY, Keep.TOP)
            assert isinstance(head, Shape)
            shapes.append(head.moved(leaf.global_location))
        else:
            shapes.append(world_shape(leaf))
    return silhouette(Compound(children=shapes), projection)


def _receiving_seat(
    part: CADShape, projection: Projection, *, feature: str
) -> BaseGeometry:
    """Receiving marker on the frame's world -Y face or a slider mating plane."""
    location = part.global_location
    if feature == "frame-seat":
        from hardware.assembly.procedures.frame_10_extrusion_tnut import (
            EXT_THICKNESS,
        )
        from hardware.parts.standard.extrusion_spec import leg, slot_lip_under_y
        from hardware.parts.standard.t_nut import ENGAGEMENT_Y, HALF_PROFILES

        origin = location.position
        axis = (location * Location((0, 0, 1))).position - origin
        # The standard T-nut bore opens below the extrusion's outer face.
        nut_crown = HALF_PROFILES["standard"][-1][1] - ENGAGEMENT_Y["standard"]
        recess = leg - slot_lip_under_y - nut_crown
        z = (-EXT_THICKNESS + recess - origin.Y) / axis.Y
    else:
        from hardware.parts.custom.belt_clamp import slot_depth, thickness

        z = -(thickness - slot_depth)
    radius = float(_screw_size(part.label)) / 2
    if feature == "slider-seat":
        from hardware.parts.standard.mgn9h import mount_hole_chamfer, mount_hole_dia

        radius = mount_hole_dia / 2 + mount_hole_chamfer
    region: BaseGeometry = disc(part, projection, radius, z)
    if feature == "frame-seat":
        center = (location * Location((0, 0, z))).position
        beam = _hosting_extrusion(part, center)
        # The screw's +Z points outboard. Only the slot lip ahead of the
        # recessed crown can hide its opening; cavity material behind cannot.
        front = (
            world_shape(beam)
            .moved(location.inverse())
            .split(Plane(origin=(0, 0, z)), Keep.TOP)
        )
        if front is not None:
            front = Compound(children=front if isinstance(front, list) else [front])
            mask = silhouette(front.moved(location), projection)
            if region.intersection(mask).area > 1e-7:
                region = region.difference(mask)
    return region


def _mount_seat(part: CADShape, projection: Projection) -> BaseGeometry:
    """Solenoid-mount opening receiving an exploded screw."""
    from hardware.assembly.procedures.tapz_11_solenoid_attach import SCREW_EXPLODE
    from hardware.parts.custom.solenoid_mount import screen_pattern_hole_diameter

    return disc(
        part, projection, screen_pattern_hole_diameter / 2, -SCREW_EXPLODE, segments=40
    )


def _shaft_flat(part: CADShape, projection: Projection) -> BaseGeometry:
    """Motor D-flat that receives the pulley grub screw."""
    from hardware.parts.standard.motor import (
        d_cut_flat_dist,
        d_cut_length,
        rod_diameter,
    )

    location = part.global_location

    # Highlight the D-flat that receives the pulley grub screw.
    native = native_shape(part)
    bounds = native.bounding_box()
    top = bounds.max.Z
    half_width = math.sqrt((rod_diameter / 2) ** 2 - d_cut_flat_dist**2)
    return Polygon(
        [
            projection.point((location * Location((x, d_cut_flat_dist, z))).position)
            for x, z in (
                (-half_width, top - d_cut_length),
                (half_width, top - d_cut_length),
                (half_width, top),
                (-half_width, top),
            )
        ]
    )


def _solenoid_mount_holes(part: CADShape, projection: Projection) -> BaseGeometry:
    """The two mounting openings on the solenoid side wall."""
    from hardware.parts.standard import solenoid as coil

    location = part.global_location

    return union_all(
        [
            Polygon(
                [
                    projection.point(
                        (
                            location
                            * Location(
                                (
                                    -coil.outer_w / 2,
                                    -coil.depth / 2
                                    + coil.mount_hole_dia / 2 * math.cos(a),
                                    z + coil.mount_hole_dia / 2 * math.sin(a),
                                )
                            )
                        ).position
                    )
                    for a in (i * math.tau / 40 for i in range(40))
                ]
            )
            for z in (-coil.mount_hole_z_spacing / 2, coil.mount_hole_z_spacing / 2)
        ]
    )


FEATURES: dict[str, Callable[[CADShape, Projection], BaseGeometry]] = {
    "silhouette": silhouette,
    "surface": partial(silhouette, fill_holes=False),
    "board-front": _board_front,
    "driver-carrier": _driver_carrier,
    "exposed-tube": _exposed_tube,
    "front-pocket": partial(_joint_pocket, feature="front-pocket"),
    "front-pocket-right": partial(_joint_pocket, feature="front-pocket-right"),
    "slant-pocket": partial(_joint_pocket, feature="slant-pocket"),
    "slant-pocket-right": partial(_joint_pocket, feature="slant-pocket-right"),
    "top-face": _top_face,
    "frame-tnut": _frame_tnut,
    "frame-head-recess": _frame_head_recess,
    "beam-tnut": _beam_tnut,
    "stack-seat": _stack_seat,
    "joint-countersink": partial(_countersink, feature="joint-countersink"),
    "countersink-wall": partial(_countersink, feature="countersink-wall"),
    "exploded-countersink": partial(_mount_opening, feature="exploded-countersink"),
    "camera-mount": _camera_mount,
    "frame-seat": partial(_receiving_seat, feature="frame-seat"),
    "slider-seat": partial(_receiving_seat, feature="slider-seat"),
    "mount-seat": _mount_seat,
    "plate-bore": partial(_mount_opening, feature="plate-bore"),
    "shaft": _shaft_flat,
    "mount-holes": _solenoid_mount_holes,
}


def feature_region(
    part: CADShape, projection: Projection, feature: str
) -> BaseGeometry:
    """Resolve a declared feature name to its projected region."""
    try:
        rule = FEATURES[feature]
    except KeyError:
        raise ValueError(f"Unknown highlight feature {feature!r}") from None
    return rule(part, projection)


def occlusion_region(
    root: CADShape, projection: Projection, selector: str, *, fill_slots: bool = False
) -> BaseGeometry:
    """Project foreground leaves; optionally close extrusion slot-mouth gaps."""
    regions = []
    for occluder in select_parts(root, selector):
        for leaf in descendants(occluder):
            if leaf.children:
                continue
            region = silhouette(leaf, projection)
            if fill_slots and leaf.label.startswith("Extrusion"):
                region = region.convex_hull
            regions.append(region)
    return union_all(regions)


def highlight_regions(
    highlights: Iterable[Highlight],
    *,
    visible_root: CADShape,
    assembled_root: CADShape,
    projection: Projection,
) -> Iterator[tuple[Highlight, BaseGeometry]]:
    """Yield (Highlight, Shapely region) pairs in projected 2D millimetres.

    Seated targets use assembled geometry with the exploded view's camera.
    Masks always come from visible_root, never from assembled_root. Both models
    are supplied by the caller; this function does not build them. The mask
    cache is local to this one camera and figure.
    """
    masks = {}
    for highlight in highlights:
        target = assembled_root if highlight.assembled else visible_root
        region = union_all(
            [
                feature_region(part, projection, highlight.feature)
                for part in select_parts(target, highlight.part)
            ]
        )
        if highlight.occluded_by:
            key = highlight.occluded_by, highlight.fill_occluder_slots
            if key not in masks:
                masks[key] = occlusion_region(
                    visible_root,
                    projection,
                    highlight.occluded_by,
                    fill_slots=highlight.fill_occluder_slots,
                )
            region = region.difference(masks[key])
        if not region.is_empty:
            yield highlight, region
