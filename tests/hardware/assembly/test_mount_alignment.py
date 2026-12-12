"""Measure mating features after the assembly has applied all parent placements."""

import pytest

pytest.importorskip("build123d", reason="CAD group not installed")

from build123d import Location, Vector

from hardware.assembly.annotation.geometry import select_parts, world_shape
from hardware.assembly.belt_routing import motor_path
from hardware.assembly.procedures.board_30_pcb import BO30Pcb
from hardware.assembly.procedures.camera_30_mount import CAM_MOUNT_GAP, Camera30Mount
from hardware.assembly.procedures.linear_31_x import LI31X
from hardware.assembly.procedures.linear_47_idler_rj2 import LI47IdlerRj2
from hardware.assembly.procedures.wire_10_tmc2209 import WI10Tmc2209
from hardware.assembly.projection import CADShape
from hardware.parts.custom import pcb_holder
from hardware.parts.standard import board, camera, gooseneck, pulley, t_nut


def world_point(part: CADShape, xyz: tuple[float, float, float]) -> Vector:
    return (part.global_location * Location(xyz)).position


def assert_contact_without_overlap(first: CADShape, second: CADShape) -> None:
    a, b = world_shape(first), world_shape(second)
    assert a.distance_to(b) < 1e-7
    overlap = a.intersect(b)
    if overlap is not None:
        shapes = overlap if isinstance(overlap, list) else [overlap]
        assert sum(shape.volume for shape in shapes) < 1e-7


@pytest.fixture(scope="module")
def carriage():
    return LI47IdlerRj2().build()


def test_belt_wrap_centers_match_installed_pulleys_and_idlers(carriage):
    wrapped = sorted(
        point
        for motor in ("A", "B")
        for point, radius in motor_path(motor)
        if radius is not None
    )
    centers = []
    for part in select_parts(carriage, "**/Pulley2GT20T|**/pulley"):
        hub = pulley.hub_height if part.label == "pulley" else 0
        centers.append(tuple(world_point(part, (0, 0, hub + pulley.flange_belt_h / 2))))
    assert len(centers) == len(wrapped) == 14
    for center, waypoint in zip(sorted(centers), wrapped, strict=True):
        assert center == pytest.approx(waypoint)


def test_carriage_shoulders_seat_on_joint_faces_and_threads_reach_nuts(carriage):
    for stack, hand in (
        ("linear_40_idler_lj1", "Right"),
        ("linear_42_idler_lj2", "Right"),
        ("linear_44_idler_rj1", "Left"),
        ("linear_46_idler_rj2", "Left"),
    ):
        [joint] = select_parts(carriage, f"**/XyJoint{hand}")
        [bundle] = select_parts(carriage, f"**/{stack}")
        [screw] = select_parts(bundle, "Screw_SHOULDER*")
        assert bundle.parent is not None
        [nut] = select_parts(bundle.parent, "Nut")
        assert_contact_without_overlap(screw, joint)
        assert_contact_without_overlap(screw, nut)


def test_pcb_nuts_seat_in_holder_recesses_and_engage_screws():
    assert board.hole_locations() == pcb_holder.standoff_locs(0)
    model = BO30Pcb().build()
    [holder] = select_parts(model, "**/PcbHolder")
    screws = select_parts(model, "Screw_BHCS*")
    nuts = select_parts(model, "Nut")
    assert len(nuts) == 4
    for screw, nut in zip(screws, nuts, strict=True):
        assert_contact_without_overlap(nut, holder)
        assert_contact_without_overlap(nut, screw)


def test_driver_spacers_seat_on_sockets_and_exposed_pins_fit_inside():
    model = WI10Tmc2209().build()
    sockets = select_parts(model, "MksBoard/driver_slot")
    drivers = select_parts(model, "Tmc2209")
    assert len(drivers) == 2
    for index, driver in enumerate(drivers):
        [spacer] = select_parts(driver, "plastic")
        [pins] = select_parts(driver, "pins")
        assert len(pins.solids()) == 16
        [carrier] = select_parts(driver, "carrier")
        [solder] = select_parts(driver, "solder")
        for part in (spacer, carrier, solder):
            assert_contact_without_overlap(pins, part)
        pair = sockets[index * 2 : index * 2 + 2]
        assert len(pair) == 2
        for socket in pair:
            assert_contact_without_overlap(spacer, socket)
            assert_contact_without_overlap(pins, socket)


def test_crossbeam_nut_bores_align_with_both_joint_screws():
    assembly = LI31X()
    model = assembly.build()
    beam = next(child for child in model.children if child.label == "linear_30_x")
    nuts = [part for part in beam.children if part.label == "TNut_standard_M5"]
    bore_z = t_nut.LENGTHS["standard"] / 2
    bores = sorted(
        (world_point(nut, (0, 0, bore_z)) for nut in nuts), key=lambda p: p.X
    )
    holes = sorted(assembly.joint_base.big_csk_world_centers)
    assert len(bores) == len(holes) == 2
    for bore, (x, _, z) in zip(bores, holes, strict=True):
        assert pytest.approx((x, z)) == (bore.X, bore.Z)


@pytest.mark.parametrize("exploded", [False, True])
def test_camera_socket_meets_stud_collar_along_mount_axis(exploded):
    model = Camera30Mount(exploded=exploded).build()
    cam = next(part for part in model.children if part.label == "Camera")
    stud = next(part for part in model.leaves if part.label == "male_stud")

    seat = world_point(stud, (0, 0, gooseneck.male_collar_len))
    tip = world_point(stud, (0, 0, gooseneck.male_collar_len + gooseneck.stud_len))
    axis = (tip - seat).normalized()
    mouth = world_point(cam, (0, camera.width / 2, camera.height / 2))
    bottom = world_point(
        cam, (0, camera.width / 2 - camera.mount_depth, camera.height / 2)
    )

    expected = seat + axis * (CAM_MOUNT_GAP if exploded else 0)
    assert (mouth - expected).length < 1e-7
    assert (bottom - mouth).normalized().dot(axis) == pytest.approx(1)
