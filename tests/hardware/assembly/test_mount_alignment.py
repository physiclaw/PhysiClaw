"""Measure mating features after the assembly has applied all parent placements."""

import pytest

pytest.importorskip("build123d", reason="CAD group not installed")

from build123d import Location

from hardware.assembly.procedures.camera_30_mount import CAM_MOUNT_GAP, Camera30Mount
from hardware.assembly.procedures.linear_31_x import LI31X
from hardware.parts.standard import camera, gooseneck, t_nut


def world_point(part, xyz):
    return (part.global_location * Location(xyz)).position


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
