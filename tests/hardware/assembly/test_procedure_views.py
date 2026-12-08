"""Check procedure view declarations against the cameras available at render time."""

import pytest

pytest.importorskip("build123d", reason="CAD group not installed")

from hardware import check
from hardware.assembly import base
from hardware.assembly.base import BaseAssembly
from hardware.assembly.dispatch import load_class
from hardware.scheme import NAMED_VIEW_TAGS


def test_static_view_shortcuts_match_the_exported_assembly_constants():
    exported = {name: tag for name, tag in vars(base).items() if "_CAM" in name}
    assert exported == NAMED_VIEW_TAGS


@pytest.mark.parametrize(
    "tag", [("assembled", True), ("assembled", 0.5), ("assembled", [])]
)
def test_renderer_reports_invalid_camera_tags(tag):
    assembly = BaseAssembly()
    assembly.views = [tag]
    with pytest.raises(ValueError, match=r"BaseAssembly\.views: unknown view tag"):
        _ = assembly.view_indices


def test_static_views_agree_with_both_runtime_variants():
    findings, declarations = check.check_procedures()
    assert not findings
    for stem, declared in declarations.items():
        cls = load_class(stem)
        for variant in ("assembled", "exploded"):
            assembly = cls(exploded=variant == "exploded")
            expected = (
                set(range(len(assembly.cameras)))
                if declared is None
                else {index for name, index in declared if name == variant}
            )
            assert set(assembly.view_indices) == expected, (stem, variant)
