import copy
import sys
from pathlib import Path
from typing import Literal, cast

from build123d import BuildPart, Compound, Part, Solid, export_step

from hardware.parts.export import export_all as export_all
from hardware.parts.export import export_main as export_main
from hardware.scheme import STEP_DIR

type ModelShape = Compound | Solid
type BomKey = tuple[str, *tuple[str | int | float, ...]]

type BomCategory = Literal["standard", "custom"]

# Register each built part before assembly placement. The BOM can then
# count moved or rotated parts without tracking their shape objects.
BOM_REGISTRY: list[tuple[BomKey, int, BomCategory, str | None]] = []

# Geometry cache: geom_key → pristine _build() shape. Each instance gets a
# separate wrapper so assembly parenting and labels cannot mutate the template.
# Only leaf parts opt in; assemblies recompose leaves to retain their anchors.
# Subprocess batching in build_procedures bounds this cache's lifetime.
_BUILD_CACHE: dict[tuple[object, ...], ModelShape] = {}


def built_part(builder: BuildPart) -> Part:
    """Get the finished geometry of a part builder after its context exits."""
    part = builder.part
    if part is None:
        raise ValueError("Part builder produced no geometry")
    return part


class BasePart[ShapeT: ModelShape]:
    """Build and export a part, and record its quantity in the assembly BOM.

    Implement _build to produce the shape. The default STEP filename combines
    the module stem and quantity. Override name_suffix for parts sold in
    multiple sizes, and include those dimensions in bom_key so the BOM can
    distinguish them. Assemblies return None from bom_key so only their
    component parts contribute to the total.
    """

    bom_category: BomCategory = "standard"
    _built: ShapeT | None = None

    def __init__(self, qty: int = 1) -> None:
        self.qty = qty

    @classmethod
    def _module_stem(cls) -> str:
        filename = sys.modules[cls.__module__].__file__
        assert filename is not None
        return Path(filename).stem

    def name_suffix(self) -> str:
        return f"_x{self.qty}"

    def output_path(self) -> Path:
        return STEP_DIR / f"{self._module_stem()}{self.name_suffix()}.step"

    def bom_key(self) -> BomKey | None:
        """Hashable identity used to aggregate this part in the BOM.

        Default uses the class name alone — fine for zero-arg parts
        (Bumper, Tip). Override to include parameters that distinguish
        instances (size, length, kind). Return None to exclude this part
        from the BOM (assemblies do this)."""
        return (type(self).__name__,)

    def bom_display(self) -> str | None:
        """Optional human-readable label for the BOM table. Return None
        to use the default algorithm in ``hardware.assembly.bom.BomEntry``
        (head + space-joined strings + ×-prefixed numbers). Override
        when that default doesn't read naturally for a specific part."""
        return None

    def geom_key(self) -> tuple[object, ...] | None:
        """Return the geometry cache key, or None to build a fresh shape.

        Standard and custom parts default to their BOM key. Override this when a
        part can have the same purchasing specification but a different shape,
        such as a belt route or the position of a rail slider.
        """
        return None

    def _build(self) -> ShapeT:
        raise NotImplementedError

    def build(self) -> ShapeT:
        """Return the labeled shape and record this instance in the BOM once.

        Repeated calls on an instance return the same shape. When geom_key is set,
        instances with matching geometry share a cached template but each gets a
        separate shape wrapper for placement and labeling. A cache hit bypasses
        _build, so initialize any required instance attributes elsewhere. Assemblies
        use the uncached path to build their child trees and placement anchors.
        """
        if (cached := self._built) is not None:
            return cached
        gkey = self.geom_key()
        shape: ShapeT | None
        if gkey is None:
            shape = self._build()
        else:
            shape = cast(ShapeT | None, _BUILD_CACHE.get(gkey))
            if shape is None:
                shape = self._build()
                _BUILD_CACHE[gkey] = shape
            shape = copy.copy(shape)
        if not getattr(shape, "label", None):
            shape.label = type(self).__name__
        self._built = shape
        key = self.bom_key()
        if key is not None:
            BOM_REGISTRY.append((key, self.qty, self.bom_category, self.bom_display()))
        return shape

    def export(self) -> ShapeT:
        shape = self.build()
        path = self.output_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        # Write via a temp name and rename into place so the final path
        # only ever holds a complete STEP — the build pipeline's crash
        # retries trust an existing file as done.
        tmp = path.with_suffix(".tmp")
        try:
            if not export_step(shape, str(tmp)):
                raise RuntimeError(f"Could not export STEP: {path}")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)
        return shape


class BaseStandardPart(BasePart[ModelShape]):
    """Off-the-shelf purchasable parts. Opts into geometry caching by
    aliasing ``geom_key`` to ``bom_key`` — appropriate when matching
    BOM keys always produce identical geometry. Parts whose geometry
    varies within a BOM key override ``geom_key`` in the subclass."""

    def geom_key(self) -> tuple[object, ...] | None:
        return self.bom_key()


class BaseCustomPart(BasePart[ModelShape]):
    """Parts manufactured for this build (printed / machined). BOM
    aggregation tags them as ``custom``; geometry caching opted in the
    same way as ``BaseStandardPart``."""

    bom_category: BomCategory = "custom"

    def geom_key(self) -> tuple[object, ...] | None:
        return self.bom_key()
