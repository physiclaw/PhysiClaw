import copy
import sys
from collections.abc import Hashable
from pathlib import Path
from typing import Literal, cast

from build123d import BuildPart, Compound, Part, Solid, export_step

from hardware.parts.export import export_all as export_all
from hardware.parts.export import export_main as export_main
from hardware.port.filesystem import (
    atomic_output,
    is_nonempty_file,
    require_local_directory,
    staged_file,
)
from hardware.scheme import STEP_DIR

type ModelShape = Compound | Solid
type GeometryKey = tuple[Hashable, ...]
type BomKey = tuple[str, *tuple[str | int | float, ...]]

type BomCategory = Literal["standard", "custom"]

# Register each built part before assembly placement. The BOM can then
# count moved or rotated parts without tracking their shape objects.
BOM_REGISTRY: list[tuple[BomKey, int, BomCategory, str | None]] = []

# Cache one template per part class and geometry. Each instance gets its own
# wrapper so placement and labeling leave the template unchanged.
_BUILD_CACHE: dict[tuple[type[object], GeometryKey], ModelShape] = {}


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
        if isinstance(qty, bool) or not isinstance(qty, int) or qty < 1:
            raise ValueError(f"Part quantity must be a positive integer, got {qty!r}")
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
        """Return the key used to group parts in the BOM.

        The default key is the class name. Include dimensions that distinguish
        variants. Assemblies return None so only their components are counted.
        """
        return (type(self).__name__,)

    def bom_display(self) -> str | None:
        """Optional human-readable label for the BOM table. Return None
        to use the default algorithm in ``hardware.assembly.bom.BomEntry``
        (head + space-joined strings + ×-prefixed numbers). Override
        when that default doesn't read naturally for a specific part."""
        return None

    def geom_key(self) -> GeometryKey | None:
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
        shape: ShapeT | None
        if (geometry := self.geom_key()) is None:
            shape = self._build()
        else:
            # Including the concrete class in the key preserves the shape type.
            cache_key = (type(self), geometry)
            shape = cast(ShapeT | None, _BUILD_CACHE.get(cache_key))
            if shape is None:
                shape = self._build()
                _BUILD_CACHE[cache_key] = shape
            shape = copy.copy(shape)
        if not shape.label:
            shape.label = type(self).__name__
        key = self.bom_key()
        if key is not None:
            BOM_REGISTRY.append((key, self.qty, self.bom_category, self.bom_display()))
        self._built = shape
        return shape

    def export(self, *, path: Path | None = None) -> ShapeT:
        """Write a complete STEP file to the chosen or default destination."""
        shape = self.build()
        if path is None:
            path = self.output_path()
            output = atomic_output(path)
        else:
            # A caller's directory may already contain a file named part.tmp.
            require_local_directory(path.parent)
            path.parent.mkdir(parents=True, exist_ok=True)
            output = staged_file(path)
        with output as tmp:
            if not export_step(shape, str(tmp)) or not is_nonempty_file(tmp):
                raise RuntimeError(f"Could not export STEP: {path}")
        return shape


class BaseStandardPart(BasePart[ModelShape]):
    """Off-the-shelf purchasable parts. Opts into geometry caching by
    aliasing ``geom_key`` to ``bom_key`` — appropriate when matching
    BOM keys always produce identical geometry. Parts whose geometry
    varies within a BOM key override ``geom_key`` in the subclass."""

    def geom_key(self) -> GeometryKey | None:
        return self.bom_key()


class BaseCustomPart(BasePart[ModelShape]):
    """Parts manufactured for this build (printed / machined). BOM
    aggregation tags them as ``custom``; geometry caching opted in the
    same way as ``BaseStandardPart``."""

    bom_category: BomCategory = "custom"

    def geom_key(self) -> GeometryKey | None:
        return self.bom_key()
