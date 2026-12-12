"""Read, validate and write JSON sources for the hardware documents."""

import json
import shutil
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Never

from hardware.documents import BuildError
from hardware.documents.common import HTML_LANG, LocalizedText
from hardware.port.filesystem import staged_file


def read_json(path: Path) -> object:
    """Reject duplicate fields and nonstandard constants such as NaN and Infinity."""

    def object_pairs(pairs: Iterable[tuple[str, object]]) -> dict[str, object]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise BuildError(f"{path.name}: duplicate JSON field {key!r}")
            result[key] = value
        return result

    def invalid_constant(value: str) -> Never:
        raise BuildError(f"{path.name}: invalid JSON constant {value}")

    return json.loads(
        path.read_text(encoding="utf-8"),
        object_pairs_hook=object_pairs,
        parse_constant=invalid_constant,
    )


def write_json(path: Path, data: object) -> None:
    """Keep the previous file intact if serialization or writing fails."""
    with staged_file(path) as staged:
        staged.write_text(
            json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        if path.is_file():
            shutil.copymode(path, staged)


def text_value(value: object, where: str, *, localized: bool = False) -> LocalizedText:
    """Check a text field and require English as the fallback for translations."""
    if isinstance(value, str) and not localized:
        return value
    if not isinstance(value, dict) or not all(
        isinstance(text, str) or (lang != "en" and text is None)
        for lang, text in value.items()
    ):
        expected = (
            "a language-to-text object"
            if localized
            else "text or a language-to-text object"
        )
        raise BuildError(f"{where}: expected {expected}")
    require_fields(value, ("en",), where, tuple(HTML_LANG))
    return value


def require_fields(
    value: object,
    fields: tuple[str, ...],
    where: str,
    optional: tuple[str, ...] = (),
) -> dict[str, object]:
    if not isinstance(value, dict):
        raise BuildError(f"{where}: expected an object")
    for field in fields:
        if field not in value:
            raise BuildError(f"{where}.{field}: required field is missing")
    for field in value:
        if field not in fields and field not in optional:
            raise BuildError(f"{where}.{field}: unknown field")
    return value


def text_fields(
    value: Mapping[str, object],
    fields: tuple[str, ...],
    where: str,
    *,
    localized: bool = False,
) -> None:
    for field in fields:
        if field in value:
            text_value(value[field], f"{where}.{field}", localized=localized)


def string_fields(
    value: Mapping[str, object],
    fields: tuple[str, ...],
    where: str,
    *,
    nonempty: bool = False,
) -> None:
    for field in fields:
        if field not in value:
            continue
        text = value[field]
        if not isinstance(text, str) or (nonempty and not text.strip()):
            expected = "nonempty text" if nonempty else "text"
            raise BuildError(f"{where}.{field}: expected {expected}")


def boolean_field(value: Mapping[str, object], field: str, where: str) -> None:
    if field in value and not isinstance(value[field], bool):
        raise BuildError(f"{where}.{field}: expected a boolean")
