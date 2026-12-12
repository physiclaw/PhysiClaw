"""Read and write UTF-8 text and parse the JSON records used across PhysiClaw."""

import json
import math
import tempfile
import unicodedata
from collections.abc import Iterable, Iterator, Mapping
from contextlib import suppress
from pathlib import Path
from typing import Any, Never, SupportsIndex, SupportsInt, cast

from physiclaw.port import filesystem

_MAX_JSON_DEPTH = 256


def json_mapping_default(value: object) -> dict[object, object]:
    """Let json.dumps encode read-only mappings, including nested ones."""
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


def load_json(
    text: str | bytes | bytearray, *, max_depth: int = _MAX_JSON_DEPTH, **kwargs: Any
) -> object:
    """Decode JSON with a limit on container nesting.

    A root object or array counts as one level. Extra keywords go to json.loads.
    """
    try:
        value = json.loads(text, **kwargs)
    except RecursionError as exc:
        raise ValueError("JSON exceeds maximum nesting depth") from exc
    # Leave scalar conversion to the caller's decoder hooks.
    validate_json_value(value, max_depth=max_depth, check_scalars=False)
    return value


def validate_json_value(
    value: object, *, max_depth: int = _MAX_JSON_DEPTH, check_scalars: bool = True
) -> None:
    """Limit nesting and, by default, validate object keys and scalar values."""
    # Keep just one iterator per depth, even for arrays with many values.
    pending: list[Iterator[object]] = [iter((value,))]
    while pending:
        for item in pending[-1]:
            if not isinstance(item, (dict, list)):
                if check_scalars:
                    _check_json_scalar(item)
                continue
            if len(pending) > max_depth:
                raise ValueError(f"JSON nesting exceeds {max_depth} containers")
            if isinstance(item, dict):
                if check_scalars and any(not isinstance(k, str) for k in item):
                    raise ValueError("JSON object keys must be strings")
                pending.append(reversed(item.values()))
            else:
                pending.append(reversed(item))
            break  # Visit the child before resuming its parent.
        else:
            pending.pop()


def _check_json_scalar(value: object) -> None:
    if isinstance(value, float):
        _finite_json_number(value)
    elif value is not None and not isinstance(value, (str, int, bool)):
        raise ValueError("expected a JSON value")


def _finite_json_number(value: str | float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def _unique_object(pairs: Iterable[tuple[str, object]]) -> dict[str, object]:
    result: dict[str, object] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _reject_constant(value: str) -> Never:
    raise ValueError(f"invalid JSON constant: {value}")


def strict_json(text: str | bytes, *, max_depth: int = _MAX_JSON_DEPTH) -> object:
    """Reject duplicate keys and non-finite numbers, including float overflow."""
    return load_json(
        text,
        max_depth=max_depth,
        object_pairs_hook=_unique_object,
        parse_constant=_reject_constant,
        parse_float=_finite_json_number,
    )


def finite_json(text: str | bytes) -> object:
    """Reject non-finite numbers and keep the last value for each repeated key."""
    return load_json(
        text, parse_float=_finite_json_number, parse_constant=_finite_json_number
    )


def json_object(text: str | bytes) -> dict[str, object] | None:
    """Return None for invalid JSON, non-finite numbers or a non-object root."""
    try:
        value = finite_json(text)
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


def json_span(text: str, opener: str, closer: str) -> object:
    """Parse the outermost JSON span (`opener`..`closer`) out of an LLM
    reply — tolerant of ```json fences and surrounding prose. None on
    anything malformed; payload validation stays with the caller. The one
    home for the idiom (curate's list replies, the conductor's decision
    objects)."""
    start, end = text.find(opener), text.rfind(closer)
    if start == -1 or end <= start:
        return None
    try:
        return load_json(text[start : end + 1])
    except (ValueError, TypeError):
        return None


def event_count(value: object) -> int:
    """Read an event counter, treating missing or empty values as zero."""
    return int(cast(str | bytes | SupportsInt | SupportsIndex, value or 0))


def iter_jsonl(path: Path, needle: str | None = None) -> Iterator[dict[str, object]]:
    """The objects of a JSONL file, streamed; a malformed line is skipped, a
    missing file yields nothing. `needle` skips lines that cannot be
    wanted before they are parsed (a substring the wanted records
    carry) — the reader still checks the record."""
    if not path.exists():
        return
    # Decode per line: a torn UTF-8 sequence must not discard the rest
    # of the stream (TextIOWrapper can fail while decoding a whole chunk).
    with open(path, "rb") as f:
        for raw in f:
            try:
                line = raw.decode("utf-8")
                if needle is not None and needle not in line:
                    continue
                rec = load_json(line)
            except ValueError:
                continue
            if isinstance(rec, dict):
                yield rec


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def read_json_object(path: Path) -> dict[str, object] | None:
    """Read optional JSON metadata, treating missing or malformed files as absent."""
    try:
        return json_object(read_text(path))
    except (OSError, UnicodeError):
        return None


def write_text(path: Path, data: str) -> None:
    # Encode before opening: invalid Unicode must not truncate existing state.
    # Binary output also preserves LF without Windows newline translation.
    path.write_bytes(data.encode("utf-8"))


def write_text_atomic(path: Path, data: str) -> None:
    """Replace a text file only after its complete UTF-8 contents are written.

    Each writer owns a sibling temporary file; the last rename wins. A failed
    write or rename preserves the previous file and removes the temporary one.
    The parent directory must exist. This does not serialize read/modify/write.
    """
    # A fixed prefix fits even when the destination name fills the filename limit.
    with tempfile.NamedTemporaryFile(
        dir=path.parent, prefix=".physiclaw-", suffix=".tmp", delete=False
    ) as f:
        tmp = Path(f.name)
    try:
        write_text(tmp, data)
        filesystem.replace_file(tmp, path)
    finally:
        with suppress(OSError):
            tmp.unlink(missing_ok=True)


def append_text(path: Path, data: str) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(data)


def append_line(path: Path, text: str) -> None:
    """Append UTF-8 text followed by LF, starting on a new line.

    Preserve existing bytes, including CRLF/CR endings. Inspect only the last
    byte so appending to a growing daily log does not reread the whole file.
    Encode before opening so invalid Unicode cannot leave a partial record.
    """
    data = (text + "\n").encode("utf-8")
    separator = b""
    with path.open("a+b") as f:
        if f.tell():
            f.seek(-1, 2)
            if f.read(1) not in (b"\n", b"\r"):
                separator = b"\n"
        f.write(separator + data)


def clip(text: str, limit: int) -> str:
    """Truncate text to the character limit, counting the ellipsis toward it."""
    if limit <= 0:
        return ""
    if len(text) <= limit:
        return text
    return text[: limit - 1] + "…"


def fold(text: str) -> str:
    """The one case-and-width folding: NFKC, casefold, whitespace
    removed, NFKC again — Unicode's NFKC_Casefold shape. The last pass
    is load-bearing: NFKC turns a spacing mark (¯ ¨) into a space plus
    a combining mark, and once the space is gone that mark composes
    with its new neighbour, so a single pass is not idempotent (a
    property test found "Õ¯"). Every reader that compares text by
    meaning folds through here."""
    folded = "".join(unicodedata.normalize("NFKC", text).casefold().split())
    return unicodedata.normalize("NFKC", folded)
