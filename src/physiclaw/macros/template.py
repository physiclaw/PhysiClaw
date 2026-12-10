"""Parse named placeholders and escaped braces in macro strings."""

import re
from collections.abc import Mapping


class TemplateError(ValueError):
    """A malformed template. `model.MacroError` subclasses this, so parse
    reports it like any other load failure while this module stays free of
    macro-specific imports."""


# One pass tokenizes escapes, placeholders, and stray braces together —
# `{{`/`}}` must win over `{name}` so an escaped brace never half-matches.
TOKEN_RE = re.compile(r"\{\{|\}\}|\{([a-z][a-z0-9_]*)\}|[{}]")


def fill(text: str, values: Mapping[str, str]) -> str:
    """Return text with declared inputs substituted and escaped braces unescaped.

    Callers validate the template and resolve all referenced names before
    substitution.
    """
    return TOKEN_RE.sub(lambda m: _replace_token(m, values), text)


def placeholders(value: str) -> set[str]:
    """Return the referenced input names. Unescaped braces outside a valid placeholder
    raise TemplateError.
    """
    names: set[str] = set()
    for m in TOKEN_RE.finditer(value):
        if m.group(0) in ("{{", "}}"):
            continue
        if m.group(1) is None:
            raise TemplateError(
                f"stray {m.group(0)!r} in {value!r} — use {{name}} for a "
                "declared input, or {{{{ / }}}} for a literal brace"
            )
        names.add(m.group(1))
    return names


def _replace_token(m: re.Match[str], values: Mapping[str, str]) -> str:
    token = m.group(0)
    if token == "{{":
        return "{"
    if token == "}}":
        return "}"
    return values[m.group(1)]
