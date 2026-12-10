"""Load YAML playbook data and bind shared scalar validators to each kind of
specification error.
"""

from collections.abc import Callable
from typing import Protocol

from physiclaw.common.placeholders import resolve_data_placeholders
from physiclaw.common.yaml import safe_yaml
from physiclaw.macros.model import (
    INPUT_NAME_RE as INPUT_NAME_RE,
)
from physiclaw.macros.model import (
    MAX_NAME_LEN as MAX_NAME_LEN,
)
from physiclaw.macros.model import (
    MAX_PROSE_LEN as MAX_PROSE_LEN,
)
from physiclaw.macros.model import (
    NAME_RE as NAME_RE,
)
from physiclaw.macros.model import MacroError
from physiclaw.macros.model import check_name as _model_check_name


class SpecError(ValueError):
    """Base error for invalid playbook and page specifications."""


# YAML 1.2 safe loader, pure-python, load-only — the same construction as
# `macros/parse.py`. `load_yaml` below is the resolved-spec door; the
# install flow's raw template read (`load.files.read_template_manifest`)
# shares the instance.
yaml_loader = safe_yaml()


def load_yaml(
    text: str,
    error_cls: type[Exception],
    where: str = "",
    values: dict[str, str] | None = None,
) -> object:
    """Load YAML with aliases disabled and resolve string placeholders. Parsing
    failures raise error_cls.
    """
    prefix = f"{where}: " if where else ""
    try:
        data = yaml_loader.load(text)
    except Exception as e:  # loader errors are not confined to YAMLError
        raise error_cls(f"{prefix}invalid YAML: {e or type(e).__name__}") from e
    return resolve_data_placeholders(data, error_cls, values)


class _ProseValidator(Protocol):
    def __call__(self, value: object, where: str, *, lines: int = 1) -> str: ...


def bind(
    err: type[ValueError],
) -> tuple[
    Callable[[object, str], str],
    _ProseValidator,
    Callable[[object, str], str | None],
    Callable[[object, str], None],
]:
    """Return string, prose, optional-prose, and name validators that raise the
    supplied error type.
    """

    def require_str(value: object, where: str) -> str:
        if isinstance(value, str) and value.strip():
            return value.strip()
        if value is None or isinstance(value, str):
            raise err(f"{where} is required and must be a non-empty string")
        raise err(
            f"{where} must be a string but YAML parsed {value!r} "
            f'({type(value).__name__}) — quote it: "{value}"'
        )

    def prose(value: object, where: str, *, lines: int = 1) -> str:
        """Bounded prose: one line by default, each line under
        MAX_PROSE_LEN; `lines` admits that many (a message to the user)."""
        text = require_str(value, where)
        held = text.splitlines()
        if lines == 1 and len(held) > 1:
            raise err(f"{where} must be a single line")
        if len(held) > lines:
            raise err(f"{where} has {len(held)} lines (max {lines})")
        for line in held:
            if len(line) > MAX_PROSE_LEN:
                raise err(
                    f"{where}{' has a line that' if lines > 1 else ''} is "
                    f"{len(line)} characters (max {MAX_PROSE_LEN})"
                )
        return text

    def opt_prose(value: object, where: str) -> str | None:
        return None if value is None else prose(value, where)

    def name_check(name: object, where: str) -> None:
        if not isinstance(name, str):
            raise err(f"{where} must be a string (got {name!r})")
        try:
            # The macro rule verbatim (wording included), translated to
            # this spec's error class at the one seam.
            _model_check_name(name, where)
        except MacroError as e:
            raise err(str(e)) from e

    return require_str, prose, opt_prose, name_check
