"""Shared purchasing BOM data and its loader."""

from collections.abc import Mapping
from typing import NotRequired, TypedDict

from hardware.documents.common import LocalizedText


class PurchasingRow(TypedDict):
    part_id: str
    cls: Mapping[str, str | None]
    component: Mapping[str, str | None]
    spec: LocalizedText
    qty: str
    desc: LocalizedText
    break_before: NotRequired[bool]


def component_key(row: PurchasingRow) -> tuple[str | None, str | None]:
    """Group adjacent specifications the same way in both languages and guides."""
    return row["cls"]["en"], row["component"]["en"]
