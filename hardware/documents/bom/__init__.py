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
