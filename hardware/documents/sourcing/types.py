"""Fields used to render authored vendor rows and optional tools."""

from collections.abc import Mapping
from typing import Literal, NotRequired, Required, TypedDict

from hardware.documents.common import LocalizedText


class GuidePart(TypedDict):
    part_number: str
    description: LocalizedText
    qty: int | str


class GuideStep(TypedDict):
    title: LocalizedText
    text: LocalizedText
    settings: NotRequired[list[Mapping[str, LocalizedText]]]


class GuideDetails(TypedDict):
    label: LocalizedText
    title: LocalizedText
    heading: LocalizedText
    instructions: NotRequired[LocalizedText]
    parts: NotRequired[list[GuidePart]]
    steps: NotRequired[list[GuideStep]]


class Supplier(TypedDict, total=False):
    name: LocalizedText
    product: LocalizedText
    spec: LocalizedText
    url: str
    details: GuideDetails


type SupplierSlot = Supplier | Literal["Ditto"] | None


class VendorEntry(TypedDict, total=False):
    part_id: Required[str]
    ref: LocalizedText
    note: LocalizedText
    inquiry: LocalizedText
    suppliers: list[SupplierSlot] | Literal["Ditto"]
    accessories: list[Supplier]


class OptionalTool(TypedDict):
    name: LocalizedText
    purpose: LocalizedText
    spec: NotRequired[LocalizedText]
    sources: NotRequired[Mapping[str, list[Supplier]]]
