"""Fields used to render authored vendor rows and optional tools."""

from collections.abc import Mapping
from typing import Final, Literal, NotRequired, Required, TypedDict

from hardware.documents.common import LocalizedText

SUPPLIERS_PER_ROW = 3
DITTO: Final = "Ditto"


class GuidePart(TypedDict):
    part_number: str
    description: LocalizedText
    qty: int | str


class GuideSetting(TypedDict):
    label: LocalizedText
    value: LocalizedText


class GuideStep(TypedDict):
    title: LocalizedText
    text: LocalizedText
    settings: NotRequired[list[GuideSetting]]


class GuideDetails(TypedDict):
    label: LocalizedText
    title: LocalizedText
    heading: LocalizedText
    instructions: NotRequired[LocalizedText]
    parts: NotRequired[list[GuidePart]]
    steps: NotRequired[list[GuideStep]]


class _Offer(TypedDict, total=False):
    product: LocalizedText
    spec: LocalizedText


class Supplier(_Offer, total=False):
    name: LocalizedText
    url: str
    details: GuideDetails


class Accessory(_Offer):
    """An accessory always renders as a named link in the note."""

    name: LocalizedText
    url: str


type SupplierSlot = Supplier | Literal["Ditto"] | None


class VendorEntry(TypedDict, total=False):
    part_id: Required[str]
    ref: LocalizedText
    note: LocalizedText
    inquiry: LocalizedText
    suppliers: list[SupplierSlot] | Literal["Ditto"]
    accessories: list[Accessory]


class OptionalTool(TypedDict):
    name: LocalizedText
    purpose: LocalizedText
    spec: NotRequired[LocalizedText]
    sources: NotRequired[Mapping[str, list[Supplier]]]
