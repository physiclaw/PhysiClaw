"""Manual page fields used by pagination and rendering."""

from typing import Literal, NotRequired, Required, TypedDict, cast

from hardware.documents.bom import PurchasingRow
from hardware.documents.common import LocalizedText


class Figure(TypedDict):
    src: str
    alt: NotRequired[str]
    style: NotRequired[str]


class Note(TypedDict):
    classes: str
    h3: LocalizedText
    body: LocalizedText
    style: NotRequired[str]
    h3Style: NotRequired[str]
    icon: NotRequired[str]


class Label(TypedDict):
    style: str
    text: LocalizedText


class OverlayRow(TypedDict):
    component: LocalizedText
    spec: LocalizedText
    qty: str


class OverlayBOM(TypedDict):
    label: LocalizedText
    rows: list[OverlayRow]
    style: NotRequired[str]


class PageHead(TypedDict, total=False):
    title: LocalizedText
    small: str


class IntroLink(TypedDict):
    logo: Literal["github", "crab"]
    word: LocalizedText
    url: str


class HardwareEntry(TypedDict):
    h3: LocalizedText
    body: LocalizedText
    ref: NotRequired[LocalizedText]
    src: NotRequired[str]
    iconLabel: NotRequired[str]


class PrintSpec(TypedDict):
    k: LocalizedText
    v: LocalizedText


class ContentsRow(TypedDict):
    page: str
    label: LocalizedText
    _pgno: NotRequired[int]


class Page(TypedDict, total=False):
    """Fields are present according to the layout checked by validate_page."""

    type: Required[str]
    page: Required[str]
    _pageno: int
    head: PageHead | None
    render: Figure
    title: LocalizedText
    tag: LocalizedText
    notes: list[Note]
    links: list[IntroLink]
    entries: list[HardwareEntry]
    notesBefore: list[Note]
    specs: list[PrintSpec]
    notesAfter: list[Note]
    secnum: LocalizedText
    h1: LocalizedText
    lede: LocalizedText
    figures: list[Figure]
    main: Figure
    inset: Figure | None
    variant: Literal["hero"]
    gridStyle: str
    notesInside: bool
    labels: list[Label]
    bom: OverlayBOM
    stamp: LocalizedText
    h2: LocalizedText
    quote: LocalizedText
    brand: LocalizedText
    sub: LocalizedText
    rows: list[ContentsRow] | list[PurchasingRow]


def contents_rows(page: Page) -> list[ContentsRow]:
    """validate_page checks the row schema according to the page layout."""
    assert page["type"] == "toc"
    return cast(list[ContentsRow], page["rows"])


def purchasing_rows(page: Page) -> list[PurchasingRow]:
    """BOM pages receive their rows from the shared purchasing list."""
    assert page["type"] == "bom"
    return cast(list[PurchasingRow], page.get("rows", []))
