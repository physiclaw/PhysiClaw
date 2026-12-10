"""Extract supplier links from authored fields and normalize marketplace URLs."""

import re
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlencode, urlparse, urlsplit, urlunparse

from hardware.documents.common import loc


def clean_supplier_url(url: str) -> str:
    """Clean supplier links at render time without rewriting vendor JSON.

    AliExpress item links keep only the scheme, host and product path.
    Taobao/Tmall links retain ``id`` and ``skuId``. Other URLs pass through.
    """
    parts = urlparse(url)
    host = parts.hostname or ""
    if (
        host in ("aliexpress.us", "aliexpress.com")
        or host.endswith((".aliexpress.us", ".aliexpress.com"))
    ) and re.fullmatch(r"/item/[0-9]+\.html", parts.path):
        return urlunparse(parts._replace(query="", fragment=""))
    if not host.endswith(("taobao.com", "tmall.com")):
        return url
    params = parse_qs(parts.query)
    if "id" not in params:
        return url
    kept: dict[str, list[str]] = {
        key: params[key] for key in ("id", "skuId") if key in params
    }
    return urlunparse(parts._replace(query=urlencode(kept, doseq=True)))


def platform_for(url: str) -> str | None:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return None
    host = parsed.hostname
    for platform, domains in (
        ("taobao", ("taobao.com", "tmall.com")),
        ("aliexpress", ("aliexpress.com", "aliexpress.us")),
    ):
        if any(host == domain or host.endswith("." + domain) for domain in domains):
            return platform
    return "other"


class _Links(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.urls: list[str] = []
        self.text: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.urls.extend(
            value for key, value in attrs if key in {"href", "src"} and value
        )

    def handle_data(self, data: str) -> None:
        self.text.append(data)


def extract_urls(value: object, lang: str) -> list[str]:
    """Read structured URLs, inline HTML and bare links in localized source data."""
    found: dict[str, None] = {}

    def add(url: str) -> None:
        if platform_for(url) is not None:
            found[clean_supplier_url(url)] = None

    def walk(item: object) -> None:
        if isinstance(item, dict):
            if item and set(item) <= {"en", "zh"}:
                walk(loc(item, lang))
            else:
                for child in item.values():
                    walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)
        elif isinstance(item, str):
            text = item.strip()
            if text.startswith(("https://", "http://")) and not re.search(
                r"[\s<>]", text
            ):
                add(text)
                return
            parser = _Links()
            parser.feed(text)
            for url in parser.urls:
                add(url)
            for url in re.findall(
                r"https?://[^\s<>\"'，。；！？]+", " ".join(parser.text)
            ):
                url = url.rstrip(".,;!?")
                for opening, closing in (("(", ")"), ("[", "]"), ("{", "}")):
                    while url.endswith(closing) and url.count(closing) > url.count(
                        opening
                    ):
                        url = url[:-1]
                add(url)

    walk(value)
    return list(found)
