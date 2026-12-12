"""Extract supplier links from authored fields and normalize marketplace URLs."""

import re
from html.parser import HTMLParser
from urllib.parse import SplitResult, parse_qs, urlencode, urlsplit

from hardware.documents import BuildError
from hardware.documents.common import HTML_LANG, loc


def _split_url(url: str, where: str = "supplier link") -> SplitResult:
    try:
        parsed = urlsplit(url)
        if parsed.scheme in {"http", "https"} and (
            not parsed.hostname or any(c.isspace() for c in parsed.netloc)
        ):
            raise ValueError("missing or invalid host")
        # urlsplit defers port validation until the attribute is read.
        _ = parsed.port
        return parsed
    except ValueError as exc:
        raise BuildError(f"{where}: invalid URL {url!r} ({exc})") from exc


def clean_supplier_url(url: str) -> str:
    """Clean supplier links at render time without rewriting vendor JSON.

    AliExpress item links keep only the scheme, host and product path.
    Taobao/Tmall links retain ``id`` and ``skuId``. Other URLs pass through.
    """
    return _clean_http_url(url) or url


def _clean_http_url(url: str, where: str = "supplier link") -> str | None:
    parts = _split_url(url, where)
    platform = _platform(parts)
    if platform is None:
        return None
    if platform == "aliexpress" and re.fullmatch(r"/item/[0-9]+\.html", parts.path):
        return parts._replace(query="", fragment="").geturl()
    if platform != "taobao":
        return url
    params = parse_qs(parts.query)
    if "id" not in params:
        return url
    kept: dict[str, list[str]] = {
        key: params[key] for key in ("id", "skuId") if key in params
    }
    return parts._replace(query=urlencode(kept, doseq=True)).geturl()


def platform_for(url: str, *, where: str = "supplier link") -> str | None:
    return _platform(_split_url(url, where))


def _platform(parsed: SplitResult) -> str | None:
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


def extract_urls(
    value: object, lang: str | None = None, *, where: str = "supplier link"
) -> list[str]:
    """Read structured, inline and bare links in one language or all translations."""
    found: dict[str, None] = {}

    def add(url: str) -> None:
        if cleaned := _clean_http_url(url, where):
            found[cleaned] = None

    def walk(item: object) -> None:
        if isinstance(item, dict):
            if lang is not None and item and item.keys() <= HTML_LANG.keys():
                walk(loc(item, lang))
            else:
                for child in item.values():
                    walk(child)
        elif isinstance(item, list):
            for child in item:
                walk(child)
        elif isinstance(item, str):
            text = item.strip()
            # Plain product names and quantities need no HTML or URL parsing.
            if "://" not in text and "<" not in text and "&" not in text:
                return
            if re.fullmatch(r"https?://[^\s<>]+", text, re.IGNORECASE):
                add(text)
                return
            parser = _Links()
            try:
                parser.feed(text)
                parser.close()
            except AssertionError as exc:
                raise BuildError(f"{where}: invalid inline HTML ({exc})") from exc
            for url in parser.urls:
                add(url)
            for url in re.findall(
                r"https?://[^\s<>\"'，。；！？]+", " ".join(parser.text), re.IGNORECASE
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
