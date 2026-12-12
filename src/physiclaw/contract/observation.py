"""Bind a full-screen image to the element listing produced for that view.

Image dimensions are in pixels. Element boxes use normalized phone screen
coordinates and remain valid under proportional resizing. Cropped or rotated views
require a transform this format does not support.
"""

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from hashlib import sha256
from typing import TypedDict
from uuid import uuid4

from physiclaw.common.bbox import parse_box
from physiclaw.common.image import image_dimensions, image_media_type
from physiclaw.common.listing import (
    KINDS,
    LISTING_HEADER,
    DetectionKinds,
    Element,
    ElementKind,
    decode_elements,
    detection_kinds,
)
from physiclaw.common.mcp_blocks import McpBlock
from physiclaw.common.numbers import is_finite_number
from physiclaw.contract.decision import DecisionFrame

OBSERVATION_META = "physiclaw/observation"
COORDINATE_SPACE = "phone_screen_normalized"
IDENTITY_TRANSFORM = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0)


class ViewMetadata(TypedDict):
    id: str
    image_sha256: str
    listing_sha256: str
    detect: list[ElementKind]
    width: int
    height: int
    source: str
    captured_at: None
    observed_after: float | None
    quality_warning: str | None
    coordinate_space: str
    image_to_screen: list[float]


def view_metadata(
    jpeg: bytes,
    listing: str,
    *,
    source: str,
    detect: DetectionKinds = KINDS,
    observed_after: float | None = None,
    quality_warning: str | None = None,
) -> ViewMetadata:
    """Return metadata binding the image bytes and listing text to one observation.

    Dimensions are in image pixels. For camera frames, observed_after is a lower
    bound on host publication time. Sensor capture time remains unknown.
    """
    kinds = detection_kinds(detect)
    if not kinds and listing != LISTING_HEADER:
        raise ValueError("disabled detectors require a header-only listing")
    width, height = image_dimensions(jpeg)
    return {
        "id": uuid4().hex,
        "image_sha256": sha256(jpeg).hexdigest(),
        "listing_sha256": sha256(listing.encode()).hexdigest(),
        "detect": list(kinds),
        "width": width,
        "height": height,
        "source": source,
        "captured_at": None,
        "observed_after": observed_after,
        "quality_warning": quality_warning,
        "coordinate_space": COORDINATE_SPACE,
        "image_to_screen": list(IDENTITY_TRANSFORM),
    }


@dataclass(frozen=True, slots=True)
class Observation:
    """Detected elements, not a claim of complete OCR/icon coverage.

    ``detect`` records the requested element kinds. A selected detector can
    return zero elements or be unavailable.
    Capture time stays unknown when the source does not expose it.
    ``observed_after`` is a conservative Unix-time lower bound on when
    the host camera reader published this frame, not its sensor exposure.
    It includes acquisition and detection latency in subsequent age checks.
    ``quality_warning`` preserves a parseable view while withholding unreliable
    pixels from decision evidence; the human/model notice stays outside the listing.
    """

    frame: DecisionFrame
    elements: tuple[Element, ...]
    source: str
    captured_at: float | None
    observed_after: float | None
    coordinate_space: str
    image_to_screen: tuple[float, ...]
    quality_warning: str | None = None
    detect: tuple[ElementKind, ...] = KINDS

    def __post_init__(self) -> None:
        object.__setattr__(self, "elements", tuple(self.elements))
        object.__setattr__(self, "image_to_screen", tuple(self.image_to_screen))
        object.__setattr__(self, "detect", detection_kinds(self.detect))
        if not isinstance(self.frame, DecisionFrame) or any(
            not isinstance(element, Element) for element in self.elements
        ):
            raise ValueError("observation requires immutable frame and elements")
        if (
            self.coordinate_space != COORDINATE_SPACE
            or self.image_to_screen != IDENTITY_TRANSFORM
            or any(type(value) not in (int, float) for value in self.image_to_screen)
        ):
            raise ValueError("unsupported image-to-screen coordinates")
        if self.source not in {"camera", "screenshot", "debug"}:
            raise ValueError("unknown observation source")
        if self.quality_warning is not None and not isinstance(
            self.quality_warning, str
        ):
            raise ValueError("invalid observation quality warning")
        for timestamp in (self.captured_at, self.observed_after):
            if timestamp is not None and (
                not is_finite_number(timestamp) or timestamp < 0
            ):
                raise ValueError("invalid observation time")
        if len({e.id for e in self.elements}) != len(self.elements):
            raise ValueError("duplicate observation element ID")
        for element in self.elements:
            if element.kind not in self.detect:
                raise ValueError(
                    "observation has an element outside the requested detector selection"
                )
            parse_box(element.bbox)
            if element.conf > 1:
                raise ValueError("invalid detection confidence")

    @property
    def id(self) -> str:
        return self.frame.id

    def element_ref(self, element: Element) -> str:
        return f"{self.id}:{element.id}"

    @property
    def ocr(self) -> tuple[Element, ...]:
        return tuple(e for e in self.elements if e.kind == "text")

    @property
    def icons(self) -> tuple[Element, ...]:
        return tuple(e for e in self.elements if e.kind == "icon")


def read_observation(blocks: Sequence[McpBlock]) -> Observation | None:
    """Return the observation bound to the image, or None when no image or binding is
    present.

    Reject multiple images, missing listing text and mismatches in hashes,
    dimensions or media type. A listing with no detections is valid.
    """
    images = [
        (i, b) for i, b in enumerate(blocks) if "type" in b and b["type"] == "image"
    ]
    if not images:
        return None
    if len(images) != 1:
        raise ValueError("ambiguous observation images")
    index, block = images[0]
    metadata = (block.get("_meta") or {}).get(OBSERVATION_META)
    if metadata is None:
        return None
    if not isinstance(metadata, Mapping):
        raise ValueError("invalid observation metadata")
    raw = base64.b64decode(block["data"], validate=True)
    if sha256(raw).hexdigest() != metadata["image_sha256"]:
        raise ValueError("image/listing capture mismatch")
    following = blocks[index + 1] if index + 1 < len(blocks) else None
    if not following or "type" not in following or following["type"] != "text":
        raise ValueError("observation listing is missing")
    listing = following["text"]
    if sha256(listing.encode()).hexdigest() != metadata["listing_sha256"]:
        raise ValueError("image/listing capture mismatch")
    if image_dimensions(raw) != (metadata["width"], metadata["height"]):
        raise ValueError("observation dimensions do not match the image")
    media_type = image_media_type(raw)
    if media_type is None or block["mime_type"] != media_type:
        raise ValueError("observation media type does not match the image")
    return Observation(
        frame=DecisionFrame(
            id=metadata["id"],
            data=raw,
            media_type=media_type,
            width=metadata["width"],
            height=metadata["height"],
        ),
        elements=tuple(decode_elements(listing)),
        source=metadata["source"],
        captured_at=metadata["captured_at"],
        observed_after=metadata["observed_after"],
        coordinate_space=metadata["coordinate_space"],
        image_to_screen=metadata["image_to_screen"],
        quality_warning=metadata.get("quality_warning"),
        detect=metadata["detect"],
    )
