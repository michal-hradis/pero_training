"""Reading of PAGE XML annotations (any PAGE schema version; namespaces are ignored).

Only what line preparation needs is read: page image name and size, text lines in reading order with
their baseline, polygon, heights (PERO's ``custom="heights_v2:[up,down]"``), transcription and optional
word and glyph geometry (``TextLine/Word/Glyph``). Problems that make a line unusable are reported per
line, not raised for the page.
"""

from __future__ import annotations

import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


class PageXmlError(ValueError):
    """The file is not a readable PAGE XML document."""


@dataclass(frozen=True, slots=True)
class GlyphAnnotation:
    """A PAGE ``Glyph`` of a word in document order; incomplete glyphs are kept, as words are."""

    glyph_id: str
    polygon: np.ndarray | None  # [N, 2] page points; None if missing or malformed
    text: str | None  # None if the glyph has no TextEquiv; may be several code points


@dataclass(frozen=True, slots=True)
class WordAnnotation:
    """A PAGE ``Word`` in document order; incomplete words are kept so that the order stays complete."""

    word_id: str
    polygon: np.ndarray | None  # [N, 2] page points; None if missing or malformed
    text: str | None  # None if the word has no TextEquiv
    glyphs: tuple[GlyphAnnotation, ...] = ()


@dataclass(frozen=True, slots=True)
class LineAnnotation:
    line_id: str
    region_id: str
    reading_order: int  # index of the line in the page's reading order
    baseline: np.ndarray | None  # [N, 2] page points, None if missing or invalid
    polygon: np.ndarray | None
    heights: tuple[float, float] | None  # distances above and below the baseline (page pixels)
    text: str | None  # None if the line has no TextEquiv
    words: tuple[WordAnnotation, ...] = ()


@dataclass(frozen=True, slots=True)
class PageAnnotation:
    image_filename: str
    width: int
    height: int
    lines: tuple[LineAnnotation, ...] = field(default_factory=tuple)


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _children(element: ET.Element, name: str) -> list[ET.Element]:
    return [child for child in element if _local(child.tag) == name]


def _child(element: ET.Element, name: str) -> ET.Element | None:
    children = _children(element, name)
    return children[0] if children else None


def _points(element: ET.Element | None) -> np.ndarray | None:
    """``points="x,y x,y ..."`` as ``[N, 2]`` floats; None if missing or malformed."""
    if element is None:
        return None
    raw = element.get("points")
    if raw is None:  # PAGE 2010 used <Point x= y=/> children
        values = [(p.get("x"), p.get("y")) for p in _children(element, "Point")]
        raw = " ".join(f"{x},{y}" for x, y in values if x is not None and y is not None)
    try:
        points = np.array([[float(v) for v in pair.split(",")] for pair in raw.split()], dtype=np.float64)
    except ValueError:
        return None
    if points.ndim != 2 or points.shape[1] != 2 or len(points) == 0 or not np.isfinite(points).all():
        return None
    return points


def _text(element: ET.Element) -> str | None:
    """Text of the first ``TextEquiv/Unicode`` child (the empty string if it is empty)."""
    equiv = _child(element, "TextEquiv")
    if equiv is None:
        return None
    unicode = _child(equiv, "Unicode")
    if unicode is None:
        return None
    return unicode.text or ""


_HEIGHTS_V2 = re.compile(r"heights_v2:\s*(\[[^\]]*\])")


def _heights(custom: str | None) -> tuple[float, float] | None:
    if not custom:
        return None
    match = _HEIGHTS_V2.search(custom)
    if match is None:
        return None
    try:
        values = json.loads(match.group(1))
    except json.JSONDecodeError:
        return None
    if len(values) != 2 or not all(isinstance(v, int | float) and v > 0 for v in values):
        return None
    return float(values[0]), float(values[1])


_REGION_REFS = {"RegionRef", "RegionRefIndexed"}
_ORDERED_GROUPS = {"OrderedGroup", "OrderedGroupIndexed"}
_UNORDERED_GROUPS = {"UnorderedGroup", "UnorderedGroupIndexed"}


def _index(element: ET.Element) -> int:
    value = element.get("index", "")
    return int(value) if value.lstrip("-").isdigit() else 2**31


def _visit_group(group: ET.Element, out: list[str]) -> None:
    """Append region IDs of a reading-order group depth-first. Indices order the members of an ordered
    group locally; unordered groups keep document order. A group may itself reference a region (e.g. a
    table), which then precedes its members."""
    if group.get("regionRef"):
        out.append(group.get("regionRef", ""))
    members = [c for c in group if _local(c.tag) in _REGION_REFS | _ORDERED_GROUPS | _UNORDERED_GROUPS]
    if _local(group.tag) in _ORDERED_GROUPS:
        members.sort(key=_index)  # stable: members without an index keep document order, at the end
    for member in members:
        if _local(member.tag) in _REGION_REFS:
            if member.get("regionRef"):
                out.append(member.get("regionRef", ""))
        else:
            _visit_group(member, out)


def _region_order(page: ET.Element) -> dict[str, int]:
    """Rank of every region listed in the page's ReadingOrder (first occurrence wins)."""
    order: list[str] = []
    reading_order = _child(page, "ReadingOrder")
    if reading_order is not None:
        for group in reading_order:
            if _local(group.tag) in _ORDERED_GROUPS | _UNORDERED_GROUPS:
                _visit_group(group, order)
    ranks: dict[str, int] = {}
    for region in order:
        ranks.setdefault(region, len(ranks))
    return ranks


def parse_page_xml(source: str | Path | bytes) -> PageAnnotation:
    """Parse a PAGE XML file (path) or document (bytes)."""
    try:
        root = ET.fromstring(source) if isinstance(source, bytes) else ET.parse(source).getroot()
    except (ET.ParseError, OSError) as error:
        raise PageXmlError(f"cannot parse PAGE XML: {error}") from None
    page = next((e for e in root.iter() if _local(e.tag) == "Page"), None)
    if page is None:
        raise PageXmlError("no Page element")
    try:
        width, height = int(page.get("imageWidth", "0")), int(page.get("imageHeight", "0"))
    except ValueError:
        raise PageXmlError("invalid imageWidth/imageHeight") from None

    # Regions in document order (nested regions included once); a ReadingOrder overrides the order of
    # the regions it lists, the others follow in document order.
    regions = [e for e in page.iter() if _local(e.tag) == "TextRegion"]
    explicit = _region_order(page)
    regions.sort(key=lambda r: (0, explicit[r.get("id", "")]) if r.get("id", "") in explicit else (1, 0))

    lines: list[LineAnnotation] = []
    for region in regions:
        for line in _children(region, "TextLine"):
            words = [
                WordAnnotation(
                    word.get("id", ""),
                    _points(_child(word, "Coords")),
                    _text(word),
                    tuple(
                        GlyphAnnotation(glyph.get("id", ""), _points(_child(glyph, "Coords")), _text(glyph))
                        for glyph in _children(word, "Glyph")
                    ),
                )
                for word in _children(line, "Word")
            ]
            lines.append(
                LineAnnotation(
                    line_id=line.get("id", ""),
                    region_id=region.get("id", ""),
                    reading_order=len(lines),
                    baseline=_points(_child(line, "Baseline")),
                    polygon=_points(_child(line, "Coords")),
                    heights=_heights(line.get("custom")),
                    text=_text(line),
                    words=tuple(words),
                )
            )
    return PageAnnotation(page.get("imageFilename", ""), width, height, tuple(lines))
