"""Synthetic page images with PAGE XML, for tests of line preparation.

Lines are rendered with :func:`~pero_training.testing.synthetic.render_line` and bent onto circular-arc
baselines with exact geometry: line column ``u`` lies at arc length ``u`` along the baseline and line row
``v`` on the baseline normal at distance ``v - baseline_row``. The inverse is analytic, independent of
the cropper under test, so a correct rectification reproduces the rendered line. The PAGE XML gives each
line's baseline, heights (``heights_v2``), polygon, transcription and, optionally, word polygons and
glyph polygons (one ``Glyph`` per rendered unit, i.e. a character with its combining marks, whose box
spans the unit's exact ink columns).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import cv2
import numpy as np

from pero_training.contracts import LineRecord
from pero_training.testing.synthetic import load_font, render_line

PAGE_NAMESPACE = "http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15"


@dataclass(frozen=True, slots=True)
class SyntheticLine:
    line_id: str
    record: LineRecord  # the flat rendered line (ground truth)
    baseline_row: int  # row of the baseline in the rendered line
    origin: tuple[float, float]  # page point of the baseline at the line's middle column
    radius: float | None  # baseline curvature radius (centre below the line); None = straight
    ascent: int
    descent: int

    def line_to_page(self, points: np.ndarray) -> np.ndarray:
        """Map ``[N, 2]`` rendered-line points ``(u, v)`` to page points."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        arc = points[:, 0] - self.record.width / 2
        below = points[:, 1] - self.baseline_row
        ox, oy = self.origin
        if self.radius is None:
            return np.column_stack([ox + arc, oy + below])
        angle = arc / self.radius
        distance = self.radius - below
        return np.column_stack([ox + distance * np.sin(angle), oy + self.radius - distance * np.cos(angle)])

    def page_to_line(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        ox, oy = self.origin
        if self.radius is None:
            u, v = points[:, 0] - ox, points[:, 1] - oy
        else:
            dx, dy = points[:, 0] - ox, points[:, 1] - (oy + self.radius)
            u = self.radius * np.arctan2(dx, -dy)
            v = self.radius - np.hypot(dx, dy)
        return np.column_stack([u + self.record.width / 2, v + self.baseline_row])


def _points(points: np.ndarray) -> str:
    return " ".join(f"{round(float(x), 1)},{round(float(y), 1)}" for x, y in points)


def _box(line: SyntheticLine, left: float, right: float) -> str:
    """PAGE points of the page quadrilateral of line columns ``[left, right]`` from ascent to descent."""
    upper, lower = line.baseline_row - line.ascent, line.baseline_row + line.descent
    corners = [[left, upper], [right, upper], [right, lower], [left, lower]]
    return _points(line.line_to_page(np.array(corners)))


def render_page(
    texts: list[str],
    width: int = 900,
    line_spacing: int = 70,
    radius: float | None = None,
    font_size: int = 28,
    line_height: int = 40,
    margin: int = 40,
    font_path: str | None = None,
) -> tuple[np.ndarray, list[SyntheticLine]]:
    """A white BGR page with one line per text; baselines are arcs of ``radius`` px with the centre below
    the line (None = straight)."""
    if radius is not None and radius <= 0:
        raise ValueError("radius must be positive (centre below the line) or None")
    height = margin * 2 + line_spacing * len(texts)
    page = np.full((height, width, 3), 255, dtype=np.uint8)
    ascent, descent = load_font(font_size, font_path).getmetrics()
    lines = []
    for index, text in enumerate(texts):
        record = render_line(
            text, f"l{index + 1:03d}", height=line_height, font_size=font_size, font_path=font_path
        )
        if margin + record.width > width:
            raise ValueError(f"line {text!r} does not fit the page width")
        line = SyntheticLine(
            line_id=record.line_id,
            record=record,
            baseline_row=(line_height - (ascent + descent)) // 2 + ascent,
            origin=(margin + record.width / 2, margin + line_spacing * (index + 0.6)),
            radius=radius,
            ascent=ascent,
            descent=descent,
        )
        corners = line.line_to_page(
            np.array([[u, v] for u in np.linspace(0, record.width, 9) for v in (0, line_height)])
        )
        x0, y0 = np.floor(corners.min(axis=0)).astype(int) - 2
        x1, y1 = np.ceil(corners.max(axis=0)).astype(int) + 3
        grid_x, grid_y = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
        source = line.page_to_line(np.column_stack([grid_x.ravel(), grid_y.ravel()])).astype(np.float32)
        warped = cv2.remap(
            record.image,
            source[:, 0].reshape(grid_x.shape),
            source[:, 1].reshape(grid_x.shape),
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=(255, 255, 255),
        )
        target = page[y0:y1, x0:x1]
        np.minimum(target, warped, out=target)
        lines.append(line)
    return page, lines


def page_xml(
    image_filename: str,
    page: np.ndarray,
    lines: list[SyntheticLine],
    words: bool = False,
    baseline_points: int = 12,
    glyphs: bool = False,
) -> str:
    """PAGE XML (2019 schema) describing ``lines`` of a page rendered by :func:`render_page`; ``glyphs``
    adds ``Glyph`` elements to the words (and implies ``words``)."""
    words = words or glyphs
    out = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<PcGts xmlns="{PAGE_NAMESPACE}">',
        f'  <Page imageFilename={quoteattr(image_filename)} imageWidth="{page.shape[1]}" '
        f'imageHeight="{page.shape[0]}">',
        '    <TextRegion id="r1">',
        f'      <Coords points="0,0 {page.shape[1] - 1},0 {page.shape[1] - 1},{page.shape[0] - 1} '
        f'0,{page.shape[0] - 1}"/>',
    ]
    for line in lines:
        columns = np.linspace(0, line.record.width - 1, baseline_points)
        baseline = line.line_to_page(np.column_stack([columns, np.full_like(columns, line.baseline_row)]))
        top = line.line_to_page(
            np.column_stack([columns, np.full_like(columns, line.baseline_row - line.ascent)])
        )
        bottom = line.line_to_page(
            np.column_stack([columns, np.full_like(columns, line.baseline_row + line.descent)])
        )
        polygon = np.vstack([top, bottom[::-1]])
        out.append(f'      <TextLine id="{line.line_id}" custom="heights_v2:[{line.ascent},{line.descent}]">')
        out.append(f'        <Coords points="{_points(polygon)}"/>')
        out.append(f'        <Baseline points="{_points(baseline)}"/>')
        if words and line.record.alignment is not None:
            text, spans = line.record.text, line.record.alignment.spans
            start = 0
            for number, token in enumerate(text.split(" ")):
                word_spans = [s for s in spans if start <= s.text_start < start + len(token)]
                start += len(token) + 1
                if not word_spans:
                    continue
                word_id = f"{line.line_id}-w{number}"
                word_box = _box(line, word_spans[0].x_start, word_spans[-1].x_end)
                out.append(f'        <Word id="{word_id}"><Coords points="{word_box}"/>')
                if glyphs:
                    for index, span in enumerate(word_spans):
                        unit = escape(text[span.text_start : span.text_end])
                        glyph_box = _box(line, span.x_start, span.x_end)
                        out.append(f'          <Glyph id="{word_id}-g{index}"><Coords points="{glyph_box}"/>')
                        out.append(f"            <TextEquiv><Unicode>{unit}</Unicode></TextEquiv></Glyph>")
                out.append(f"          <TextEquiv><Unicode>{escape(token)}</Unicode></TextEquiv></Word>")
        out.append(f"        <TextEquiv><Unicode>{escape(line.record.text)}</Unicode></TextEquiv>")
        out.append("      </TextLine>")
    out += ["    </TextRegion>", "  </Page>", "</PcGts>", ""]
    return "\n".join(out)


def write_page(
    directory: Path,
    page_id: str,
    texts: list[str],
    words: bool = False,
    radius: float | None = None,
    glyphs: bool = False,
    font_path: str | None = None,
) -> list[SyntheticLine]:
    """Write ``<page_id>.png`` and ``<page_id>.xml`` into ``directory``; returns the ground truth."""
    page, lines = render_page(texts, radius=radius, font_path=font_path)
    directory.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(directory / f"{page_id}.png"), page)
    (directory / f"{page_id}.xml").write_text(
        page_xml(f"{page_id}.png", page, lines, words, glyphs=glyphs), encoding="utf-8"
    )
    return lines
