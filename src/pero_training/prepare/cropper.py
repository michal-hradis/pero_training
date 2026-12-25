"""Cropping of text lines from page images with :class:`CurvedLineTransform`.

Two ways to choose the vertical extent of a crop (``crop.mode``):

* ``line_height`` (default): the crop spans ``vertical_scale`` × the annotated height above and below the
  baseline; the baseline row follows the ratio of the two heights. This is the geometry of PERO OCR's
  line cropper (48 px, scale 1.15 for its current models), so existing PERO models can read the crops;
  pixel-exact parity with PERO's own cropper is verified separately (#9).
* ``ascender``: the baseline is at a fixed row (``baseline_position`` of the height) and the scale is set
  by the height above the baseline, padded by ``top_padding``; robust to unreliable descender heights.

``margin_vertical`` and ``margin_horizontal`` (fractions of ``height``) add margins around the crop for
training-time geometric augmentation; the plain crop in their centre is unchanged.
"""

from __future__ import annotations

import itertools
import unicodedata
from dataclasses import dataclass

import numpy as np

from pero_training.config import CropConfig
from pero_training.contracts import AlignedSpan, Alignment, AlignmentSource, AlignmentStatus
from pero_training.prepare.page_xml import LineAnnotation, WordAnnotation
from pero_training.prepare.transform import TRANSFORM_NAME, TRANSFORM_VERSION, CurvedLineTransform
from pero_training.text.normalization import NormalizationPolicy, NormalizedText

CROPPER_NAME = f"{TRANSFORM_NAME}@{TRANSFORM_VERSION}"
assert CropConfig.model_fields["cropper"].default == CROPPER_NAME, "crop.cropper must name this cropper"


class CropError(ValueError):
    """A line cannot be cropped; ``reason`` is a short machine-readable category for reports."""

    def __init__(self, reason: str, message: str) -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True, slots=True)
class CroppedLine:
    image: np.ndarray  # [crop_height, crop_width, 3] uint8 BGR, margins included
    transform: CurvedLineTransform
    heights: tuple[float, float]
    heights_estimated: bool
    alignment: Alignment | None
    #: None: the line has no glyphs; True: every word has usable glyphs (the alignment is ``page_glyph``);
    #: False: glyphs exist but some or all of them could not be used.
    glyphs_complete: bool | None = None


def _extend(baseline: np.ndarray, length: float) -> np.ndarray:
    """Extend both ends of a baseline along its end segments by ``length`` pixels."""
    if length <= 0:
        return baseline
    start = baseline[0] - baseline[1]
    end = baseline[-1] - baseline[-2]
    start /= max(float(np.linalg.norm(start)), 1e-9)
    end /= max(float(np.linalg.norm(end)), 1e-9)
    return np.vstack([baseline[0] + start * length, baseline, baseline[-1] + end * length])


def estimate_heights(
    baseline: np.ndarray, polygon: np.ndarray, samples: int = 16
) -> tuple[float, float] | None:
    """Median distances from the baseline to the polygon boundary above and below, measured along the
    baseline normals at ``samples`` points; None if the normals do not cross the polygon."""
    if len(polygon) < 3:
        return None
    segment_lengths = np.linalg.norm(np.diff(baseline, axis=0), axis=1)
    cumulative = np.r_[0.0, np.cumsum(segment_lengths)]
    if cumulative[-1] <= 0:
        return None
    positions = np.linspace(0, cumulative[-1], samples + 2)[1:-1]
    edges_start = polygon
    edges_vector = np.roll(polygon, -1, axis=0) - polygon
    ups, downs = [], []
    for position in positions:
        index = min(int(np.searchsorted(cumulative, position, side="right")) - 1, len(baseline) - 2)
        tangent = baseline[index + 1] - baseline[index]
        tangent /= max(float(np.linalg.norm(tangent)), 1e-9)
        point = baseline[index] + tangent * (position - cumulative[index])
        normal = np.array([-tangent[1], tangent[0]])  # points down for left-to-right lines
        # Intersect the line point + t * normal with every polygon edge start + s * vector, 0 <= s <= 1.
        denominator = normal[0] * edges_vector[:, 1] - normal[1] * edges_vector[:, 0]
        valid = np.abs(denominator) > 1e-9
        delta = edges_start - point
        t = np.where(
            valid, (delta[:, 0] * edges_vector[:, 1] - delta[:, 1] * edges_vector[:, 0]), 0
        ) / np.where(valid, denominator, 1)
        s = np.where(valid, (delta[:, 0] * normal[1] - delta[:, 1] * normal[0]), -1) / np.where(
            valid, denominator, 1
        )
        hits = t[valid & (s >= 0) & (s <= 1)]
        above, below = -hits[hits < 0], hits[hits > 0]
        if above.size and below.size:
            ups.append(above.min())
            downs.append(below.min())
    if not ups:
        return None
    return float(np.median(ups)), float(np.median(downs))


class LineCropper:
    def __init__(self, config: CropConfig) -> None:
        self.config = config

    def transform_for(self, baseline: np.ndarray, heights: tuple[float, float]) -> CurvedLineTransform:
        config = self.config
        up, down = heights
        height = config.height
        if config.mode == "line_height":
            top = up * config.vertical_scale
            baseline_row = (height - 1) * up / (up + down)
        else:
            top = up * (1.0 + config.top_padding)
            baseline_row = config.baseline_position * (height - 1)
        baseline = np.round(_extend(baseline, config.horizontal_padding * (up + down)), 3)
        return CurvedLineTransform(
            baseline,
            top=top,
            height=height,
            baseline_row=baseline_row,
            smoothing_sigma=config.smoothing_sigma,
            margin_rows=round(config.margin_vertical * height),
            margin_columns=round(config.margin_horizontal * height),
        )

    def crop(self, image: np.ndarray, line: LineAnnotation, text: str | None = None) -> CroppedLine:
        """Crop ``line`` from a BGR page ``image``. ``text`` (the line transcription) enables alignments
        from PAGE glyph and word geometry when they spell out the text (:func:`page_alignment`)."""
        if line.baseline is None:
            raise CropError("no_baseline", "the line has no valid baseline")
        heights, estimated = line.heights, False
        if heights is None:
            heights = estimate_heights(line.baseline, line.polygon) if line.polygon is not None else None
            estimated = True
        if heights is None:
            raise CropError("no_heights", "the line has neither heights nor a polygon to estimate them from")
        if min(heights) <= 0 or line.baseline.shape[0] < 2:
            raise CropError("bad_geometry", f"invalid line geometry (heights {heights})")
        try:
            transform = self.transform_for(line.baseline, heights)
            crop = transform.crop(image)
        except ValueError as error:
            raise CropError("bad_geometry", str(error)) from None
        if transform.width < self.config.min_width:
            raise CropError("too_narrow", f"crop width {transform.width} < {self.config.min_width}")
        alignment, glyphs_complete = page_alignment(line, text, transform) if text else (None, None)
        return CroppedLine(
            np.ascontiguousarray(crop), transform, heights, estimated, alignment, glyphs_complete
        )


def page_alignment(
    line: LineAnnotation, text: str, transform: CurvedLineTransform
) -> tuple[Alignment | None, bool | None]:
    """The alignment a line's PAGE geometry gives, and whether its glyphs were complete (None: no
    glyphs). Sources are never mixed: a ``page_glyph`` alignment if every word has usable glyphs, else
    a ``page_word`` alignment if the words determine one, else a partial ``page_glyph`` alignment of the
    words whose glyphs are usable, else None."""
    has_glyphs = any(word.glyphs for word in line.words)
    glyphs, complete = glyph_alignment(line, text, transform) if has_glyphs else (None, False)
    if glyphs is not None and complete:
        return glyphs, True
    words = word_alignment(line, text, transform)
    return (words if words is not None else glyphs), (False if has_glyphs else None)


def word_alignment(line: LineAnnotation, text: str, transform: CurvedLineTransform) -> Alignment | None:
    """Alignment of PAGE words to the crop, or None when the words do not determine it unambiguously.

    The words are used only if every word has a polygon and a non-empty text, and the words, in document
    order, cover the transcription exactly: each word starts at the next non-whitespace character and
    only whitespace lies between, before and after them. Their crop x extents must also be monotonic.
    Anything else (missing geometry, extra or missing words, different spelling) gives None; a word is
    never matched to text by searching, which could pick the wrong occurrence of a repeated word.
    """
    if not line.words:
        return None
    spans: list[AlignedSpan] = []
    cursor = 0
    for word in line.words:
        if word.polygon is None or not word.text:
            return None
        while cursor < len(text) and text[cursor].isspace():
            cursor += 1
        if not text.startswith(word.text, cursor):
            return None
        start, cursor = cursor, cursor + len(word.text)
        extent = _crop_extent(word.polygon, transform)
        if extent is None:  # the word lies outside the crop
            return None
        x_start, x_end = extent
        if spans and x_start < spans[-1].x_start:
            return None
        spans.append(AlignedSpan(start, cursor, x_start, x_end))
    if text[cursor:].strip():
        return None
    covered = sum(s.text_end - s.text_start for s in spans)
    status = AlignmentStatus.ALIGNED if covered == len(text) else AlignmentStatus.PARTIAL
    return Alignment(AlignmentSource.PAGE_WORD, status, tuple(spans), provenance="page-xml-words")


def _crop_extent(polygon: np.ndarray, transform: CurvedLineTransform) -> tuple[float, float] | None:
    """The crop x extent of a page polygon, clipped to the crop; None if nothing of it is inside."""
    u = transform.page_to_crop(polygon)[:, 0]
    x_start = round(float(np.clip(u.min(), 0, transform.width)), 3)
    x_end = round(float(np.clip(u.max(), 0, transform.width)), 3)
    return (x_start, x_end) if x_end > x_start else None


class _DecomposedText:
    """``text`` decomposed (NFD) with, for every decomposed code point, the raw-text group it comes from
    (the groups of :class:`NormalizedText`, which start at characters of combining class 0, so that NFD
    of the text is the concatenation of NFD of its groups). Matching in NFD space accepts glyph
    boundaries inside composed characters (glyphs ``e`` and U+0301 for a raw ``é``) and any composition
    of glyph, word and line texts."""

    def __init__(self, raw: str) -> None:
        groups = NormalizedText.from_raw(raw, NormalizationPolicy.NFC).raw_starts
        self.raw_starts = groups
        pieces, owners = [], []
        for group in range(len(groups) - 1):
            piece = unicodedata.normalize("NFD", raw[groups[group] : groups[group + 1]])
            pieces.append(piece)
            owners.extend([group] * len(piece))
        self.text = "".join(pieces)
        self.owners = owners

    def raw_span(self, start: int, end: int) -> tuple[int, int]:
        """Raw range of decomposed ``[start, end)`` (non-empty), expanded to whole groups."""
        return self.raw_starts[self.owners[start]], self.raw_starts[self.owners[end - 1] + 1]


def glyph_alignment(
    line: LineAnnotation, text: str, transform: CurvedLineTransform
) -> tuple[Alignment | None, bool]:
    """Alignment of PAGE glyphs to the crop, and whether every word's glyphs were usable.

    Text correspondence is established without searching, in two levels, on decomposed (NFD) texts
    (PAGE files differ in whether glyph, word and line texts are composed), mapped back to raw offsets:

    * **Words** anchor the glyphs in the transcription as in :func:`word_alignment`: in document order,
      each word (its text, or the concatenation of its glyph texts if it has none) starts at the next
      non-whitespace character. If the words do not spell out the transcription, there is no alignment.
    * **Glyphs** of a word must spell out exactly the word's text in document order, each with a polygon
      that lies at least partly inside the crop, with monotonic x extents. A glyph may be several code
      points (a ligature, a base with combining marks). Glyphs whose raw ranges cannot be separated
      (e.g. glyphs ``e`` and U+0301 for a raw, composed ``é``) are merged into one span. A word whose
      glyphs fail any check leaves its text uncovered (the others are kept: status ``partial``); glyph
      boundaries are never inferred from word widths.

    Whitespace between words is never covered, so a line of several words is ``partial``.
    """
    decomposed = _DecomposedText(text)
    target = decomposed.text
    spans: list[AlignedSpan] = []
    complete = True
    cursor = 0
    for word in line.words:
        word_text = word.text
        if word_text is None and word.glyphs and all(g.text for g in word.glyphs):
            word_text = "".join(g.text for g in word.glyphs if g.text)
        if not word_text:
            return None, False
        word_text = unicodedata.normalize("NFD", word_text)
        while cursor < len(target) and target[cursor].isspace():
            cursor += 1
        if not target.startswith(word_text, cursor):
            return None, False
        start, cursor = cursor, cursor + len(word_text)
        word_spans = _word_glyph_spans(word, word_text, start, decomposed, transform)
        if word_spans is None or (spans and word_spans[0].x_start < spans[-1].x_start):
            complete = False
            continue
        spans.extend(word_spans)
    if target[cursor:].strip() or not spans:
        return None, False
    covered = sum(s.text_end - s.text_start for s in spans)
    status = AlignmentStatus.ALIGNED if covered == len(text) else AlignmentStatus.PARTIAL
    return Alignment(AlignmentSource.PAGE_GLYPH, status, tuple(spans), provenance="page-xml-glyphs"), complete


def _word_glyph_spans(
    word: WordAnnotation,
    word_text: str,
    start: int,
    decomposed: _DecomposedText,
    transform: CurvedLineTransform,
) -> list[AlignedSpan] | None:
    """Spans of a word's glyphs (``word_text``, decomposed, starts at decomposed offset ``start``), or
    None."""
    if not word.glyphs:
        return None
    merged: list[list[float]] = []  # [raw_start, raw_end, x_start, x_end]
    position = 0
    for glyph in word.glyphs:
        if glyph.polygon is None or not glyph.text:
            return None
        glyph_text = unicodedata.normalize("NFD", glyph.text)
        if not word_text.startswith(glyph_text, position):
            return None
        raw_start, raw_end = decomposed.raw_span(start + position, start + position + len(glyph_text))
        position += len(glyph_text)
        extent = _crop_extent(glyph.polygon, transform)
        if extent is None:
            return None
        if merged and raw_start < merged[-1][1]:  # not separable in the raw text
            previous = merged[-1]
            merged[-1] = [
                previous[0],
                max(previous[1], raw_end),
                min(previous[2], extent[0]),
                max(previous[3], extent[1]),
            ]
        else:
            merged.append([raw_start, raw_end, extent[0], extent[1]])
    if position != len(word_text):
        return None
    for previous, current in itertools.pairwise(merged):
        if current[2] < previous[2]:
            return None
    return [AlignedSpan(int(a), int(b), x0, x1) for a, b, x0, x1 in merged]
