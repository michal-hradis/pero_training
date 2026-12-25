"""PAGE glyph alignment (#19): glyph geometry from PAGE XML mapped to rectified crops (straight and curved
lines), correspondence of glyphs to raw-text ranges, incomplete or inconsistent annotations, the choice
between glyph and word sources, storage in datasets and use for window text selection."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from pero_training.config import CropConfig
from pero_training.contracts import AlignedSpan, Alignment, AlignmentSource, AlignmentStatus
from pero_training.data.index import ALIGNMENT_SOURCES
from pero_training.data.lmdb import LineDataset, ShardedLmdbWriter
from pero_training.prepare.cropper import LineCropper, glyph_alignment, page_alignment
from pero_training.prepare.page_xml import GlyphAnnotation, LineAnnotation, WordAnnotation, parse_page_xml
from pero_training.prepare.pipeline import Grouping, SplitSpec, prepare_page_xml, total_stats
from pero_training.prepare.transform import CurvedLineTransform
from pero_training.testing.pages import write_page


@pytest.mark.parametrize("radius", [None, 400.0])
def test_glyphs_map_to_the_crop_of_straight_and_curved_lines(tmp_path: Path, radius: float | None) -> None:
    texts = ["Brno river 1848", "letter, a obec"]
    truth = write_page(tmp_path, "p", texts, glyphs=True, radius=radius)
    page = parse_page_xml(tmp_path / "p.xml")
    image = cv2.imread(str(tmp_path / "p.png"))
    cropper = LineCropper(CropConfig(height=40, vertical_scale=1.0))
    for annotation, expected in zip(page.lines, truth, strict=True):
        assert all(word.glyphs for word in annotation.words)
        cropped = cropper.crop(image, annotation, annotation.text)
        alignment = cropped.alignment
        assert alignment is not None and alignment.source is AlignmentSource.PAGE_GLYPH
        assert cropped.glyphs_complete is True
        text = annotation.text or ""
        # One span per visible unit (spaces between words are not covered: partial).
        units = [s for s in expected.record.alignment.spans if not text[s.text_start : s.text_end].isspace()]  # type: ignore[union-attr]
        assert [(s.text_start, s.text_end) for s in alignment.spans] == [
            (s.text_start, s.text_end) for s in units
        ]
        assert alignment.status is AlignmentStatus.PARTIAL
        # Extents are the rendered units' exact ink columns, scaled to the crop.
        scale = cropped.transform.x_scale
        for span, unit in zip(alignment.spans, units, strict=True):
            assert span.x_start == pytest.approx(unit.x_start * scale, abs=1.0)
            assert span.x_end == pytest.approx(unit.x_end * scale, abs=1.0)
        # The window selection of the shared pipeline works on them (gaps of spaces are allowed).
        first, last = alignment.spans[0], alignment.spans[-1]
        assert alignment.text_within(first.x_start, last.x_end) is None
        assert alignment.text_within(first.x_start, last.x_end, text) == (0, len(text))


def _transform() -> CurvedLineTransform:
    return CurvedLineTransform(np.array([[0.0, 50.0], [200.0, 50.0]]), top=20, height=40, baseline_row=20)


def _box(x0: float, x1: float) -> np.ndarray:
    return np.array([[x0, 30.0], [x1, 30.0], [x1, 60.0], [x0, 60.0]])


def _glyph(text: str | None, x0: float, x1: float, polygon: bool = True) -> GlyphAnnotation:
    return GlyphAnnotation("g", _box(x0, x1) if polygon else None, text)


def _word(text: str | None, glyphs: list[GlyphAnnotation], polygon: bool = True) -> WordAnnotation:
    if glyphs:
        x0 = min(float(g.polygon[:, 0].min()) for g in glyphs if g.polygon is not None)
        x1 = max(float(g.polygon[:, 0].max()) for g in glyphs if g.polygon is not None)
    else:
        x0, x1 = 0.0, 10.0
    return WordAnnotation("w", _box(x0, x1) if polygon else None, text, tuple(glyphs))


def _line(text: str, words: list[WordAnnotation]) -> LineAnnotation:
    return LineAnnotation(
        "l", "r", 0, np.array([[0.0, 50.0], [200.0, 50.0]]), None, (20.0, 10.0), text, tuple(words)
    )


def _spans(alignment: Alignment | None) -> list[tuple[int, int]]:
    assert alignment is not None
    return [(s.text_start, s.text_end) for s in alignment.spans]


def test_glyph_texts_map_to_raw_offsets() -> None:
    # Repeated glyphs each get their own occurrence; a multi-code-point glyph (``ch``) is one span; a
    # word without TextEquiv is spelled by its glyphs.
    words = [
        _word(
            "chocholoušek",
            [_glyph("ch", 0, 9), _glyph("o", 9, 14), _glyph("ch", 14, 23), _glyph("o", 23, 28)]
            + [_glyph(c, 28 + 5 * i, 33 + 5 * i) for i, c in enumerate("loušek")],
        ),
        _word(None, [_glyph("o", 70, 75), _glyph("o", 75, 80)]),
    ]
    text = " chocholoušek oo"
    alignment, complete = glyph_alignment(_line(text, words), text, _transform())
    assert complete and alignment is not None and alignment.source is AlignmentSource.PAGE_GLYPH
    assert _spans(alignment)[:4] == [(1, 3), (3, 4), (4, 6), (6, 7)]
    assert _spans(alignment)[-2:] == [(14, 15), (15, 16)]
    assert alignment.spans[-1].x_start == pytest.approx(75.0)
    # Composed glyph texts match a decomposed transcription (and vice versa); offsets are raw.
    decomposed = "ve\u0301c"
    words = [_word("véc", [_glyph("v", 0, 5), _glyph("é", 5, 10), _glyph("c", 10, 15)])]
    alignment, complete = glyph_alignment(_line(decomposed, words), decomposed, _transform())
    assert complete and _spans(alignment) == [(0, 1), (1, 3), (3, 4)]
    # Glyphs that split a raw group (``e`` and a combining acute for a composed ``é``) are merged.
    composed = "véc"
    words = [
        _word(
            "ve\u0301c", [_glyph("v", 0, 5), _glyph("e", 5, 9), _glyph("\u0301", 6, 10), _glyph("c", 10, 15)]
        )
    ]
    alignment, complete = glyph_alignment(_line(composed, words), composed, _transform())
    assert complete and _spans(alignment) == [(0, 1), (1, 2), (2, 3)]
    assert (alignment.spans[1].x_start, alignment.spans[1].x_end) == pytest.approx((5.0, 10.0))  # type: ignore[union-attr]


def _two_words(
    glyphs_of_second: list[GlyphAnnotation], second_text: str | None = "bar"
) -> list[WordAnnotation]:
    return [
        _word("foo", [_glyph("f", 0, 5), _glyph("o", 5, 10), _glyph("o", 10, 15)]),
        _word(second_text, glyphs_of_second),
    ]


@pytest.mark.parametrize(
    "second",
    [
        [
            _glyph("b", 40, 45),
            _glyph("a", 45, 50, polygon=False),
            _glyph("r", 50, 55),
        ],  # a glyph without polygon
        [_glyph("b", 40, 45), _glyph(None, 45, 50), _glyph("r", 50, 55)],  # a glyph without text
        [_glyph("b", 40, 45), _glyph("r", 50, 55)],  # a glyph is missing
        [_glyph("b", 40, 45), _glyph("e", 45, 50), _glyph("r", 50, 55)],  # glyphs spell another word
        [
            _glyph("b", 40, 45),
            _glyph("a", 45, 50),
            _glyph("r", 50, 55),
            _glyph("s", 55, 60),
        ],  # an extra glyph
        [_glyph("b", 50, 55), _glyph("a", 45, 50), _glyph("r", 40, 45)],  # x order reversed
        [_glyph("b", 40, 45), _glyph("a", 45, 50), _glyph("r", 250, 260)],  # a glyph outside the crop
        [],  # no glyphs
    ],
)
def test_words_with_unusable_glyphs_stay_uncovered(second: list[GlyphAnnotation]) -> None:
    text = "foo bar"
    line = _line(text, _two_words(second))
    alignment, complete = glyph_alignment(line, text, _transform())
    assert not complete and alignment is not None
    assert alignment.status is AlignmentStatus.PARTIAL and _spans(alignment) == [(0, 1), (1, 2), (2, 3)]
    # The words determine a complete word alignment, which is preferred over partial glyphs ...
    chosen, glyphs_complete = page_alignment(line, text, _transform())
    assert chosen is not None and chosen.source is AlignmentSource.PAGE_WORD and glyphs_complete is False
    # ... unless word geometry is missing too; then the partial glyph alignment is kept.
    words = _two_words(second)
    words = [WordAnnotation(w.word_id, None, w.text, w.glyphs) for w in words]
    chosen, glyphs_complete = page_alignment(_line(text, words), text, _transform())
    assert chosen is not None and chosen.source is AlignmentSource.PAGE_GLYPH and glyphs_complete is False


@pytest.mark.parametrize(
    ("text", "second_text"),
    [
        ("foo baz", "bar"),  # the words do not spell the transcription
        ("foo bar baz", "bar"),  # text left over
        ("bar foo", "bar"),  # wrong order
        ("foo bar", None),  # a word without text and with unusable glyphs
    ],
)
def test_glyphs_need_words_that_spell_the_transcription(text: str, second_text: str | None) -> None:
    second = [_glyph("b", 40, 45), _glyph(None, 45, 50), _glyph("r", 50, 55)]
    line = _line(text, _two_words(second, second_text))
    assert glyph_alignment(line, text, _transform()) == (None, False)


def test_lines_without_glyphs_keep_word_alignments() -> None:
    text = "foo bar"
    line = _line(text, [WordAnnotation("a", _box(0, 15), "foo"), WordAnnotation("b", _box(40, 55), "bar")])
    chosen, glyphs_complete = page_alignment(line, text, _transform())
    assert chosen is not None and chosen.source is AlignmentSource.PAGE_WORD and glyphs_complete is None
    assert page_alignment(_line(text, []), text, _transform()) == (None, None)


def test_text_within_accepts_only_whitespace_gaps() -> None:
    spans = (AlignedSpan(0, 3, 0, 10), AlignedSpan(4, 7, 15, 25), AlignedSpan(8, 9, 30, 32))
    alignment = Alignment(AlignmentSource.PAGE_WORD, AlignmentStatus.PARTIAL, spans)
    assert alignment.text_within(0, 25) is None
    assert alignment.text_within(0, 25, "foo bar x") == (0, 7)
    assert alignment.text_within(0, 32, "foo barxx") is None  # 'x' at 7 is uncovered, not whitespace


def test_prepared_datasets_carry_glyph_alignments(tmp_path: Path) -> None:
    pages = tmp_path / "pages"
    write_page(pages, "doc1-p1", ["Brno river 1848", "town list"], glyphs=True, radius=500.0)
    # Corrupt one glyph of the second line: its alignment falls back to the words.
    xml = (pages / "doc1-p1.xml").read_text(encoding="utf-8")
    first_glyph = xml.index('<Glyph id="l002-w0-g1">')
    corrupted = xml[:first_glyph] + xml[first_glyph:].replace(
        "<Unicode>o</Unicode>", "<Unicode>x</Unicode>", 1
    )
    (pages / "doc1-p1.xml").write_text(corrupted, encoding="utf-8")
    writer = ShardedLmdbWriter(tmp_path / "data", "png")
    grouping = Grouping(source="synthetic", document_pattern=None, split=SplitSpec.parse("train=1"))
    summary = prepare_page_xml([str(pages)], writer, CropConfig(), grouping)
    writer.close({"totals": total_stats(writer.unit_stats())})
    assert summary["written"] == 2 and summary["notes"] == {"glyphs_incomplete": 1}
    dataset = LineDataset(tmp_path / "data")
    first, second = dataset[0], dataset[1]
    assert first.alignment is not None and first.alignment.source is AlignmentSource.PAGE_GLYPH
    assert second.alignment is not None and second.alignment.source is AlignmentSource.PAGE_WORD
    codes = [1 + ALIGNMENT_SOURCES.index(s) for s in (AlignmentSource.PAGE_GLYPH, AlignmentSource.PAGE_WORD)]
    assert dataset.index["alignment"].tolist() == codes
    # The stored spans select window text (here: "river").
    river = first.alignment.spans[4:9]
    assert first.alignment.text_within(river[0].x_start, river[-1].x_end, first.text) == (5, 10)


DEJAVU = "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"


@pytest.mark.skipif(not Path(DEJAVU).exists(), reason="needs DejaVu Sans for Czech glyphs")
def test_composed_glyphs_align_to_a_decomposed_transcription(tmp_path: Path) -> None:
    import unicodedata

    truth = write_page(tmp_path, "p", ["věc Šťastný"], glyphs=True, radius=450.0, font_path=DEJAVU)
    xml = (tmp_path / "p.xml").read_text(encoding="utf-8")
    decomposed = unicodedata.normalize("NFD", "věc Šťastný")
    line_equiv = "<TextEquiv><Unicode>věc Šťastný</Unicode></TextEquiv>\n      </TextLine>"
    assert line_equiv in xml
    xml = xml.replace(
        line_equiv, f"<TextEquiv><Unicode>{decomposed}</Unicode></TextEquiv>\n      </TextLine>"
    )
    (tmp_path / "p.xml").write_text(xml, encoding="utf-8")
    page = parse_page_xml(tmp_path / "p.xml")
    annotation = page.lines[0]
    assert annotation.text == decomposed and len(decomposed) == 15
    cropped = LineCropper(CropConfig(height=40, vertical_scale=1.0)).crop(
        cv2.imread(str(tmp_path / "p.png")), annotation, annotation.text
    )
    alignment = cropped.alignment
    assert alignment is not None and alignment.source is AlignmentSource.PAGE_GLYPH
    # Raw ranges of the decomposed transcription: ě, Š, ť and ý are two code points each.
    assert sum(s.text_end - s.text_start == 2 for s in alignment.spans) == 4
    texts = [decomposed[s.text_start : s.text_end] for s in alignment.spans]
    assert [unicodedata.normalize("NFC", t) for t in texts] == list("věcŠťastný")
    scale = cropped.transform.x_scale
    units = [
        s
        for s in truth[0].record.alignment.spans
        if not truth[0].record.text[s.text_start : s.text_end].isspace()
    ]  # type: ignore[union-attr]
    for span, unit in zip(alignment.spans, units, strict=True):
        assert span.x_start == pytest.approx(unit.x_start * scale, abs=1.0)
