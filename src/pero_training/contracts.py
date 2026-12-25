"""Shared data contracts between data preparation, models, training, evaluation and export.

The contracts are deliberately small, plain Python/PyTorch types. Their semantics (shapes, coordinate
frames, text offsets) are documented in ``docs/design/contracts.md``; keep the two in sync.

Conventions used throughout:

* Images of line crops are ``uint8`` arrays of shape ``[height, width, 3]`` in **BGR** channel order
  (the order OpenCV reads and PERO OCR feeds its networks).
* Text offsets are Python ``str`` indices, i.e. Unicode code point offsets into the *raw* transcription,
  half-open ``[start, end)``.
* Horizontal positions are floats in pixels of a named coordinate frame (see :class:`SourceSlice` and
  :class:`VisualSequence`); ``x`` grows to the right.
"""

from __future__ import annotations

import enum
import itertools
import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
import torch


class ContractError(ValueError):
    """A value violates a documented data contract."""


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ContractError(message)


# ---------------------------------------------------------------------------------------------------------
# Alignment of transcription text to positions in a line crop.
# ---------------------------------------------------------------------------------------------------------


class AlignmentSource(enum.StrEnum):
    """Where an alignment comes from. Sources differ in reliability and must not be mixed silently."""

    CTC = "ctc"  # forced alignment with a CTC model: approximate positions, not glyph extents
    PAGE_GLYPH = "page_glyph"  # glyph geometry from PAGE XML
    PAGE_WORD = "page_word"  # word geometry from PAGE XML
    SYNTHETIC = "synthetic"  # exact positions known from rendering


class AlignmentStatus(enum.StrEnum):
    ALIGNED = "aligned"  # every character of the raw text is covered by a span
    PARTIAL = "partial"  # some text ranges have no reliable span (they are simply not covered)
    FAILED = "failed"  # alignment was attempted and rejected; no spans


@dataclass(frozen=True, slots=True)
class AlignedSpan:
    """A text range ``[text_start, text_end)`` of the raw transcription and its horizontal extent.

    ``x_start``/``x_end`` are in the crop frame (pixels of the stored line crop). A span may cover several
    code points (combining marks, ligatures, words); ranges that cannot be split reliably must be kept as
    one span instead of being split by guessing.
    """

    text_start: int
    text_end: int
    x_start: float
    x_end: float
    confidence: float | None = None

    def __post_init__(self) -> None:
        _require(
            0 <= self.text_start < self.text_end, f"invalid text range [{self.text_start}, {self.text_end})"
        )
        _require(self.x_start <= self.x_end, f"invalid x range [{self.x_start}, {self.x_end}]")
        if self.confidence is not None:
            _require(0.0 <= self.confidence <= 1.0, f"confidence {self.confidence} outside [0, 1]")


@dataclass(frozen=True, slots=True)
class Alignment:
    """Alignment of a line's raw transcription to its crop.

    Spans are ordered by ``text_start`` and do not overlap in text. For the supported left-to-right reading
    order their x ranges are monotonic as well; this is validated by :meth:`validate_for`.
    """

    source: AlignmentSource
    status: AlignmentStatus
    spans: tuple[AlignedSpan, ...] = ()
    provenance: str = ""  # e.g. model identifier and aligner version

    def __post_init__(self) -> None:
        if self.status is AlignmentStatus.FAILED:
            _require(not self.spans, "a failed alignment must not carry spans")
        else:
            _require(bool(self.spans), f"alignment with status {self.status} needs at least one span")
        for previous, current in zip(self.spans, self.spans[1:], strict=False):
            _require(previous.text_end <= current.text_start, "spans must be ordered and not overlap in text")
            _require(
                previous.x_start <= current.x_start, "span x positions must be monotonic (left-to-right)"
            )

    def validate_for(self, text: str, crop_width: int) -> None:
        """Check that the spans fit the given raw text and crop width and that the status is truthful."""
        for span in self.spans:
            _require(span.text_end <= len(text), f"span text range ends at {span.text_end} > len(text)")
            _require(
                span.x_start >= 0.0 and span.x_end <= crop_width,
                f"span x range [{span.x_start}, {span.x_end}] outside crop width {crop_width}",
            )
        if self.status is AlignmentStatus.ALIGNED:
            covered = sum(span.text_end - span.text_start for span in self.spans)
            _require(covered == len(text), "status 'aligned' requires the spans to cover the whole text")

    def spans_within(self, x_start: float, x_end: float) -> tuple[AlignedSpan, ...]:
        """Spans that lie completely inside the horizontal interval ``[x_start, x_end]``."""
        return tuple(s for s in self.spans if s.x_start >= x_start and s.x_end <= x_end)

    def text_within(self, x_start: float, x_end: float, text: str | None = None) -> tuple[int, int] | None:
        """The raw-text range ``[start, end)`` shown completely by the interval ``[x_start, x_end]``: the
        text of the spans inside it (:meth:`spans_within`). None if no span lies inside, or if the text
        of those spans is not one range without gaps: uncovered text between them has an unknown
        position. With the raw ``text``, gaps of whitespace only are accepted (PAGE word and glyph
        alignments never cover the spaces between words, which lie between the neighbouring spans)."""
        inside = self.spans_within(x_start, x_end)
        if not inside:
            return None
        for previous, current in itertools.pairwise(inside):
            gap = (previous.text_end, current.text_start)
            if gap[0] != gap[1] and (text is None or text[gap[0] : gap[1]].strip() or gap[0] > gap[1]):
                return None
        return inside[0].text_start, inside[-1].text_end


# ---------------------------------------------------------------------------------------------------------
# Line records: one rectified line crop with its transcription and provenance.
# ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CropGeometry:
    """How a line crop was produced from a page.

    ``transform`` holds the cropper-specific parameters that map crop points to page points; its layout is
    defined by ``cropper`` (name and version). Records without page geometry (pre-cropped imports) have
    ``geometry=None``.
    """

    cropper: str
    page_width: int
    page_height: int
    transform: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class LineRecord:
    """A single text line as stored in a dataset.

    ``text`` is the original transcription, kept losslessly (no normalization). Normalization for training
    or evaluation is applied later and must keep an offset mapping back to this text.

    ``margins`` ``(rows, columns)``: the image may extend the line crop by this many rows above and below
    and columns at both ends (context for training-time geometric augmentation). The line crop itself, the
    *plain* crop, is the centre of the image (:meth:`plain_image`); crop x positions (alignments, slices)
    refer to the plain crop.
    """

    line_id: str
    image: np.ndarray
    text: str
    document_id: str | None = None
    page_id: str | None = None
    page_number: int | None = None  # position of the page in its document (0-based)
    region_id: str | None = None  # ID of the text region (block) of the line, unique within the page
    reading_order: int | None = None  # index of the line in the page's reading order
    source: str | None = None  # dataset/source name, used for weighting and per-source metrics
    split: str | None = None  # e.g. "train"/"val"/"test", assigned per document before lines are sampled
    geometry: CropGeometry | None = None
    alignment: Alignment | None = None
    margins: tuple[int, int] = (0, 0)  # (rows above/below, columns at both ends) around the plain crop

    def __post_init__(self) -> None:
        _require(bool(self.line_id), "line_id must not be empty")
        _require(isinstance(self.image, np.ndarray), "image must be a numpy array")
        _require(
            self.image.dtype == np.uint8 and self.image.ndim == 3 and self.image.shape[2] == 3,
            f"line {self.line_id}: image must be uint8 [height, width, 3] BGR, got "
            f"{self.image.dtype} {self.image.shape}",
        )
        _require(self.image.shape[0] > 0 and self.image.shape[1] > 0, f"line {self.line_id}: empty image")
        if self.reading_order is not None:
            _require(self.reading_order >= 0, f"line {self.line_id}: reading_order must be >= 0")
        if self.page_number is not None:
            _require(self.page_number >= 0, f"line {self.line_id}: page_number must be >= 0")
        rows, columns = self.margins
        _require(rows >= 0 and columns >= 0, f"line {self.line_id}: margins must not be negative")
        _require(
            2 * rows < self.height and 2 * columns < self.width,
            f"line {self.line_id}: margins {self.margins} leave no plain crop in a "
            f"{self.height}x{self.width} image",
        )
        if self.alignment is not None:
            self.alignment.validate_for(self.text, self.plain_width)

    @property
    def height(self) -> int:
        """Image height, margins included."""
        return int(self.image.shape[0])

    @property
    def width(self) -> int:
        """Image width, margins included."""
        return int(self.image.shape[1])

    @property
    def plain_height(self) -> int:
        return self.height - 2 * self.margins[0]

    @property
    def plain_width(self) -> int:
        return self.width - 2 * self.margins[1]

    def plain_image(self) -> np.ndarray:
        """The line crop without margins (a view of :attr:`image`)."""
        rows, columns = self.margins
        return self.image[rows : self.height - rows, columns : self.width - columns]


# ---------------------------------------------------------------------------------------------------------
# Model input: placement of source line slices in a sample, and padded batches of samples.
# ---------------------------------------------------------------------------------------------------------

_EPSILON = 1e-6


def check_lengths(lengths: torch.Tensor, size: int, name: str) -> None:
    """Check a ``[B]`` int64 length tensor. Values are range-checked (``0 <= length <= size``) only for CPU
    tensors, so that the check never synchronizes with an accelerator inside a forward pass."""
    _require(lengths.ndim == 1 and lengths.dtype == torch.int64, f"{name} must be an int64 tensor [B]")
    if lengths.device.type == "cpu":
        _require(bool(((lengths >= 0) & (lengths <= size)).all()), f"{name} must lie in [0, {size}]")


@dataclass(frozen=True, slots=True)
class SourceSlice:
    """A horizontal piece of one source line crop, placed in the input frame of a sample.

    The crop interval ``[crop_start, crop_end)`` (crop frame of line ``line_id``) is resized horizontally
    by ``scale`` and placed so that ``crop_start`` lands at input x ``input_start``.
    ``[text_start, text_end)`` is the range of the line's raw text that the slice shows. For a whole line
    both intervals are complete; for a partial slice the text range must come from a reliable alignment
    (#19); choosing it is the job of the window builder (#10), not of this contract.
    """

    line_id: str
    crop_start: float
    crop_end: float
    text_start: int
    text_end: int
    input_start: float
    scale: float
    line_width: int  # width of the whole source crop
    line_text_length: int  # length of the whole raw text of the source line

    def __post_init__(self) -> None:
        _require(bool(self.line_id), "slice line_id must not be empty")
        _require(self.scale > 0, "slice scale must be positive")
        _require(
            0 <= self.crop_start < self.crop_end <= self.line_width,
            f"slice crop range [{self.crop_start}, {self.crop_end}) outside line width {self.line_width}",
        )
        _require(
            0 <= self.text_start <= self.text_end <= self.line_text_length,
            f"slice text range [{self.text_start}, {self.text_end}) outside text length "
            f"{self.line_text_length}",
        )
        _require(self.input_start >= 0, "slice input_start must be >= 0")

    @classmethod
    def whole_line(
        cls, line_id: str, line_width: int, text_length: int, scale: float, input_start: float = 0.0
    ) -> SourceSlice:
        return cls(
            line_id, 0.0, float(line_width), 0, text_length, input_start, scale, line_width, text_length
        )

    @property
    def input_end(self) -> float:
        return self.input_start + self.scale * (self.crop_end - self.crop_start)

    @property
    def starts_line(self) -> bool:
        """The slice begins at the start of its source line (no cut-off beginning)."""
        return self.crop_start == 0 and self.text_start == 0

    @property
    def ends_line(self) -> bool:
        """The slice ends at the end of its source line (no cut-off end)."""
        return self.crop_end == self.line_width and self.text_end == self.line_text_length

    def crop_to_input(self, x_crop: float) -> float:
        return self.input_start + self.scale * (x_crop - self.crop_start)

    def input_to_crop(self, x_input: float) -> float:
        return self.crop_start + (x_input - self.input_start) / self.scale


@dataclass(frozen=True, slots=True)
class SamplePlacement:
    """Layout of one sample in the model-input frame.

    * ``slices``: the source line slices shown, ordered left to right, not overlapping. An ordinary sample
      has one whole-line slice; a serialized window (#10) has several, possibly partial at its edges.
    * ``context_width``: columns ``[0, context_width)`` are **model input**: slices plus the margins and
      gaps around them, which the model sees as context (CTC predicts blanks there). Columns at or beyond
      ``context_width`` are **batch padding**, always on the right, and are masked.

    The line *content* (where text is) is given by the slices; the *context* (what the model may attend to
    and what CTC lengths count) by ``context_width``.
    """

    slices: tuple[SourceSlice, ...]
    context_width: int

    def __post_init__(self) -> None:
        _require(bool(self.slices), "a sample needs at least one slice")
        for previous, current in zip(self.slices, self.slices[1:], strict=False):
            _require(
                previous.input_end <= current.input_start + _EPSILON, "slices must be ordered and not overlap"
            )
        _require(
            self.slices[-1].input_end <= self.context_width + _EPSILON,
            f"slices end at {self.slices[-1].input_end} beyond context width {self.context_width}",
        )

    @classmethod
    def whole_line(
        cls,
        line_id: str,
        line_width: int,
        text_length: int,
        scale: float = 1.0,
        left_margin: int = 0,
        right_margin: int = 0,
    ) -> SamplePlacement:
        """A single whole line with optional context margins (e.g. PERO's 32 px on each side)."""
        line_slice = SourceSlice.whole_line(line_id, line_width, text_length, scale, float(left_margin))
        return cls((line_slice,), math.ceil(line_slice.input_end - _EPSILON) + right_margin)

    def slice_at(self, x_input: float) -> SourceSlice | None:
        """The slice covering input x, or None in margins, gaps and padding."""
        for line_slice in self.slices:
            if line_slice.input_start <= x_input < line_slice.input_end:
                return line_slice
        return None


@dataclass(frozen=True, slots=True)
class LineBatch:
    """A padded batch of preprocessed samples (single lines or serialized windows).

    * ``images``: tensor ``[B, 3, H, W]`` in the preprocessing channel order: ``uint8`` as loaded (it is
      converted to float on the training device, `pero_training.augment.model_input`), float in [0, 1] as
      model input.
    * ``placements``: per-sample :class:`SamplePlacement`.
    * ``sample_ids``: per-sample identifiers (the line ID for single-line samples).
    * ``texts``: per-sample target text before tokenization (empty at inference).
    * ``seed``: seed of random processing of the batch on the device (pixel augmentation), set by the
      collator from the run seed, the sample IDs and the batch position; None if not set.
    """

    images: torch.Tensor
    placements: tuple[SamplePlacement, ...]
    sample_ids: tuple[str, ...]
    texts: tuple[str, ...] = ()
    seed: int | None = None

    def __post_init__(self) -> None:
        _require(self.images.ndim == 4 and self.images.shape[1] == 3, "images must be [B, 3, H, W]")
        _require(
            self.images.dtype == torch.uint8 or self.images.is_floating_point(),
            "images must be uint8 or float",
        )
        batch, width = self.images.shape[0], self.images.shape[3]
        _require(
            len(self.placements) == batch and len(self.sample_ids) == batch,
            "per-sample fields must have B items",
        )
        _require(not self.texts or len(self.texts) == batch, "texts must be empty or have B items")
        for placement in self.placements:
            _require(placement.context_width <= width, "context width exceeds padded batch width")

    @property
    def batch_size(self) -> int:
        return int(self.images.shape[0])

    def pin_memory(self) -> LineBatch:
        """A copy with pinned images (called by DataLoader with ``pin_memory=True``)."""
        return replace(self, images=self.images.pin_memory())

    def context_widths(self) -> torch.Tensor:
        """``[B]`` int64 context widths (on the CPU)."""
        return torch.tensor([p.context_width for p in self.placements], dtype=torch.int64)

    def context_mask(self) -> torch.Tensor:
        """Bool ``[B, W]``, True on model-input columns (False on batch padding)."""
        columns = torch.arange(self.images.shape[3])
        return (columns[None, :] < self.context_widths()[:, None]).to(self.images.device)

    def content_mask(self) -> torch.Tensor:
        """Bool ``[B, W]``, True on columns whose centre lies inside a slice (False on margins, gaps and
        padding)."""
        centres = torch.arange(self.images.shape[3], dtype=torch.float64) + 0.5
        mask = torch.zeros(self.batch_size, self.images.shape[3], dtype=torch.bool)
        for row, placement in enumerate(self.placements):
            for line_slice in placement.slices:
                mask[row] |= (centres >= line_slice.input_start) & (centres < line_slice.input_end)
        return mask.to(self.images.device)


@dataclass(frozen=True, slots=True)
class TargetBatch:
    """Padded token targets for a batch: ``ids`` ``[B, L]`` int64, ``lengths`` ``[B]`` int64.

    Positions ``>= lengths[i]`` hold ``pad_id`` and must be ignored by losses. Special tokens (blank, BOS,
    EOS, PAD) are defined by the tokenizer, never by the data.
    """

    ids: torch.Tensor
    lengths: torch.Tensor
    pad_id: int

    def __post_init__(self) -> None:
        _require(self.ids.ndim == 2 and self.ids.dtype == torch.int64, "ids must be int64 [B, L]")
        _require(self.lengths.shape[0:1] == self.ids.shape[0:1], "lengths must have B items")
        check_lengths(self.lengths, self.ids.shape[1], "target lengths")


# ---------------------------------------------------------------------------------------------------------
# Model internals: visual token sequences produced by backbones / encoders.
# ---------------------------------------------------------------------------------------------------------


def tokens_within(width: torch.Tensor | int, stride: float, offset: float) -> torch.Tensor:
    """Number of tokens ``t >= 0`` whose centre ``offset + t * stride`` lies before ``width``.

    This is the reference definition of :attr:`VisualSequence.lengths` given context widths.
    """
    widths = torch.as_tensor(width, dtype=torch.float64)
    return torch.clamp(torch.ceil((widths - offset) / stride), min=0).to(torch.int64)


@dataclass(frozen=True, slots=True)
class VisualSequence:
    """Output of a backbone or sequence encoder: one feature vector per horizontal position.

    * ``features``: ``[B, T, D]``.
    * Token ``t`` is centred at input-frame x ``offset + t * stride`` (pixels of the padded model input);
      ``stride`` is the horizontal subsampling factor of the network. The mapping is the same for every
      sample of the batch.
    * ``lengths``: ``[B]`` int64, the number of **context** tokens: tokens whose centre lies inside
      ``[0, context_width)`` (see :func:`tokens_within`). Valid tokens therefore always form a prefix and
      padding a suffix. Context tokens include margins and gaps: attention may use them and CTC lengths
      count them. Where text is within the sequence follows from the sample's slices through
      :meth:`token_range`.
    """

    features: torch.Tensor
    lengths: torch.Tensor
    stride: float
    offset: float = 0.0

    def __post_init__(self) -> None:
        _require(self.features.ndim == 3, "features must be [B, T, D]")
        _require(self.lengths.shape[0:1] == self.features.shape[0:1], "lengths must have B items")
        check_lengths(self.lengths, self.features.shape[1], "visual lengths")
        _require(self.stride > 0, "stride must be positive")

    def padding_mask(self) -> torch.Tensor:
        """Bool tensor ``[B, T]``, True on padding tokens (the convention of PyTorch attention masks)."""
        positions = torch.arange(self.features.shape[1], device=self.features.device)
        return positions[None, :] >= self.lengths.to(self.features.device)[:, None]

    def token_to_input_x(self, token: float) -> float:
        return self.offset + token * self.stride

    def token_range(self, x_start: float, x_end: float) -> tuple[int, int]:
        """Tokens ``[first, end)`` whose centres lie inside the input interval ``[x_start, x_end)``."""
        first = max(0, math.ceil((x_start - self.offset) / self.stride - _EPSILON))
        end = max(first, math.ceil((x_end - self.offset) / self.stride - _EPSILON))
        return first, end


# ---------------------------------------------------------------------------------------------------------
# Inference results, shared by all model families.
# ---------------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class TokenSpan:
    """A recognised text range ``[text_start, text_end)`` of the predicted transcript and, when the model
    provides it, its horizontal extent in the crop frame and confidence."""

    text_start: int
    text_end: int
    x_start: float | None = None
    x_end: float | None = None
    confidence: float | None = None


@dataclass(frozen=True, slots=True)
class InferenceResult:
    line_id: str
    text: str
    confidence: float | None = None  # line-level confidence in [0, 1], when available
    spans: Sequence[TokenSpan] = ()
