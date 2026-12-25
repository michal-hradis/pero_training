# Data contracts

The types in `pero_training/contracts.py` are shared by data preparation, storage, models, training,
evaluation and export. This document defines their meaning; the code validates what can be validated
cheaply (shapes, dtypes, ranges, ordering) and raises `ContractError` otherwise.

## Coordinate frames

All horizontal positions are floats in pixels, `x` growing to the right. Four frames are used:

| Frame | Origin and unit | Produced by |
|---|---|---|
| **page** | pixels of the original page image | PAGE XML |
| **crop** | pixels of the stored, rectified line crop | the line cropper (#5) |
| **input** | pixels of the resized model input of one sample, padded to the batch width | preprocessing (#18), window builder (#10) |
| **token** | index `t` of a visual token | backbone / encoder |

- crop → page: through `CropGeometry.transform`, whose layout is defined by the cropper named in
  `CropGeometry.cropper` (name and version). Curved lines need the cropper's own mapping; a straight-line
  formula is not valid for them. For `curved-arc@1`,
  `CurvedLineTransform.from_params(geometry.transform)` rebuilds the mapping (`crop_to_page`,
  `page_to_crop`).
- crop → input: per `SourceSlice` of the sample: `x_input = input_start + scale * (x_crop - crop_start)`,
  where `scale` is the *horizontal* scale of the slice: for a crop resized to a whole number of columns,
  `resized width / crop width`. It is close to `input height / crop height` but not equal, because
  widths are rounded to whole columns.
- token → input: `VisualSequence`: token `t` is centred at `x_input = offset + t * stride`, the same for
  every sample of a batch. `VisualSequence.token_range(x_start, x_end)` gives the tokens whose centres lie
  in an input interval.

Positions in stored records (alignments) are always in the **crop** frame, so they stay valid when
preprocessing changes.

## Images

Stored line crops are `uint8` arrays `[height, width, 3]` in **BGR** order (OpenCV order; PERO OCR also feeds
BGR to its networks). The channel order and value range of *network input* are preprocessing settings
(`preprocessing.channel_order`), recorded with every model.

## Text and offsets

- `LineRecord.text` is the original transcription, unchanged: no normalization, stripping or case change.
- Text offsets are Python `str` indices: Unicode **code point** offsets into this raw text, half-open
  `[start, end)`.
- Normalization (NFC by default) and tokenization happen later and must keep a mapping back to raw offsets
  (#4). Substrings for cropped windows are selected on raw text and tokenized afterwards, never by slicing
  token IDs.
- Supported reading order: left to right within a line. Right-to-left and mixed-direction lines are stored
  losslessly but alignment and window cropping do not support them yet.

## Line records

`LineRecord` is one line crop with:

- `line_id` (required, stable across re-preparation), `document_id`, `page_id`, `page_number` (position
  of the page in its document), `region_id` (text region of the line, unique within its page),
  `reading_order` (index of the line in its page), `source` (dataset name used for sampling weights and
  per-source metrics), `split` (assigned per document, see below);
- `geometry`: `CropGeometry` or `None` for imported pre-cropped lines;
- `margins` `(rows, columns)`: the image may extend the line crop by this many rows above and below and
  columns at both ends, as context for geometric augmentation. The line crop itself (the *plain* crop) is
  the centre of the image, `plain_image()`; `plain_width`/`plain_height` give its size. Crop x positions
  (alignments, slices) refer to the plain crop;
- `alignment`: `Alignment` or `None` (never attempted).

Splits are assigned per document/page before lines are sampled, so that lines of one page never end up in
different splits.

## Alignments

An `Alignment` maps ranges of the raw text to horizontal extents in the crop frame:

- `source`: `ctc` (forced alignment: approximate positions, not glyph boxes), `page_glyph`, `page_word`
  (geometry from PAGE XML) or `synthetic` (exact ink extents from `pero_training.testing`, which renders
  every unit separately so that its span is tight around its ink and neighbouring spans never share
  ink). Sources are never mixed silently.
- `status`: `aligned` (spans cover the whole text), `partial` (uncovered text ranges are unreliable) or
  `failed` (attempted and rejected; no spans).
- `spans`: `AlignedSpan(text_start, text_end, x_start, x_end, confidence)`, ordered by text, not
  overlapping in text and monotonic in `x`. A span may cover several code points (a base character with
  combining marks, a ligature, a word). Ranges whose boundary cannot be determined reliably are kept as one
  span or left uncovered; they are never split by guessing.
- `provenance`: model identifier and aligner version.

Window cropping (#10) uses only spans that lie completely inside a window (`Alignment.spans_within`);
`Alignment.text_within` gives the raw-text range they show, or None if that text has gaps (gaps of
whitespace are accepted when the raw text is passed). CTC
alignments are computed offline ([alignment](../alignment.md)).
Lines without a usable alignment remain valid for full-line training.

## Samples: slices, context and padding

A training or inference sample is described by a `SamplePlacement`:

- `slices`: one or more `SourceSlice`s, ordered left to right and not overlapping. Each slice names its
  source `line_id`, the crop interval `[crop_start, crop_end)` and raw-text interval
  `[text_start, text_end)` it shows, where `crop_start` lands in the input (`input_start`), its `scale`,
  and the source line's full width and text length, so `starts_line`/`ends_line` tell whether the slice
  is cut at its beginning or end.
  - An ordinary sample is one whole line: `SamplePlacement.whole_line(...)`.
  - A serialized window (#10) has several slices, possibly partial at the window edges. The text range of
    a partial slice must come from a reliable alignment; selecting it, the separators between lines, and
    the edge policy belong to #10, not to this contract.
- `context_width`: input columns `[0, context_width)` are **model input**: the slices plus the margins
  and gaps around them. Columns at or beyond `context_width` are **batch padding**, which is always on the
  right.

Two different extents follow from this, and they must not be confused:

| Extent | Meaning | Used for |
|---|---|---|
| **context** `[0, context_width)` | what the model sees, margins and gaps included | attention masks, CTC input lengths, `VisualSequence.lengths` |
| **content** (the slices) | where text actually is | alignment, positions, window text selection |

Margins are deliberate context, not padding: PERO, for example, adds 32 px on each side of a line, and its
CTC networks output frames (blanks) for them. Because padding is only on the right, valid visual tokens
always form a prefix, and the standard prefix-length conventions of PyTorch CTC and attention apply.

Example: a line with 32 px left margin, 32 px of content and 32 px right margin, in a batch padded to
128 px, at stride 4 with token `t` centred at `2 + 4t`: tokens 0–23 are context (`lengths = 24`), tokens
24–31 padding, and tokens 8–15 cover the line content.

## Batches

- `LineBatch`: `images` `[B, 3, H, W]`, `uint8` as loaded and float in [0, 1] as model input
  (`pero_training.augment.model_input` converts them on the device); per sample a `SamplePlacement`, a
  `sample_id` (the line ID for single lines) and the target `text` before tokenization (empty at
  inference); `seed` for random processing on the device (set by the collator). `context_mask()` and
  `content_mask()` give `[B, W]` masks of the two extents above.
- `TargetBatch`: token `ids` `[B, L]` int64, `lengths` `[B]` int64 and `pad_id`. Positions at or beyond
  `lengths[i]` are padding and ignored by losses. Special token IDs (CTC blank, BOS, EOS, PAD) are defined
  by the tokenizer, never by the data.

Length tensors must be int64 `[B]`. Their range (`0 ≤ length ≤ size`) is checked for CPU tensors only, so
validation never forces a GPU synchronization inside a forward pass; build them on the CPU in the data
pipeline.

## Visual sequences

Backbones and sequence encoders return a `VisualSequence`: `features` `[B, T, D]`, `lengths` `[B]`,
`stride` and `offset`. `lengths` counts **context** tokens: tokens whose centre lies inside
`[0, context_width)`, as defined by `tokens_within(context_widths, stride, offset)`. `padding_mask()`
returns `[B, T]`, True on padding, which is the convention of PyTorch attention masks. Objective heads
(CTC, autoregressive decoder, position heads) consume this type, so backbones and heads combine freely.
Where text lies in the sequence is found by mapping slice input intervals with `token_range`.

## Inference results

All model families return `InferenceResult(line_id, text, confidence, spans)`. `spans` are optional
`TokenSpan`s: ranges of the *predicted* text with an optional extent in the crop frame and confidence.
