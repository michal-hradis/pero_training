# Offline alignment

`pero-training data align` aligns the ground-truth transcriptions of an LMDB dataset to their line
crops with a CTC model. It stores, for each line, which horizontal part of the crop shows each piece of
the raw text. Window cropping inside lines (#10) and position targets (#12) use these alignments.
Ordinary whole-line training does not need them.

```bash
pero-training data align DATASET --model MODEL --output ALIGNMENTS [--split train ...] [--resume]
pero-training data align-preview DATASET --alignments ALIGNMENTS --output preview.png [--status failed]
pero-training data stats DATASET --alignments ALIGNMENTS
```

`MODEL` is one of:

- an exported PERO OCR CTC engine (`ocr_engine.json`), run in the engine's input layout. This needs a
  torch that loads TorchScript (< 2.16), as `evaluate model` does for engines;
- a CTC training checkpoint or inference bundle of this package, run natively.

Use a model that reads the dataset's script and style well. Lines it cannot read fail the quality checks
below instead of getting wrong positions. The aligner uses the ground-truth text, never the model's
transcription.

## How a line is aligned

1. **Text units.** The raw transcription is normalized as the model expects. Engines exported by this
   package record their normalization; other engines, such as the PERO universal models, use NFC. The
   text is cut into units: a character together with its combining marks. Each unit keeps its raw-text
   range `[start, end)`, so spaces, combining marks and code points that normalization merges or splits
   stay exactly accounted for. A unit becomes one or more CTC labels, for example `e` + U+0301 for a
   model with separate classes for the mark.
2. **Forced alignment.** The most probable CTC path that spells exactly these labels
   (`pero_training.alignment.viterbi.forced_align`, a batched Viterbi that also runs on the GPU). A
   blank frame separates repeated characters, so `tt` is two units. A symbol the model cannot produce
   becomes a wildcard that scores as the model's best text class at each frame: it takes its frames
   without the rest of the line being forced around it, and no text is dropped. The implementation
   gives the same paths as `pero_ocr.core.force_alignment.force_align` (tested when pero-ocr is
   installed).
3. **Spans.** A unit is emitted at a range of frames on the path. Frame `t` covers input x
   `[offset + (t - ½)·stride, offset + (t + ½)·stride)`. Input x maps to crop x through the sample's
   placement, which accounts for the resizing to the model's line height and for the engine's 32 px of
   left padding. The spans **partition** the aligned part of the line: the boundary between two
   neighbouring units is the middle of the frames between their emissions. The first span starts, and
   the last one ends, `--edge-margin` line heights (default 0.25) beyond their emissions, clipped to the
   crop, because models emit the first and last characters well inside their ink.

   A unit that the path emits only in the padding around the line gets no span: the crop does not show
   it. This happens to characters cut off by the crop, such as a closing quote beyond its end, and to
   characters the image lacks that the one-error tolerance accepted. Its text stays uncovered, and the
   line becomes `partial`. No span has zero width.
4. **Confidence.** Each span's confidence is the mean probability of its labels over its emission
   frames (for a wildcard, that of the best text class).

The result is an `Alignment` with source `ctc`. The `provenance` names the aligner version, the model's
file name and digests of its weights (the file the engine actually loads on the chosen device) and,
for engines, of `ocr_engine.json`.

CTC emissions are peaks, not glyph extents. A boundary is accurate to about half the gap between the
neighbouring emissions, and a model may emit a character slightly before or after its ink. The spans
are meant for choosing whole units for a window, with a safety margin, not as glyph boxes.

## Quality checks

A line **fails** (status `failed`, no spans, with a reason in its report) when:

| Reason | Condition |
|---|---|
| `empty_text` | the transcription is empty |
| `too_few_frames` | the text needs more frames than the model gives the line: one per label, plus one blank between equal neighbours |
| `unsupported_symbols` | more than `--max-unsupported` (default 0.1) of its units contain symbols the model lacks |
| `recognition_mismatch` | the model's own greedy transcription differs from the normalized ground truth by a CER above `--max-cer` (default 0.3) and by more than one error |
| `low_confidence` | every span was dropped by `--min-confidence` |
| `outside_crop` | every unit was emitted outside the crop, or dropped as low-confidence |
| `too_wide` | the line alone exceeds `--max-pixels` |

The recognition check catches transcriptions that do not belong to the image, or are incomplete, and
lines the model cannot read. Forcing such a text would spread it over the wrong ink. One error is
always tolerated, so that short lines are not rejected for a single misread character.

Spans with a confidence below `--min-confidence` (default 0, so none are dropped) are dropped. Their
text is left uncovered and the line becomes `partial`.

A failed or partial line is still used by whole-line training. Window cropping and grounding use only
the spans that exist.

Each line's report stores the reason, the model's greedy transcription, its CER, the forced path's mean
log-probability per frame, the number of units with unsupported symbols, the number of dropped
low-confidence spans and the number of units emitted outside the crop. `data align-preview` draws the spans over the crops, with each span's text below it; with
`--status failed`, it shows failed lines with their reason, their transcription and the model's.

## Alignment sets

A finished dataset is immutable, and copying its images only to add alignments would double its size.
Alignments therefore go into a separate directory, an **alignment set**
(`pero_training.data.alignments`):

```
alignments.json       format, the dataset's content fingerprint and length, settings, summary
settings.json         the settings of the run (a resumed run must use the same)
alignments.lmdb       one entry per aligned line: line ID, alignment, report
index/flags.npy       the dataset's flags column with the alignment flags of the set
index/alignment.npy   the dataset's alignment-source column with those of the set
```

Read a dataset with its set like this:

```python
dataset = LineDataset("data/train", alignments="data/train-alignments")
dataset[i].alignment  # the set's alignment of line i, if it has one
dataset.index.has_flags(IndexFlags.ALIGNED_SPANS)  # mask of the lines with usable spans
```

- **Overlay.** Lines in the set carry the set's alignment instead of their own. Lines outside it, for
  example in splits that were not aligned, keep their own alignment, if they have one.
- **Belonging.** Entries and index columns are keyed by sample position, so a set belongs to one
  dataset in one order. It records the dataset's content fingerprint (which records), its length and
  its order digest (a digest of the line-ID hashes in sample order). Opening a dataset with a set
  checks all three, reading the `line_hash` index column once, and refuses another dataset or the same
  records in another order before anything is overlaid. Every entry also names its line ID, which is
  checked whenever a line is read.
- **Resume.** Lines are aligned in chunks of `--chunk-lines` (default 10,000). Each chunk is committed
  in one LMDB transaction, so an interrupted run continues after the last committed chunk with
  `--resume`. The resumed run must have the same settings, otherwise it is refused:
  - the dataset, including its order;
  - the model (provenance and a digest of its characters) and the quality limits;
  - the exact samples in order (a digest), batching (`--max-pixels`, `--max-samples`) and chunking.

  The set is finished, and becomes readable, when `alignments.json` is written.
- **Memory.** Neither the run nor the reader keeps the texts or the alignments of the dataset in memory.
  The run holds one chunk of results; the reader looks up one line at a time. Forced alignment rejects
  a target that cannot fit its frames before allocating anything, so a corrupted or exceptionally long
  transcription fails alone (`too_few_frames`). It also splits a batch into groups whose
  `[lines, frames, states]` tensors stay within a fixed budget.

`Alignment.text_within(x_start, x_end, text)` returns the raw-text range shown completely by a crop
interval: the text of the spans inside it, if that text has no gaps. With the raw `text`, gaps of
whitespace only are accepted, which PAGE word and glyph alignments need (they never cover the spaces
between words). This is the selection window cropping needs.

## Measured results

Both measurements used the PERO universal CTC model (2025-03-19) on one RTX 4090.

- **Synthetic lines with exact positions.** These were 400 printed lines rendered by
  `pero_training.testing.synthetic` with DejaVu Sans at 40 px height (Czech and ASCII words), so every
  unit's ink extent is known.
  - 399 lines aligned. The one failure was a transcription the model read without its leading `, .`.
  - Every unit's ink centre lies inside its span.
  - The interior boundaries are 0.8 px left of the middle of the true gap on average. Their absolute
    error is 1.5 px on average and at most 4.0 px for 95% of them, about a tenth of the line height.
  - Spans partition the line, so up to 3.1 px of a unit's ink (95th percentile) lies in a neighbouring
    span; leave about that margin when cutting windows.
  - The edge margin covers the first and last unit's ink on 99.5% of the lines.
- **Handwriting.** The dataset was the Brno development set: 4,415 lines, held out for this model.
  - 4,232 lines aligned completely and 166 partially. 17 failed the recognition check; the inspected
    ones had transcriptions missing a character or a number visible on the line, so rejecting them was
    correct.
  - The partial lines have 213 units emitted outside the crop, 184 of them at the end of the line,
    mostly `.`, `“` and `,`. The inspected ones are cut off by the crop itself: the line polygon ends
    before the last character, or starts after the first.
  - The mean greedy CER of the model was 4.2%.
  - The run took 7.2 s, about 620 lines/s. Roughly half of the time is the model and half the forced
    alignment.

## Limits

- **Reading direction.** Left-to-right only: spans must be monotonic in x, which `Alignment` checks.
- **Positions.** They are approximate (see above) and depend on the model. They should be judged
  against independently labelled positions, not against other CTC alignments.
- **Wildcards.** A wildcard's frames are scored with the best text class per frame, which can switch
  between classes. This is an approximation that never makes the rest of the line infeasible, but
  wildcard positions are less reliable than others. Lines with many of them fail
  (`--max-unsupported`).
- **PAGE geometry.** Glyph and word geometry from PAGE XML are separate sources (`page_glyph`,
  `page_word`), stored in the records at preparation
  ([data preparation](data-preparation.md#word-and-glyph-geometry)). Sources are never mixed within one
  alignment, and an alignment set replaces a line's PAGE alignment.
