# Data preparation

Line datasets are prepared once from page images annotated with PAGE XML, or imported from already
cropped line images. Crop generation is separate from training-time augmentation (#18).

```bash
# Crop every transcribed line of PAGE XML pages (directories are searched recursively).
pero-training prepare page-xml data/page_xml --images data/images --output datasets/brno \
    --source brno_hwr --split train=0.8,val=0.1,test=0.1 --workers 8

# Import cropped line images from a line list: one "<image path> <transcription>" per line.
pero-training prepare lines lines.all --images data/lines --output datasets/brno_lines \
    --document-pattern '^(.*)-r\d+-l\d+$' --split train=0.8,val=0.1,test=0.1

# Import a legacy PERO dataset: an image LMDB keyed by the image names of the line list.
pero-training prepare lines lines.trn --images-lmdb lines.lmdb --output datasets/legacy
```

Both commands print totals of written and skipped lines. They write a sharded LMDB dataset, the training
format ([datasets](datasets.md)), or with `--format directory` a [directory dataset](#output) for
inspection and fixtures. A directory dataset can be converted later with `pero-training data convert`.

## Pages and images

- Inputs are PAGE XML files, directories (searched recursively for `*.xml`) or glob patterns. Any PAGE
  schema version is read; namespaces are ignored.
- The page ID is the XML file stem and must be unique across all inputs. Line IDs are
  `<page ID>/<TextLine id>`, so they are stable across re-preparation.
- The page image is looked up in `--images` (default: the XML file's directory): the `imageFilename` as
  given, its base name, then any file with a known image extension whose stem is the `imageFilename` stem
  or the XML stem (e.g. `Brno_HWR-00001.xml` ↔ `Brno_HWR-00001.jpg` when `imageFilename="00001"`).
- Lines follow the page reading order. The `ReadingOrder` hierarchy is traversed depth-first: members of
  an ordered group are sorted by their (group-local) `index`, unordered groups keep document order, and a
  group that references a region itself (e.g. a table) puts that region before its members. Regions not
  listed follow in document order. Lines are in document order within a region. `reading_order` is the
  line's index in the resulting order, and `region_id` is the ID of the line's `TextRegion`.
- `page_number` is the page's position in its document (see `--document-pattern` below): the pages of a
  document are numbered from 0 in the natural order of their IDs, comparing digit runs as numbers
  (`p2` before `p10`). The numbers are computed over all inputs, so a resumed run must be given the same
  inputs. Imported line lists have no page number or region.

## Line geometry and crops

Each line needs a baseline and its heights above and below the baseline (PERO's
`custom="heights_v2:[up,down]"`). Without heights they are estimated from the line polygon (median
distance from the baseline to the polygon along the baseline normals) and the record notes it
(`heights_estimated` in the crop transform, counted under `notes`).

The cropper rectifies curved lines: crop column `u` follows the baseline by arc length, crop row `v` lies
on the local baseline normal (`pero_training/prepare/transform.py`, ported from line_refinement). Points
map between page and crop in both directions; every record stores the transform parameters
(`geometry.transform`, cropper `curved-arc@1`), so crop positions (alignments, predictions) can be
mapped back to the page.

The vertical extent is set by the `crop` config section:

| Key | Default | Meaning |
|---|---|---|
| `height` | 48 | crop height in pixels |
| `mode` | `line_height` | `line_height`: the crop spans `vertical_scale` × the heights above and below the baseline; the baseline row follows their ratio. This is the geometry of PERO OCR's cropper (its models use 48 px and 1.15). `ascender`: the baseline is at `baseline_position` × height and the scale is set by the height above the baseline × (1 + `top_padding`); robust to unreliable descender heights. |
| `vertical_scale` | 1.15 | `line_height` mode |
| `baseline_position`, `top_padding` | 0.7, 0.4 | `ascender` mode |
| `horizontal_padding` | 0.0 | extends both baseline ends by this fraction of the line height (context beyond the baseline) |
| `smoothing_sigma` | 0.0 | baseline smoothing in page pixels; 0 interpolates the annotation exactly |
| `margin_vertical` | 0.0 | extra rows stored above and below the crop, as a fraction of `height` (rounded to whole rows) |
| `margin_horizontal` | 0.0 | extra columns stored at both ends, as a fraction of `height` (rounded) |
| `min_width` | 4 | narrower crops are rejected |
| `cropper` | `curved-arc@1` | the cropping algorithm and its version; recorded with the dataset and with models trained on it |

The crop scale is the same horizontally and vertically, so crop width follows the line length. Areas
outside the page replicate the nearest page pixel. In `line_height` mode the geometry is PERO's, but the
implementation is not PERO's cropper. The two are compared in
[export: page cropping in PERO OCR](export.md#page-cropping-in-pero-ocr), which also lists the PERO
page-parser settings a model needs.

**Margins.** Training-time geometric augmentation (#18) resamples a line as if the cropper had been given
slightly different geometry (shifted or scaled vertically, slanted, wavy). It needs image content beyond
the crop, so the crop can be stored with margins: `margin_vertical` × `height` rows above and below and
`margin_horizontal` × `height` columns at both ends, at the crop's own scale. Margin columns continue
straight along the end tangents of the baseline. The line crop itself, the *plain* crop, is the centre of
the stored image and samples exactly the same page positions as a crop without margins. Uncompressed,
the pixels are the same up to rare rounding differences of one grey level in OpenCV's remap. Stored as
JPEG they differ by compression noise, because the margins shift the 8×8 JPEG blocks (about 1.3 grey
levels on average on Brno_HWR at quality 95).
Keep the horizontal margin small: beyond the baseline ends there may be another line (table cells,
columns), and geometric augmentation needs columns only for slant. For example, at height 48,
`margin_vertical=0.25` and `margin_horizontal=0.125` store 12 extra rows above and below and 6 columns at
each end, about 55% more pixels. Lines of neighbouring rows above and below show up in the vertical
margins, as they do in real cropper errors.

Each record stores its margins (`margins`, also in the crop transform), and crop coordinates (alignments,
slices) refer to the plain crop. Imported line lists have no margins.

## Transcriptions and words

The transcription is the line's first `TextEquiv/Unicode`, stored unchanged. Lines without a
`TextEquiv` (`no_text`) or with a whitespace-only transcription (`empty_text`, unless `--keep-empty`)
are skipped.

### Word and glyph geometry

PAGE `Word` and `Glyph` elements (`TextLine/Word/Glyph`) become an alignment of the record: raw-text
ranges with their x extents in the crop. Polygons are mapped through the line's crop transform, so
curved lines are handled exactly, and clipped to the crop; a polygon entirely outside the crop counts
as unusable. Text is never matched by searching, which could assign a repeated word or glyph to the
wrong occurrence; correspondence is sequential, in document order.

- **Words** (`page_word`) are used only if they determine the alignment unambiguously:
  - every word has a polygon and a text;
  - the words, in document order, cover the transcription exactly: each starts at the next
    non-whitespace character, and only whitespace lies between, before and after them;
  - their x extents are monotonic.

  Otherwise the words are ignored and counted under `notes.words_not_aligned`.
- **Glyphs** (`page_glyph`) are anchored by their words, which must spell out the transcription as above.
  A word without a text is spelled by its glyphs. The glyphs of each word must then spell out exactly
  the word's text, in document order, each with a polygon and with monotonic x extents.
  - A glyph may be several code points (a ligature, a base with combining marks): it becomes one span.
  - Texts are compared decomposed (NFD), so composed glyph texts match a decomposed transcription and
    vice versa. Offsets always refer to the raw transcription.
  - Glyphs that split one raw character, such as `e` and U+0301 for a composed `é`, are merged into one
    span.
  - A word whose glyphs fail any check leaves its text uncovered. Glyph extents are never inferred from
    word widths.
- **Choice.** Sources are never mixed in one alignment:
  1. `page_glyph` if every word has usable glyphs;
  2. otherwise `page_word` if the words qualify;
  3. otherwise a partial `page_glyph` alignment of the words whose glyphs are usable.

  Lines with glyphs that do not get a complete glyph alignment are counted under
  `notes.glyphs_incomplete`.

Neither alignment covers the whitespace between words, so lines of several words are `partial`; window
selection accepts such gaps (`Alignment.text_within(x0, x1, text)`). CTC alignments for lines without
geometry come from `data align` ([alignment](alignment.md)).

## Splits and documents

`--split train=0.8,val=0.1,test=0.1` assigns whole **documents** to splits by a hash of the document ID,
so the assignment is reproducible and lines of one document never end up in different splits. The
document ID is the page ID, or group 1 of `--document-pattern` applied to the page ID (line ID for line
lists). A pattern that does not match an ID is an error.

## Problems, parallelism and restart

Nothing is silently replaced: unusable lines and pages are skipped and counted by reason
(`bad_page_xml`, `missing_image`, `unreadable_image`, `image_size_mismatch`, `bad_line_id`, `no_text`,
`empty_text`, `no_baseline`, `no_heights`, `bad_geometry`, `too_narrow`, `invalid_record`). Messages
are logged and the first 1000 are kept in `dataset.json`.

`--workers N` processes pages in N processes. Results are written in input order, so the output does not
depend on N. At most 2 × N pages (or list chunks) are in flight, so memory stays bounded when the writer
or an early page is slow. Line lists are streamed in chunks of 1000 lines.

**Line IDs must be unique** across the dataset. Page-XML line IDs are unique by construction (unique page
IDs, unique line IDs within a page); line-list IDs come from the image paths, and the same path listed
twice (in one list or in several) is an error. Duplicates are detected without keeping all IDs in
memory and nothing is overwritten:

- LMDB datasets reject duplicates within a unit immediately and duplicates across units when the dataset
  is finished, by sorting the line-ID hashes of the index; the dataset then stays unfinished.
- Directory datasets stop at the first duplicate: image paths are an injective function of the line ID
  and image files are created exclusively, so an existing file means a duplicate.

An interrupted preparation continues with `--resume`: committed pages (or list chunks) are skipped and an
interrupted one is redone. One writer per dataset is assumed.

- LMDB datasets write each unit in one transaction (see [datasets](datasets.md#format)), so an
  interrupted unit leaves no trace and nothing needs to be repaired.
- Directory datasets commit each unit in this order: check that none of its image paths exists (a
  duplicate), write `pending.json` (the unit and its image paths), create the image files, append its
  manifest entries, append its entry to `completed.jsonl` with its record count and the new manifest
  size, remove `pending.json`; journal writes are synced. `completed.jsonl` is the commit log. On resume
  its torn last line is dropped; the manifest must be intact up to the last committed size and list
  exactly the committed records, and everything after that size is removed together with the images
  listed in `pending.json`. Damage to committed data, including the last committed manifest entry, is
  reported as corruption rather than repaired. Recovery streams the journals.

A resumed run must use the same settings (inputs, grouping, crop config, image format); otherwise it is
refused. The input files themselves must not change between the runs: their contents are not checked.

## Output

The default output is a sharded LMDB dataset, described in [datasets](datasets.md). With
`--format directory`, a directory dataset (`pero_training/data/directory.py`):

```
dataset.json      format version, settings, totals (written when the preparation completes)
settings.json     settings of the run (checked on resume)
manifest.jsonl    one record per line: image path, text, IDs, reading order, split, geometry, alignment
completed.jsonl   committed units with their statistics
pending.json      the unit being committed (only during writing or after a crash)
images/<xx>/<line ID, URL-encoded>.jpg     (xx: first two hex digits of the SHA-1 of the line ID)
```

`read_directory_dataset(path)` returns the records as `LineRecord`s. Images are JPEG (quality 95, set
by `--jpeg-quality`) by default or PNG (`--image-format png`); PNG/JPEG line images imported from lists in the same format are
copied byte for byte.
