"""Preparation of line datasets from PAGE XML + page images, or from already cropped line images.

Pages (or chunks of line lists) are processed independently, in parallel when ``workers > 0``, and
written in input order, so the output does not depend on the number of workers. Every unusable line is
counted under a reason and reported; nothing is silently replaced (no blank crops for failed lines).
"""

from __future__ import annotations

import glob
import hashlib
import itertools
import logging
import multiprocessing
import re
from collections import Counter, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2

from pero_training.config import CropConfig
from pero_training.contracts import ContractError, CropGeometry, LineRecord
from pero_training.data.records import decode_image, encode_image, record_metadata
from pero_training.data.writing import DatasetWriter, PreparedRecord
from pero_training.prepare.cropper import CROPPER_NAME, CropError, LineCropper
from pero_training.prepare.page_xml import PageAnnotation, PageXmlError, parse_page_xml

logger = logging.getLogger(__name__)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")
MAX_REPORTED_MESSAGES = 1000


class PreparationError(ValueError):
    pass


# Splits ---------------------------------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SplitSpec:
    """Deterministic assignment of documents to splits by a hash of the document ID."""

    fractions: tuple[tuple[str, float], ...]

    @classmethod
    def parse(cls, text: str) -> SplitSpec:
        """``"train=0.9,val=0.05,test=0.05"``; fractions must sum to 1."""
        fractions = []
        for item in text.split(","):
            name, separator, value = item.partition("=")
            try:
                fraction = float(value)
            except ValueError:
                fraction = -1.0
            if not separator or not name.strip() or fraction < 0:
                raise PreparationError(f"invalid split {item!r}; expected name=fraction")
            fractions.append((name.strip(), fraction))
        if abs(sum(f for _, f in fractions) - 1.0) > 1e-6:
            raise PreparationError(f"split fractions must sum to 1, got {sum(f for _, f in fractions)}")
        return cls(tuple(fractions))

    def assign(self, document_id: str) -> str:
        digest = hashlib.sha256(document_id.encode("utf-8")).digest()
        position = int.from_bytes(digest[:8], "big") / 2**64
        cumulative = 0.0
        for name, fraction in self.fractions:
            cumulative += fraction
            if position < cumulative:
                return name
        return self.fractions[-1][0]


@dataclass(frozen=True, slots=True)
class Grouping:
    """How records get their source, document ID and split."""

    source: str | None = None
    document_pattern: str | None = None  # regex applied to the page/line ID; group 1 (or match) = document
    split: SplitSpec | None = None

    def document_of(self, identifier: str) -> str:
        if self.document_pattern is None:
            return identifier
        match = re.search(self.document_pattern, identifier)
        if match is None:
            raise PreparationError(f"document pattern does not match {identifier!r}")
        return match.group(1) if match.groups() else match.group(0)

    def split_of(self, document_id: str) -> str | None:
        return self.split.assign(document_id) if self.split else None


# Units of work --------------------------------------------------------------------------------------------


@dataclass
class UnitResult:
    unit: str
    records: list[PreparedRecord] = field(default_factory=list)
    skipped: Counter[str] = field(default_factory=Counter)
    notes: Counter[str] = field(default_factory=Counter)  # non-fatal observations (e.g. estimated heights)
    messages: list[str] = field(default_factory=list)

    def skip(self, reason: str, message: str) -> None:
        self.skipped[reason] += 1
        self.messages.append(f"{self.unit}: {message}")

    def stats(self) -> dict[str, Any]:
        return {"written": len(self.records), "skipped": dict(self.skipped), "notes": dict(self.notes)}


def _prepared(
    record: LineRecord, image_format: str, jpeg_quality: int, image_bytes: bytes | None = None
) -> PreparedRecord:
    return record_metadata(record), image_bytes or encode_image(record.image, image_format, jpeg_quality)


def find_page_image(xml_path: Path, page: PageAnnotation, images_dir: Path | None) -> Path | None:
    """The page image: ``imageFilename`` as given, then its base name, then any file whose stem is the
    ``imageFilename`` stem or the XML file stem, with a known image extension."""
    directories = [images_dir] if images_dir is not None else [xml_path.parent]
    declared = Path(page.image_filename) if page.image_filename else None
    stems = [s for s in (declared.stem if declared else None, xml_path.stem) if s]
    for directory in directories:
        candidates = []
        if declared is not None:
            candidates += [directory / declared, directory / declared.name]
        candidates += [directory / f"{stem}{ext}" for stem in stems for ext in IMAGE_EXTENSIONS]
        candidates += [directory / f"{stem}{ext.upper()}" for stem in stems for ext in IMAGE_EXTENSIONS]
        for candidate in candidates:
            if candidate.is_file():
                return candidate
    return None


@dataclass(frozen=True, slots=True)
class PageTask:
    xml_path: Path
    page_id: str
    page_number: int | None
    images_dir: Path | None
    crop: CropConfig
    grouping: Grouping
    image_format: str
    keep_empty: bool
    jpeg_quality: int = 95


def process_page(task: PageTask) -> UnitResult:
    result = UnitResult(task.page_id)
    try:
        page = parse_page_xml(task.xml_path)
    except PageXmlError as error:
        result.skip("bad_page_xml", str(error))
        return result
    image_path = find_page_image(task.xml_path, page, task.images_dir)
    if image_path is None:
        result.skip("missing_image", f"no image found for {page.image_filename!r}")
        result.skipped["missing_image_lines"] += len(page.lines)
        return result
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        result.skip("unreadable_image", f"cannot read {image_path}")
        return result
    if page.width and page.height and (page.width, page.height) != (image.shape[1], image.shape[0]):
        result.skip(
            "image_size_mismatch",
            f"PAGE size {page.width}x{page.height} differs from image {image.shape[1]}x{image.shape[0]}",
        )
        return result

    document_id = task.grouping.document_of(task.page_id)
    split = task.grouping.split_of(document_id)
    cropper = LineCropper(task.crop)
    seen: set[str] = set()
    for line in page.lines:
        if not line.line_id or line.line_id in seen:
            result.skip("bad_line_id", f"missing or duplicate line id {line.line_id!r}")
            continue
        seen.add(line.line_id)
        if line.text is None:
            result.skip("no_text", f"line {line.line_id} has no transcription")
            continue
        if not line.text.strip() and not task.keep_empty:
            result.skip("empty_text", f"line {line.line_id} has an empty transcription")
            continue
        try:
            cropped = cropper.crop(image, line, line.text)
        except CropError as error:
            result.skip(error.reason, f"line {line.line_id}: {error}")
            continue
        if cropped.heights_estimated:
            result.notes["heights_estimated"] += 1
        if line.words and cropped.alignment is None:
            result.notes["words_not_aligned"] += 1
        if cropped.glyphs_complete is False:
            result.notes["glyphs_incomplete"] += 1
        transform = cropped.transform.to_params()
        transform["heights"] = list(cropped.heights)
        transform["heights_estimated"] = cropped.heights_estimated
        try:
            record = LineRecord(
                line_id=f"{task.page_id}/{line.line_id}",
                image=cropped.image,
                text=line.text,
                document_id=document_id,
                page_id=task.page_id,
                page_number=task.page_number,
                region_id=line.region_id or None,
                reading_order=line.reading_order,
                source=task.grouping.source,
                split=split,
                geometry=CropGeometry(CROPPER_NAME, image.shape[1], image.shape[0], transform),
                alignment=cropped.alignment,
                margins=(cropped.transform.margin_rows, cropped.transform.margin_columns),
            )
        except ContractError as error:
            result.skip("invalid_record", f"line {line.line_id}: {error}")
            continue
        result.records.append(_prepared(record, task.image_format, task.jpeg_quality))
    return result


@dataclass(frozen=True, slots=True)
class LineChunkTask:
    unit: str
    entries: tuple[tuple[str, str], ...]  # (image path as listed, text)
    images_dir: Path | None  # images are files relative to this directory ...
    grouping: Grouping
    image_format: str
    keep_empty: bool
    images_lmdb: Path | None = None  # ... or values of an LMDB keyed by the listed path (legacy PERO)
    jpeg_quality: int = 95  # for images that are re-encoded (stored bytes in the output format are kept)


_LEGACY_LMDB: dict[Path, Any] = {}


def _read_image_bytes(task: LineChunkTask, name: str) -> bytes:
    if task.images_lmdb is None:
        assert task.images_dir is not None
        return (task.images_dir / name).read_bytes()
    import lmdb

    env = _LEGACY_LMDB.get(task.images_lmdb)
    if env is None:  # opened once per worker process
        env = _LEGACY_LMDB[task.images_lmdb] = lmdb.open(
            str(task.images_lmdb),
            readonly=True,
            lock=False,
            readahead=False,
            subdir=task.images_lmdb.is_dir(),
        )
    with env.begin() as txn:
        data = txn.get(name.encode("utf-8"))
    if data is None:
        raise OSError(f"no key {name!r} in {task.images_lmdb}")
    return bytes(data)


def process_line_chunk(task: LineChunkTask) -> UnitResult:
    result = UnitResult(task.unit)
    reuse_suffixes = {"jpg": (".jpg", ".jpeg"), "png": (".png",)}[task.image_format]
    for name, text in task.entries:
        if not text.strip() and not task.keep_empty:
            result.skip("empty_text", f"{name} has an empty transcription")
            continue
        try:
            data = _read_image_bytes(task, name)
            image = decode_image(data)
        except (OSError, ValueError):
            result.skip("unreadable_image", f"cannot read image {name}")
            continue
        line_id = str(Path(name).with_suffix("")).replace("\\", "/")
        document_id = task.grouping.document_of(line_id)
        try:
            record = LineRecord(
                line_id=line_id,
                image=image,
                text=text,
                document_id=document_id,
                source=task.grouping.source,
                split=task.grouping.split_of(document_id),
            )
        except ContractError as error:
            result.skip("invalid_record", f"{name}: {error}")
            continue
        reused = data if Path(name).suffix.lower() in reuse_suffixes else None
        result.records.append(_prepared(record, task.image_format, task.jpeg_quality, reused))
    return result


# Driver ---------------------------------------------------------------------------------------------------


def _run(worker: Callable[[Any], UnitResult], tasks: Iterable[Any], workers: int) -> Iterator[UnitResult]:
    """Results of ``worker`` over ``tasks`` in task order. With workers, at most ``2 * workers`` tasks are
    submitted but not yet consumed, so memory stays bounded even when the consumer (the writer) or an
    early task is slow."""
    if workers <= 0:
        yield from map(worker, tasks)
        return
    iterator = iter(tasks)
    with ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as executor:
        pending: deque[Future[UnitResult]] = deque(
            executor.submit(worker, task) for task in itertools.islice(iterator, 2 * workers)
        )
        while pending:
            result = pending.popleft().result()
            for task in itertools.islice(iterator, 1):
                pending.append(executor.submit(worker, task))
            yield result


def _write_all(writer: DatasetWriter, results: Iterable[UnitResult], total: int) -> dict[str, Any]:
    written = 0
    skipped: Counter[str] = Counter()
    notes: Counter[str] = Counter()
    messages: list[str] = []
    for index, result in enumerate(results, start=1):
        writer.write_unit(result.unit, result.records, result.stats())
        written += len(result.records)
        skipped.update(result.skipped)
        notes.update(result.notes)
        for message in result.messages:
            logger.warning(message)
        messages.extend(result.messages[: max(0, MAX_REPORTED_MESSAGES - len(messages))])
        if index % 50 == 0 or index == total:
            of_total = f"/{total}" if total else ""
            logger.info(
                "%d%s units, %d lines written, %d skipped", index, of_total, written, sum(skipped.values())
            )
    return {"written": written, "skipped": dict(skipped), "notes": dict(notes), "messages": messages}


def natural_key(text: str) -> tuple[str | int, ...]:
    """Sort key that compares digit runs as numbers: ``p2`` < ``p10``."""
    return tuple(int(part) if i % 2 else part for i, part in enumerate(re.split(r"(\d+)", text)))


def page_numbers(page_ids: Iterable[str], grouping: Grouping) -> dict[str, int]:
    """Position of every page in its document: pages of a document are numbered from 0 in the natural
    order of their IDs (see :func:`natural_key`). Pages that the document pattern does not match get no
    number here; they fail when they are processed."""
    documents: dict[str, list[str]] = {}
    for page_id in page_ids:
        try:
            document_id = grouping.document_of(page_id)
        except PreparationError:
            continue
        documents.setdefault(document_id, []).append(page_id)
    return {
        page_id: number
        for pages in documents.values()
        for number, page_id in enumerate(sorted(pages, key=natural_key))
    }


def discover_files(inputs: Sequence[str], suffix: str = ".xml") -> list[Path]:
    """Files named by ``inputs``: files as given, directories searched recursively for ``suffix``,
    glob patterns (``**`` allowed) expanded. Sorted and deduplicated."""
    files: set[Path] = set()
    for item in inputs:
        path = Path(item)
        if path.is_dir():
            files.update(p for p in path.rglob(f"*{suffix}") if p.is_file())
        elif any(char in item for char in "*?["):
            files.update(Path(p) for p in glob.glob(item, recursive=True) if Path(p).is_file())
        elif path.is_file():
            files.add(path)
        else:
            raise PreparationError(f"input {item!r} does not exist")
    return sorted(files)


def prepare_page_xml(
    inputs: Sequence[str],
    writer: DatasetWriter,
    crop: CropConfig,
    grouping: Grouping,
    images_dir: str | Path | None = None,
    workers: int = 0,
    keep_empty: bool = False,
    jpeg_quality: int = 95,
) -> dict[str, Any]:
    """Crop every line of the PAGE XML files in ``inputs`` and write the records with ``writer``.

    Page IDs are the XML file stems; they must be unique. Page numbers are computed over all ``inputs``
    (see :func:`page_numbers`), so a resumed run must be given the same inputs. Returns a summary of
    written and skipped lines.
    """
    files = discover_files(inputs)
    if not files:
        raise PreparationError("no PAGE XML files found")
    stems = Counter(f.stem for f in files)
    duplicates = sorted(stem for stem, count in stems.items() if count > 1)
    if duplicates:
        raise PreparationError(f"page IDs (file stems) must be unique; duplicated: {duplicates[:5]}")
    numbers = page_numbers(stems, grouping)
    completed = writer.completed_units()
    tasks = [
        PageTask(
            f,
            f.stem,
            numbers.get(f.stem),
            Path(images_dir) if images_dir else None,
            crop,
            grouping,
            writer.image_format,
            keep_empty,
            jpeg_quality,
        )
        for f in files
        if f.stem not in completed
    ]
    logger.info("%d pages, %d already completed", len(files), len(files) - len(tasks))
    summary = _write_all(writer, _run(process_page, tasks, workers), len(tasks))
    return {"pages": len(files), "resumed_pages": len(files) - len(tasks), **summary}


def read_line_list(path: Path) -> Iterator[tuple[str, str]]:
    """Entries of a line list: one ``<image path> <transcription>`` per line, separated by the first
    space (the format of PERO OCR's line lists). Lines without a space have an empty transcription."""
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            line = line.rstrip("\r\n")
            if line:
                name, _, text = line.partition(" ")
                yield name, text


def prepare_line_lists(
    lists: Sequence[str],
    images_dir: str | Path | None,
    writer: DatasetWriter,
    grouping: Grouping,
    workers: int = 0,
    keep_empty: bool = False,
    chunk_size: int = 1000,
    images_lmdb: str | Path | None = None,
    jpeg_quality: int = 95,
) -> dict[str, Any]:
    """Import already cropped line images listed in ``lists`` (no page geometry), read from files in
    ``images_dir`` or, for legacy PERO datasets, from the LMDB ``images_lmdb`` whose keys are the listed
    image names. Lists are streamed in chunks of ``chunk_size`` lines; each chunk is a unit of work and of
    resumption."""
    if (images_dir is None) == (images_lmdb is None):
        raise PreparationError("give either an image directory or an image LMDB")
    completed = writer.completed_units()
    counts = {"units": 0, "resumed_units": 0}

    def tasks() -> Iterator[LineChunkTask]:
        for list_number, list_path in enumerate(Path(p) for p in lists):
            chunk: list[tuple[str, str]] = []
            index = 0
            entries = read_line_list(list_path)
            while True:
                chunk = [entry for _, entry in zip(range(chunk_size), entries, strict=False)]
                if not chunk:
                    break
                unit = f"{list_number}:{list_path.name}:{index}"  # unique even for equal file names
                index += 1
                counts["units"] += 1
                if unit in completed:
                    counts["resumed_units"] += 1
                    continue
                yield LineChunkTask(
                    unit,
                    tuple(chunk),
                    Path(images_dir) if images_dir is not None else None,
                    grouping,
                    writer.image_format,
                    keep_empty,
                    Path(images_lmdb) if images_lmdb is not None else None,
                    jpeg_quality,
                )

    summary = _write_all(writer, _run(process_line_chunk, tasks(), workers), total=0)
    return {**counts, **summary}


def total_stats(unit_stats: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Totals over the statistics of all completed units (also of earlier, resumed runs)."""
    written = 0
    skipped: Counter[str] = Counter()
    notes: Counter[str] = Counter()
    units = 0
    for stats in unit_stats:
        units += 1
        written += stats.get("written", 0)
        skipped.update(stats.get("skipped", {}))
        notes.update(stats.get("notes", {}))
    return {
        "units": units,
        "written": written,
        "skipped": dict(sorted(skipped.items())),
        "notes": dict(notes),
    }
