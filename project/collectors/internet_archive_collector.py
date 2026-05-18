"""Collector for supplementary historical items from the Internet Archive."""

from __future__ import annotations

import gzip
import json
import logging
import os
import re
import sys
import time
from copy import deepcopy
from datetime import datetime, timezone
from itertools import count
from pathlib import Path
from typing import Any

import pandas as pd

try:
    import internetarchive
except ImportError:  # pragma: no cover - depends on local environment
    internetarchive = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    CONTEXT_WINDOW_CHARS,
    DATA_INTERIM,
    DATA_RAW,
    FULL_MAX_RESULTS_PER_QUERY,
    OLD_END_YEAR,
    OLD_PRIMARY_TERMS,
    OLD_START_YEAR,
    TEST_MAX_RESULTS_PER_QUERY,
)
from utils.schema import get_empty_schema, validate_row  # noqa: E402

RATE_LIMIT_SECONDS = 1.0
EXTRACTED_CONTEXT_COLUMN = "extracted_context"
CONTEXT_SEPARATOR = "\n---\n"

logger = logging.getLogger(__name__)
DOC_ID_COUNTER = count(1)
LAST_REQUEST_TS: float | None = None


def search_internet_archive(
    query: str,
    year_start: int,
    year_end: int,
    max_results: int,
) -> list[dict[str, Any]]:
    """Search Internet Archive text items and return selected metadata fields."""

    ia = _require_internetarchive()
    collected_results: list[dict[str, Any]] = []
    fields = [
        "identifier",
        "title",
        "date",
        "creator",
        "description",
        "subject",
        "collection",
    ]
    page = 1
    rows_per_page = min(100, max_results)
    total_found: int | None = None
    pages_fetched = 0

    search_query = (
        f'({query}) AND mediatype:texts AND date:[{year_start} TO {year_end}]'
    )

    while len(collected_results) < max_results:
        _wait_for_rate_limit()
        try:
            search = ia.search_items(
                search_query,
                fields=fields,
                params={"page": page, "rows": rows_per_page},
            )
            page_results = [dict(result) for result in search]
        except Exception as exc:  # pragma: no cover - depends on remote API
            logger.error(
                "Internet Archive search failed for query %r on page %s: %s",
                query,
                page,
                exc,
            )
            break

        if total_found is None:
            num_found = getattr(search, "num_found", None)
            if isinstance(num_found, int):
                total_found = num_found

        if not page_results:
            break

        pages_fetched += 1

        for result in page_results:
            collected_results.append(
                {
                    "identifier": _first_value(result.get("identifier")),
                    "title": _first_value(result.get("title")),
                    "date": _first_value(result.get("date")),
                    "creator": _first_value(result.get("creator")),
                    "description": _first_value(result.get("description")),
                    "subject": result.get("subject"),
                    "collection": result.get("collection"),
                }
            )
            if len(collected_results) >= max_results:
                break

        logger.info(
            "Fetched Internet Archive search page %s for query %r: %s items this page, %s collected so far.",
            page,
            query,
            len(page_results),
            len(collected_results),
        )

        if len(page_results) < rows_per_page:
            break

        page += 1

    logger.info(
        "Internet Archive search complete for query %r: results_found=%s, pages_fetched=%s, returned=%s.",
        query,
        total_found if total_found is not None else len(collected_results),
        pages_fetched,
        len(collected_results),
    )

    return collected_results[:max_results]


def fetch_item_metadata(identifier: str) -> dict[str, Any]:
    """Fetch full metadata for a single Internet Archive item."""

    ia = _require_internetarchive()
    _wait_for_rate_limit()

    item = ia.get_item(identifier)
    item_metadata = getattr(item, "item_metadata", None)

    if callable(item_metadata):
        item_metadata = item_metadata()

    if isinstance(item_metadata, dict):
        metadata = item_metadata
    else:
        metadata = {
            "metadata": deepcopy(getattr(item, "metadata", {}) or {}),
            "files": deepcopy(getattr(item, "files", []) or []),
            "identifier": identifier,
        }

    metadata.setdefault("identifier", identifier)
    metadata.setdefault("metadata", deepcopy(getattr(item, "metadata", {}) or {}))
    metadata.setdefault("files", deepcopy(getattr(item, "files", []) or []))

    return metadata


def inspect_item_files(identifier: str, metadata: dict[str, Any]) -> dict[str, Any]:
    """Inspect item files and determine whether OCR, PDF, and hOCR are present."""

    files = metadata.get("files") or []
    if not isinstance(files, list):
        files = []

    ocr_djvu: str | None = None
    ocr_plain: str | None = None
    ocr_abbyy: str | None = None
    pdf_filename: str | None = None
    has_hocr = False

    for file_info in files:
        if not isinstance(file_info, dict):
            continue

        name = _clean_text(file_info.get("name"))
        lower_name = name.lower()

        if not name:
            continue

        if lower_name.endswith("_djvu.txt") and ocr_djvu is None:
            ocr_djvu = name
        elif (
            lower_name.endswith(".txt")
            and identifier.lower() in lower_name
            and ocr_plain is None
        ):
            ocr_plain = name
        elif lower_name.endswith("_abbyy.gz") and ocr_abbyy is None:
            ocr_abbyy = name

        if lower_name.endswith(".pdf") and pdf_filename is None:
            pdf_filename = name

        if "hocr" in lower_name:
            has_hocr = True

    ocr_txt_filename = ocr_djvu or ocr_plain or ocr_abbyy

    return {
        "has_ocr_txt": ocr_txt_filename is not None,
        "ocr_txt_filename": ocr_txt_filename,
        "has_pdf": pdf_filename is not None,
        "pdf_filename": pdf_filename,
        "has_hocr": has_hocr,
    }


def download_ocr_text(identifier: str, ocr_filename: str) -> str | None:
    """Download an OCR text file, save it locally, and return its text content."""

    ia = _require_internetarchive()
    ocr_dir = Path(DATA_RAW) / "internet_archive" / "ocr"
    temp_dir = ocr_dir / "_downloads"
    output_path = ocr_dir / f"{identifier}.txt"

    ocr_dir.mkdir(parents=True, exist_ok=True)
    temp_dir.mkdir(parents=True, exist_ok=True)

    _wait_for_rate_limit()
    try:
        ia.download(identifier, files=[ocr_filename], destdir=str(temp_dir), verbose=False)
    except Exception as exc:  # pragma: no cover - depends on remote API
        logger.error(
            "Failed to download OCR file %r for %s: %s",
            ocr_filename,
            identifier,
            exc,
        )
        return None

    downloaded_path = _find_downloaded_file(temp_dir, identifier, ocr_filename)
    if downloaded_path is None:
        logger.error(
            "Downloaded OCR file for %s could not be located after download: %r",
            identifier,
            ocr_filename,
        )
        return None

    try:
        if downloaded_path.suffix.lower() == ".gz":
            with gzip.open(
                downloaded_path,
                mode="rt",
                encoding="utf-8",
                errors="replace",
            ) as handle:
                text = handle.read()
        else:
            text = downloaded_path.read_text(encoding="utf-8", errors="replace")

        output_path.write_text(text, encoding="utf-8")
        logger.info("Downloaded OCR text for %s to %s.", identifier, output_path)
        return text
    except Exception as exc:
        logger.error("Failed to read OCR text for %s: %s", identifier, exc)
        return None


def extract_keyword_context(
    text: str,
    keywords: list[str],
    window: int = 1000,
) -> list[str]:
    """Extract case-insensitive keyword contexts from OCR text."""

    if not text:
        return []

    contexts: list[str] = []
    for keyword in keywords:
        if not keyword:
            continue

        pattern = re.compile(re.escape(keyword), flags=re.IGNORECASE)
        for match in pattern.finditer(text):
            start = max(0, match.start() - window)
            end = min(len(text), match.end() + window)
            contexts.append(text[start:end].strip())

    return contexts


def classify_publication_type(metadata: dict[str, Any]) -> str:
    """Classify an item as a manual or other using a transparent heuristic."""

    metadata_block = metadata.get("metadata") or {}
    searchable_parts = [
        _first_value(metadata_block.get("title")),
        _first_value(metadata_block.get("description")),
        _flatten_to_text(metadata_block.get("subject")),
    ]
    searchable_text = " ".join(part for part in searchable_parts if part).lower()

    manual_keywords = ("manual", "instruction", "user guide", "operating")
    if any(keyword in searchable_text for keyword in manual_keywords):
        return "manual"

    return "other"


def normalize_ia_record(
    identifier: str,
    metadata: dict[str, Any],
    contexts: list[str],
    query_used: str,
    ocr_available: bool,
    publication_type: str,
) -> dict[str, Any]:
    """Normalize one Internet Archive item into the shared schema plus context."""

    metadata_block = metadata.get("metadata") or {}
    file_info = metadata.get("_file_info") or {}
    raw_text = _clean_text(metadata.get("_ocr_text")) or None
    extracted_context = CONTEXT_SEPARATOR.join(contexts) if contexts else None

    year = _parse_year(metadata_block)
    year_missing = pd.isna(year)

    inclusion_in_topic_model = publication_type != "manual" and bool(contexts)

    notes: str | None = None
    if not ocr_available and file_info.get("has_pdf"):
        notes = "manual_ocr_needed"
    elif not ocr_available and not file_info.get("has_pdf"):
        notes = "no_text_available"

    needs_manual_check = any(
        [
            not ocr_available,
            not contexts,
            publication_type == "manual",
            bool(year_missing),
        ]
    )

    exclusion_reason: str | None = None
    if publication_type == "manual":
        exclusion_reason = "manual_reference_document"
    elif not contexts:
        exclusion_reason = "no_keyword_match_in_ocr"
    elif not ocr_available:
        exclusion_reason = "ocr_not_available"
    elif year_missing:
        exclusion_reason = "year_not_parseable"

    record: dict[str, Any] = {
        "doc_id": f"old_IA_{next(DOC_ID_COUNTER)}",
        "product_group": "old_land_camera",
        "corpus_name": "old_supplementary_internet_archive",
        "source_type": "historical_magazine_or_book",
        "country_market": "unknown",
        "language": "en",
        "year": year,
        "date_published": _first_value(metadata_block.get("date")) or None,
        "title": _first_value(metadata_block.get("title")) or identifier,
        "url": f"https://archive.org/details/{identifier}",
        "search_query_used": query_used,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_text": raw_text,
        "clean_text": None,
        "inclusion_in_topic_model": inclusion_in_topic_model,
        "needs_manual_check": needs_manual_check,
        "exclusion_reason": exclusion_reason,
        "notes": notes,
        EXTRACTED_CONTEXT_COLUMN: extracted_context,
    }

    return record


def run_ia_collection(test_mode: bool = True) -> None:
    """Run the Internet Archive collection pipeline and write all outputs."""

    global DOC_ID_COUNTER
    DOC_ID_COUNTER = count(1)

    max_results = (
        TEST_MAX_RESULTS_PER_QUERY if test_mode else FULL_MAX_RESULTS_PER_QUERY
    )
    metadata_dir = Path(DATA_RAW) / "internet_archive" / "metadata"
    raw_csv_path = Path(DATA_RAW) / "internet_archive" / "ia_raw.csv"
    filtered_csv_path = Path(DATA_INTERIM) / "ia_filtered.csv"
    manual_check_csv_path = Path(DATA_INTERIM) / "ia_manual_check.csv"

    metadata_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict[str, Any]] = []
    summary = {
        "total_items_found": 0,
        "ocr_available": 0,
        "contexts_found": 0,
        "marked_for_manual_check": 0,
        "excluded_manuals": 0,
    }

    logger.info(
        "Starting Internet Archive collection for %s search term(s); test_mode=%s; max_results_per_query=%s.",
        len(OLD_PRIMARY_TERMS),
        test_mode,
        max_results,
    )

    for query in OLD_PRIMARY_TERMS:
        logger.info("Searching Internet Archive for term %r.", query)
        search_results = search_internet_archive(
            query=query,
            year_start=OLD_START_YEAR,
            year_end=OLD_END_YEAR,
            max_results=max_results,
        )
        summary["total_items_found"] += len(search_results)

        for result in search_results:
            identifier = _clean_text(result.get("identifier"))
            if not identifier:
                logger.warning(
                    "Skipping Internet Archive result without identifier for query %r.",
                    query,
                )
                continue

            try:
                metadata = fetch_item_metadata(identifier)
                _save_metadata_json(metadata_dir / f"{identifier}.json", metadata)

                file_info = inspect_item_files(identifier, metadata)
                ocr_text: str | None = None
                contexts: list[str] = []

                if file_info["has_ocr_txt"] and file_info["ocr_txt_filename"]:
                    summary["ocr_available"] += 1
                    ocr_text = download_ocr_text(
                        identifier=identifier,
                        ocr_filename=file_info["ocr_txt_filename"],
                    )

                if ocr_text:
                    contexts = extract_keyword_context(
                        text=ocr_text,
                        keywords=list(OLD_PRIMARY_TERMS),
                        window=CONTEXT_WINDOW_CHARS,
                    )

                if contexts:
                    summary["contexts_found"] += 1

                publication_type = classify_publication_type(metadata)
                if publication_type == "manual":
                    summary["excluded_manuals"] += 1

                working_metadata = deepcopy(metadata)
                working_metadata["_file_info"] = file_info
                working_metadata["_ocr_text"] = ocr_text

                normalized = normalize_ia_record(
                    identifier=identifier,
                    metadata=working_metadata,
                    contexts=contexts,
                    query_used=query,
                    ocr_available=bool(file_info["has_ocr_txt"]),
                    publication_type=publication_type,
                )

                warnings = validate_row(normalized)
                if warnings:
                    logger.warning(
                        "Validation warnings for %s: %s",
                        normalized["doc_id"],
                        "; ".join(warnings),
                    )

                if normalized["needs_manual_check"]:
                    summary["marked_for_manual_check"] += 1

                all_rows.append(normalized)
            except Exception as exc:  # pragma: no cover - item-level resilience
                logger.error(
                    "Failed to process Internet Archive item %r for query %r: %s",
                    identifier,
                    query,
                    exc,
                )
                continue

    _write_rows_with_context(raw_csv_path, all_rows)
    _write_rows_with_context(
        filtered_csv_path,
        [row for row in all_rows if row.get("inclusion_in_topic_model") is True],
    )
    _write_rows_with_context(
        manual_check_csv_path,
        [row for row in all_rows if row.get("needs_manual_check") is True],
    )

    summary_text = (
        "Internet Archive collection complete. "
        f"Total items found: {summary['total_items_found']}. "
        f"OCR available: {summary['ocr_available']}. "
        f"Contexts found: {summary['contexts_found']}. "
        f"Marked for manual check: {summary['marked_for_manual_check']}. "
        f"Excluded manuals: {summary['excluded_manuals']}."
    )
    logger.info(summary_text)
    print(summary_text)


def _require_internetarchive():
    """Return the internetarchive module or raise a clear import error."""

    if internetarchive is None:  # pragma: no cover - depends on environment
        raise ImportError(
            "The 'internetarchive' package is required. Install it with "
            "'pip install internetarchive'."
        )
    return internetarchive


def _wait_for_rate_limit() -> None:
    """Enforce the minimum delay between successive API or download calls."""

    global LAST_REQUEST_TS

    if LAST_REQUEST_TS is not None:
        elapsed = time.monotonic() - LAST_REQUEST_TS
        if elapsed < RATE_LIMIT_SECONDS:
            time.sleep(RATE_LIMIT_SECONDS - elapsed)

    LAST_REQUEST_TS = time.monotonic()


def _first_value(value: Any) -> Any:
    """Return the first element from a list-like value, else the value itself."""

    if isinstance(value, list):
        return value[0] if value else None
    return value


def _flatten_to_text(value: Any) -> str:
    """Flatten a nested metadata value into a readable string."""

    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(_clean_text(part) for part in value if _clean_text(part))
    return _clean_text(value)


def _clean_text(value: Any) -> str:
    """Convert a metadata value to a stripped string."""

    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _parse_year(metadata_block: dict[str, Any]) -> int | pd.NA:
    """Parse a year from Internet Archive metadata when possible."""

    for key in ("year", "date", "publicdate"):
        value = _first_value(metadata_block.get(key))
        if value is None:
            continue
        match = re.search(r"(\d{4})", _clean_text(value))
        if match:
            return int(match.group(1))
    return pd.NA


def _find_downloaded_file(
    temp_dir: Path,
    identifier: str,
    filename: str,
) -> Path | None:
    """Locate a downloaded OCR file inside the Internet Archive download folder."""

    candidate_paths = [
        temp_dir / identifier / filename,
        temp_dir / filename,
    ]
    for candidate in candidate_paths:
        if candidate.exists():
            return candidate

    for path in temp_dir.rglob("*"):
        if path.is_file() and path.name == Path(filename).name:
            return path

    return None


def _save_metadata_json(filepath: Path, metadata: dict[str, Any]) -> None:
    """Write item metadata to disk as formatted JSON."""

    filepath.parent.mkdir(parents=True, exist_ok=True)
    with filepath.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, ensure_ascii=False, indent=2, default=str)


def _write_rows_with_context(filepath: Path, rows: list[dict[str, Any]]) -> None:
    """Write rows to CSV using schema columns plus an extracted_context column."""

    schema_frame = get_empty_schema()
    column_order = list(schema_frame.columns) + [EXTRACTED_CONTEXT_COLUMN]

    if rows:
        frame = pd.DataFrame(rows).reindex(columns=column_order)
        frame["year"] = frame["year"].astype("Int64")
        frame["inclusion_in_topic_model"] = frame["inclusion_in_topic_model"].fillna(
            False
        ).astype(bool)
        frame["needs_manual_check"] = frame["needs_manual_check"].fillna(False).astype(
            bool
        )
    else:
        frame = schema_frame.reindex(columns=column_order)

    filepath.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(filepath, index=False)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    run_ia_collection()
