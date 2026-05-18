"""Collector for Chronicling America / Library of Congress newspaper pages."""

from __future__ import annotations

import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from itertools import count
from pathlib import Path
from typing import Any

import pandas as pd
import requests

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    CONTEXT_WINDOW_CHARS,
    DATA_INTERIM,
    DATA_RAW,
    FULL_MAX_RESULTS_PER_QUERY,
    MIN_TEXT_LENGTH_CHARS,
    OLD_END_YEAR,
    OLD_FALLBACK_TERMS,
    OLD_PRIMARY_TERMS,
    OLD_START_YEAR,
    TEST_MAX_RESULTS_PER_QUERY,
)
from utils.schema import append_to_csv, get_empty_schema, validate_row  # noqa: E402

LOC_API_URL = "https://chroniclingamerica.loc.gov/search/pages/results/"
LOC_BASE_URL = "https://chroniclingamerica.loc.gov"
REQUEST_TIMEOUT_SECONDS = 10
RATE_LIMIT_SECONDS = 0.5
MAX_ROWS_PER_PAGE = 100

logger = logging.getLogger(__name__)
DOC_ID_COUNTER = count(1)
LAST_REQUEST_TS: float | None = None


def search_loc(
    query: str,
    start_year: int,
    end_year: int,
    max_results: int,
) -> list[dict[str, Any]]:
    """Search Chronicling America and return raw page-level result items."""

    collected_items: list[dict[str, Any]] = []
    page = 1
    pages_fetched = 0
    total_results_found: int | None = None

    while len(collected_items) < max_results:
        rows = min(MAX_ROWS_PER_PAGE, max_results - len(collected_items))
        params = {
            "andtext": query,
            "dateFilterType": "yearRange",
            "date1": start_year,
            "date2": end_year,
            "format": "json",
            "page": page,
            "rows": rows,
        }

        _wait_for_rate_limit()

        try:
            response = requests.get(
                LOC_API_URL,
                params=params,
                timeout=REQUEST_TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            logger.error(
                "LOC request failed for query %r on page %s: %s",
                query,
                page,
                exc,
            )
            break
        except ValueError as exc:
            logger.error(
                "LOC response could not be decoded for query %r on page %s: %s",
                query,
                page,
                exc,
            )
            break

        items = payload.get("items") or []
        if total_results_found is None:
            total_results_found = _extract_total_results(payload)

        if not items:
            break

        remaining = max_results - len(collected_items)
        collected_items.extend(items[:remaining])
        pages_fetched += 1

        logger.info(
            "Fetched LOC page %s for query %r: %s items this page, %s collected so far.",
            page,
            query,
            len(items),
            len(collected_items),
        )

        if len(items) < rows:
            break

        page += 1

    logger.info(
        "LOC search complete for query %r: results_found=%s, pages_fetched=%s, returned=%s.",
        query,
        total_results_found if total_results_found is not None else len(collected_items),
        pages_fetched,
        len(collected_items),
    )

    return collected_items[:max_results]


def extract_keyword_context(
    text: str,
    keywords: list[str],
    window: int = 1000,
) -> list[str]:
    """Extract case-insensitive keyword contexts from text."""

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


def normalize_loc_record(
    raw_item: dict[str, Any],
    query_used: str,
    context: str,
) -> dict[str, Any]:
    """Normalize one Chronicling America item into the shared schema."""

    raw_text = _clean_text(raw_item.get("ocr_eng"))
    extracted_context = context.strip()
    date_published = _clean_text(raw_item.get("date")) or None

    needs_manual_check = False
    exclusion_reason: str | None = None
    quality_flags: list[str] = []

    if not raw_text:
        needs_manual_check = True
        exclusion_reason = "missing_ocr_text"
        quality_flags.append("missing_ocr_text")

    if raw_text and len(raw_text) < MIN_TEXT_LENGTH_CHARS:
        needs_manual_check = True
        exclusion_reason = exclusion_reason or "text_shorter_than_minimum"
        quality_flags.append("text_shorter_than_minimum")

    if not extracted_context:
        needs_manual_check = True
        exclusion_reason = exclusion_reason or "no_keyword_match_in_ocr"
        quality_flags.append("no_keyword_match_in_ocr")

    notes_parts = _build_notes(raw_item)
    if extracted_context:
        notes_parts.append(f"extracted_context={extracted_context}")
    if quality_flags:
        notes_parts.append(f"loc_quality_flags={';'.join(quality_flags)}")

    record: dict[str, Any] = {
        "doc_id": f"old_US_LOC_{next(DOC_ID_COUNTER)}",
        "product_group": "old_land_camera",
        "corpus_name": "old_US_LOC",
        "source_type": "historical_newspaper",
        "country_market": "US",
        "language": "en",
        "year": _extract_year(date_published),
        "date_published": date_published,
        "title": _clean_text(raw_item.get("title")) or None,
        "url": _resolve_loc_url(raw_item),
        "search_query_used": query_used,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_text": raw_text or None,
        "clean_text": None,
        "inclusion_in_topic_model": True,
        "needs_manual_check": needs_manual_check,
        "exclusion_reason": exclusion_reason,
        "notes": " | ".join(notes_parts) if notes_parts else None,
        "extracted_context": extracted_context,
    }

    return record


def run_loc_collection(use_fallback: bool = False, test_mode: bool = True) -> None:
    """Run the LOC collection pipeline and write raw plus filtered outputs."""

    global DOC_ID_COUNTER
    DOC_ID_COUNTER = count(1)

    search_terms = list(OLD_PRIMARY_TERMS)
    if use_fallback:
        search_terms.extend(OLD_FALLBACK_TERMS)
    keyword_terms = _deduplicate_preserve_order(search_terms)

    max_results = (
        TEST_MAX_RESULTS_PER_QUERY if test_mode else FULL_MAX_RESULTS_PER_QUERY
    )
    raw_output_path = os.path.join(DATA_RAW, "loc", "loc_raw.csv")
    filtered_output_path = os.path.join(DATA_INTERIM, "loc_filtered.csv")

    all_rows: list[dict[str, Any]] = []
    summary_counts = {
        "total_fetched": 0,
        "total_with_ocr_text": 0,
        "total_with_keyword_match": 0,
        "total_flagged_for_manual_check": 0,
    }

    logger.info(
        "Starting LOC collection for %s search term(s); test_mode=%s; max_results_per_query=%s.",
        len(search_terms),
        test_mode,
        max_results,
    )

    for term in search_terms:
        logger.info("Searching LOC for term %r.", term)
        raw_items = search_loc(
            query=term,
            start_year=OLD_START_YEAR,
            end_year=OLD_END_YEAR,
            max_results=max_results,
        )
        summary_counts["total_fetched"] += len(raw_items)

        for raw_item in raw_items:
            raw_text = _clean_text(raw_item.get("ocr_eng"))
            if raw_text:
                summary_counts["total_with_ocr_text"] += 1

            contexts = extract_keyword_context(
                text=raw_text,
                keywords=keyword_terms,
                window=CONTEXT_WINDOW_CHARS,
            )
            context_text = "\n\n---\n\n".join(contexts)

            if contexts:
                summary_counts["total_with_keyword_match"] += 1

            normalized_record = normalize_loc_record(
                raw_item=raw_item,
                query_used=term,
                context=context_text,
            )

            if not contexts:
                normalized_record["needs_manual_check"] = True
                normalized_record["exclusion_reason"] = "no_keyword_match_in_ocr"

            warnings = validate_row(normalized_record)
            if warnings:
                logger.warning(
                    "Validation warnings for %s: %s",
                    normalized_record["doc_id"],
                    "; ".join(warnings),
                )

            if normalized_record["needs_manual_check"]:
                summary_counts["total_flagged_for_manual_check"] += 1

            all_rows.append(normalized_record)

    append_to_csv(raw_output_path, all_rows)
    _write_filtered_output(filtered_output_path, all_rows)

    summary = (
        "LOC collection complete. "
        f"Total fetched: {summary_counts['total_fetched']}. "
        f"Total with OCR text: {summary_counts['total_with_ocr_text']}. "
        f"Total with keyword match: {summary_counts['total_with_keyword_match']}. "
        f"Total flagged for manual check: "
        f"{summary_counts['total_flagged_for_manual_check']}."
    )
    logger.info(summary)
    print(summary)


def _extract_total_results(payload: dict[str, Any]) -> int | None:
    """Extract the total result count from a LOC payload if present."""

    for key in ("totalItems", "totalitems", "total_items"):
        value = payload.get(key)
        if isinstance(value, int):
            return value
        if isinstance(value, str) and value.isdigit():
            return int(value)
    return None


def _extract_year(date_value: str | None) -> int | pd.NA:
    """Parse the publication year from a date-like string."""

    if not date_value:
        return pd.NA

    match = re.search(r"(\d{4})", date_value)
    if not match:
        return pd.NA

    return int(match.group(1))


def _wait_for_rate_limit() -> None:
    """Enforce the minimum delay between successive LOC API calls."""

    global LAST_REQUEST_TS

    if LAST_REQUEST_TS is not None:
        elapsed = time.monotonic() - LAST_REQUEST_TS
        if elapsed < RATE_LIMIT_SECONDS:
            time.sleep(RATE_LIMIT_SECONDS - elapsed)

    LAST_REQUEST_TS = time.monotonic()


def _resolve_loc_url(raw_item: dict[str, Any]) -> str | None:
    """Return an absolute URL for a LOC item when possible."""

    for key in ("url", "id"):
        value = _clean_text(raw_item.get(key))
        if not value:
            continue
        if value.startswith("http://") or value.startswith("https://"):
            return value
        if value.startswith("/"):
            return f"{LOC_BASE_URL}{value}"
        return f"{LOC_BASE_URL}/{value.lstrip('/')}"
    return None


def _clean_text(value: Any) -> str:
    """Convert a value to a stripped string, or an empty string when missing."""

    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _build_notes(raw_item: dict[str, Any]) -> list[str]:
    """Build compact notes from useful LOC metadata fields."""

    notes: list[str] = []
    for field in ("edition", "sequence", "city", "state", "county"):
        value = _clean_text(raw_item.get(field))
        if value:
            notes.append(f"{field}={value}")
    return notes


def _deduplicate_preserve_order(values: list[str]) -> list[str]:
    """Return a de-duplicated list while preserving first-seen order."""

    seen: set[str] = set()
    deduplicated: list[str] = []

    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduplicated.append(value)

    return deduplicated


def _write_filtered_output(filepath: str, rows: list[dict[str, Any]]) -> None:
    """Write the filtered LOC subset to the interim CSV path."""

    filtered_rows = [
        row
        for row in rows
        if _clean_text(row.get("raw_text")) and _clean_text(row.get("extracted_context"))
    ]

    schema_frame = get_empty_schema()
    if filtered_rows:
        filtered_frame = pd.DataFrame(filtered_rows).reindex(columns=schema_frame.columns)
        filtered_frame["year"] = filtered_frame["year"].astype("Int64")
        filtered_frame["inclusion_in_topic_model"] = filtered_frame[
            "inclusion_in_topic_model"
        ].fillna(True).astype(bool)
        filtered_frame["needs_manual_check"] = filtered_frame[
            "needs_manual_check"
        ].fillna(False).astype(bool)
    else:
        filtered_frame = schema_frame

    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
    filtered_frame.to_csv(filepath, index=False)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    run_loc_collection()
