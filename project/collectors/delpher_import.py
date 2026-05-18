"""Manual Delpher import utilities for the historical Dutch corpus."""

from __future__ import annotations

import logging
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_RAW  # noqa: E402
from utils.schema import append_to_csv, validate_row  # noqa: E402

logger = logging.getLogger(__name__)


def load_delpher_manual_csv(filepath: str) -> pd.DataFrame:
    """Load a manually saved Delpher CSV export into a DataFrame."""

    frame = pd.read_csv(filepath)
    logger.info("Loaded %s rows from Delpher manual CSV: %s", len(frame), filepath)
    return frame


def load_full_text_if_available(delpher_id: str, raw_dir: str) -> str | None:
    """Load manually saved full text for one Delpher item if the file exists."""

    filepath = Path(raw_dir) / f"{delpher_id}.txt"
    if not filepath.exists():
        return None

    text = filepath.read_text(encoding="utf-8", errors="replace").strip()
    return text or None


def normalize_delpher_record(
    row: pd.Series,
    doc_counter: int,
    full_text: str | None,
) -> dict[str, Any]:
    """Map one manual Delpher row into the shared schema."""

    date_value = _clean_text(row.get("date")) or None
    snippet = _clean_text(row.get("snippet")) or None
    raw_text = full_text if full_text else snippet
    notes = None
    needs_manual_check = False

    if not full_text:
        notes = "manual_export_snippet_only"
        needs_manual_check = True

    record: dict[str, Any] = {
        "doc_id": f"old_NL_delpher_manual_{doc_counter}",
        "product_group": "old_land_camera",
        "corpus_name": "old_NL_delpher_manual",
        "source_type": "manual_import",
        "country_market": "NL",
        "language": "nl",
        "year": _extract_year(date_value),
        "date_published": date_value,
        "title": _clean_text(row.get("title")) or None,
        "url": _clean_text(row.get("url")) or None,
        "search_query_used": "Polaroid Land Camera",
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_text": raw_text,
        "clean_text": None,
        "inclusion_in_topic_model": True,
        "needs_manual_check": needs_manual_check,
        "exclusion_reason": None,
        "notes": notes,
    }
    return record


def run_delpher_import(csv_filepath: str) -> None:
    """Import manually collected Delpher rows into the unified schema."""

    frame = load_delpher_manual_csv(csv_filepath)
    raw_dir = os.path.join(DATA_RAW, "delpher_manual")
    output_path = os.path.join(raw_dir, "delpher_raw.csv")

    normalized_rows: list[dict[str, Any]] = []
    full_text_count = 0
    snippet_only_count = 0

    for index, row in frame.iterrows():
        delpher_id = _get_delpher_id(row)
        full_text = load_full_text_if_available(delpher_id, raw_dir) if delpher_id else None
        if full_text:
            full_text_count += 1
        else:
            snippet_only_count += 1

        normalized = normalize_delpher_record(
            row=row,
            doc_counter=index + 1,
            full_text=full_text,
        )
        warnings = validate_row(normalized)
        if warnings:
            logger.warning(
                "Validation warnings for %s: %s",
                normalized["doc_id"],
                "; ".join(warnings),
            )
        normalized_rows.append(normalized)

    append_to_csv(output_path, normalized_rows)

    summary = (
        "Delpher import complete. "
        f"Rows loaded: {len(frame)}. "
        f"Full texts available: {full_text_count}. "
        f"Snippet-only: {snippet_only_count}."
    )
    logger.info(summary)
    print(summary)


def _get_delpher_id(row: pd.Series) -> str:
    """Extract a Delpher identifier from explicit fields or from the URL."""

    for field in ("delpher_id", "id", "identifier", "full_text_file"):
        value = _clean_text(row.get(field))
        if value:
            return value.removesuffix(".txt")

    url_value = _clean_text(row.get("url"))
    if not url_value:
        return ""

    match = re.search(r"/([A-Z0-9:_-]+)$", url_value, flags=re.IGNORECASE)
    return match.group(1) if match else ""


def _extract_year(value: str | None) -> int | pd.NA:
    """Extract a four-digit year from a date-like string."""

    if not value:
        return pd.NA

    match = re.search(r"(\d{4})", value)
    if not match:
        return pd.NA
    return int(match.group(1))


def _clean_text(value: Any) -> str:
    """Convert a value to a stripped string."""

    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
