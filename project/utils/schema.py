"""Unified dataset schema utilities for all collection pipelines."""

from __future__ import annotations

import os
from typing import Any

import pandas as pd

SCHEMA_DTYPES: dict[str, str] = {
    "doc_id": "object",
    "product_group": "object",
    "corpus_name": "object",
    "source_type": "object",
    "country_market": "object",
    "language": "object",
    "year": "Int64",
    "date_published": "object",
    "title": "object",
    "url": "object",
    "search_query_used": "object",
    "retrieved_at": "object",
    "raw_text": "object",
    "clean_text": "object",
    "inclusion_in_topic_model": "bool",
    "needs_manual_check": "bool",
    "exclusion_reason": "object",
    "notes": "object",
}

SCHEMA_COLUMNS: list[str] = list(SCHEMA_DTYPES.keys())

ALLOWED_CORPUS_NAMES: set[str] = {
    "old_US_LOC",
    "old_supplementary_internet_archive",
    "old_NL_delpher_manual",
    "new_public_reddit",
    "new_public_mediamarkt",
    "new_official_polaroid",
}

ALLOWED_SOURCE_TYPES: set[str] = {
    "historical_newspaper",
    "historical_magazine_or_book",
    "reddit_post",
    "reddit_comment",
    "product_review",
    "product_page",
    "official_brand_page",
    "manual_import",
    "unknown",
}

ALLOWED_PRODUCT_GROUPS: set[str] = {
    "old_land_camera",
    "new_polaroid_now",
}

REQUIRED_FIELDS: tuple[str, ...] = (
    "doc_id",
    "product_group",
    "corpus_name",
    "url",
    "raw_text",
)


def get_empty_schema() -> pd.DataFrame:
    """Return an empty DataFrame that matches the unified project schema."""

    return pd.DataFrame(
        {
            column: pd.Series(dtype=dtype)
            for column, dtype in SCHEMA_DTYPES.items()
        }
    )


def validate_row(row: dict[str, Any]) -> list[str]:
    """Validate a single row dict and return warning messages if needed."""

    warnings: list[str] = []

    for field in REQUIRED_FIELDS:
        if field not in row:
            warnings.append(f"Missing required field: {field}")
            continue

        value = row[field]
        if value is None:
            warnings.append(f"Required field is empty: {field}")
            continue

        if isinstance(value, str) and not value.strip():
            warnings.append(f"Required field is empty: {field}")

    product_group = row.get("product_group")
    if product_group and product_group not in ALLOWED_PRODUCT_GROUPS:
        warnings.append(f"Unexpected product_group: {product_group}")

    corpus_name = row.get("corpus_name")
    if corpus_name and corpus_name not in ALLOWED_CORPUS_NAMES:
        warnings.append(f"Unexpected corpus_name: {corpus_name}")

    source_type = row.get("source_type")
    if source_type and source_type not in ALLOWED_SOURCE_TYPES:
        warnings.append(f"Unexpected source_type: {source_type}")

    return warnings


def append_to_csv(filepath: str, rows: list[dict[str, Any]]) -> None:
    """Append schema-aligned rows to a CSV file, creating it if needed."""

    os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)

    frame = get_empty_schema()

    if rows:
        frame = pd.DataFrame(rows)
        frame = frame.reindex(columns=SCHEMA_COLUMNS)

        if "inclusion_in_topic_model" in frame.columns:
            frame["inclusion_in_topic_model"] = frame[
                "inclusion_in_topic_model"
            ].fillna(True)
        if "needs_manual_check" in frame.columns:
            frame["needs_manual_check"] = frame["needs_manual_check"].fillna(False)

        for column, dtype in SCHEMA_DTYPES.items():
            frame[column] = frame[column].astype(dtype)

    file_exists = os.path.exists(filepath)
    frame.to_csv(filepath, mode="a", header=not file_exists, index=False)
