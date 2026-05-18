"""Exact deduplication utilities for collected corpus rows."""

from __future__ import annotations

import hashlib
import logging
import re

import pandas as pd

logger = logging.getLogger(__name__)


def deduplicate_by_url(df: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate URLs while keeping the first occurrence."""

    before = len(df)
    if "url" not in df.columns:
        logger.warning("deduplicate_by_url called on DataFrame without url column.")
        return df.copy()

    deduplicated = df.drop_duplicates(subset=["url"], keep="first").copy()
    removed = before - len(deduplicated)
    logger.info("Removed %s duplicate rows based on URL.", removed)
    return deduplicated


def deduplicate_by_text_hash(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows whose normalized raw_text hashes are identical."""

    before = len(df)
    if "raw_text" not in df.columns:
        logger.warning(
            "deduplicate_by_text_hash called on DataFrame without raw_text column."
        )
        return df.copy()

    working = df.copy()
    normalized_text = working["raw_text"].fillna("").astype(str).apply(_normalize_text)
    working["_text_hash"] = normalized_text.apply(
        lambda value: hashlib.sha256(value.encode("utf-8")).hexdigest()
    )
    deduplicated = working.drop_duplicates(subset=["_text_hash"], keep="first").copy()
    deduplicated = deduplicated.drop(columns=["_text_hash"])

    removed = before - len(deduplicated)
    logger.info("Removed %s duplicate rows based on raw_text hash.", removed)
    return deduplicated


def run_deduplication(df: pd.DataFrame) -> pd.DataFrame:
    """Run exact URL and text-hash deduplication in sequence."""

    before = len(df)
    deduplicated = deduplicate_by_url(df)
    deduplicated = deduplicate_by_text_hash(deduplicated)
    after = len(deduplicated)

    logger.info("Deduplication complete: %s rows before, %s rows after.", before, after)
    return deduplicated


def _normalize_text(text: str) -> str:
    """Lowercase text and normalize whitespace for stable hashing."""

    lowered = text.lower()
    normalized = re.sub(r"\s+", " ", lowered).strip()
    return normalized
