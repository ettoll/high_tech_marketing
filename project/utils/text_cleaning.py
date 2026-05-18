"""Initial text cleaning utilities for collected corpora."""

from __future__ import annotations

import logging
import re
from typing import Any

import pandas as pd

try:
    from langdetect import detect
except ImportError:  # pragma: no cover - depends on local environment
    detect = None

logger = logging.getLogger(__name__)

ENCODING_REPLACEMENTS = {
    "\x91": "'",
    "\x92": "'",
    "\x93": '"',
    "\x94": '"',
    "\x96": "-",
    "\x97": "-",
    "\x85": "...",
    "\xa0": " ",
    "â€™": "'",
    "â€œ": '"',
    "â€\x9d": '"',
    "â€˜": "'",
    "â€“": "-",
    "â€”": "-",
    "â€¦": "...",
}


def clean_text_initial(text: str) -> str:
    """Apply initial cleaning without tokenization or stopword removal."""

    if not text:
        return ""

    cleaned = text
    for bad, good in ENCODING_REPLACEMENTS.items():
        cleaned = cleaned.replace(bad, good)

    cleaned = re.sub(r"<[^>]+>", " ", cleaned)
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n\s*\n+", "\n\n", cleaned)
    cleaned = re.sub(r"[ \t]*\n[ \t]*", "\n", cleaned)
    return cleaned.strip()


def clean_ocr_text(text: str) -> str:
    """Apply initial cleaning and remove common OCR header/footer artifacts."""

    cleaned = clean_text_initial(text)
    if not cleaned:
        return ""

    lines = [line.strip() for line in cleaned.splitlines()]
    filtered_lines: list[str] = []
    short_line_counts: dict[str, int] = {}

    for line in lines:
        if not line:
            continue
        if re.fullmatch(r"[^\w]+", line):
            continue
        if re.fullmatch(r"\d{1,4}", line):
            continue

        if len(line) <= 40:
            short_line_counts[line] = short_line_counts.get(line, 0) + 1

        filtered_lines.append(line)

    deduplicated_lines: list[str] = []
    for line in filtered_lines:
        if len(line) <= 40 and short_line_counts.get(line, 0) > 1:
            continue
        deduplicated_lines.append(line)

    return "\n".join(deduplicated_lines).strip()


def detect_language(text: str) -> str:
    """Detect language with langdetect and fall back to 'unknown' on failure."""

    if not text or len(text.strip()) < 20:
        return "unknown"
    if detect is None:  # pragma: no cover - depends on local environment
        return "unknown"

    try:
        return detect(text)
    except Exception:
        return "unknown"


def apply_cleaning_to_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw text and fill missing language values where possible."""

    updated = df.copy()
    if "raw_text" not in updated.columns:
        logger.warning("apply_cleaning_to_corpus called on DataFrame without raw_text.")
        return updated

    updated["clean_text"] = updated["raw_text"].fillna("").astype(str).apply(clean_text_initial)

    if "language" not in updated.columns:
        updated["language"] = "unknown"

    def _maybe_detect_language(row: pd.Series) -> str:
        current_language = row.get("language")
        if current_language not in (None, "", "unknown") and not pd.isna(current_language):
            return str(current_language)
        return detect_language(str(row.get("clean_text", "")))

    updated["language"] = updated.apply(_maybe_detect_language, axis=1)
    return updated
