"""Corpus preparation utilities for the analysis phase."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import MIN_ANALYSIS_TEXT_CHARS, OUTPUTS_TABLES  # noqa: E402
from utils.schema import get_empty_schema  # noqa: E402

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "doc_id",
    "product_group",
    "corpus_name",
    "source_type",
    "raw_text",
    "inclusion_in_topic_model",
    "exclusion_reason",
    "needs_manual_check",
    "year",
    "language",
    "url",
]


def load_filtered_corpus(filepath: str) -> pd.DataFrame:
    """Load the filtered corpus CSV and validate required columns."""

    frame = pd.read_csv(filepath)
    missing_columns = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing_columns:
        raise ValueError(
            "Filtered corpus is missing required columns: "
            + ", ".join(missing_columns)
        )

    logger.info("Loaded filtered corpus from %s with %s rows.", filepath, len(frame))
    if "corpus_name" in frame.columns:
        logger.info("Rows per corpus_name:\n%s", frame["corpus_name"].value_counts(dropna=False))
    if "product_group" in frame.columns:
        logger.info(
            "Rows per product_group:\n%s",
            frame["product_group"].value_counts(dropna=False),
        )
    return frame


def select_main_analysis_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """Select the main analysis corpus and log each removal cause explicitly."""

    working = df.copy()

    exclusion_present = _non_empty_text_mask(working.get("exclusion_reason"))
    not_included = ~_bool_mask(working.get("inclusion_in_topic_model"))
    official_source = working.get("source_type", pd.Series("", index=working.index)).eq(
        "official_brand_page"
    )
    official_corpus = working.get("corpus_name", pd.Series("", index=working.index)).eq(
        "new_official_polaroid"
    )
    missing_text = _missing_text_mask(working)

    logger.info(
        "Main analysis removals due to non-empty exclusion_reason: %s",
        int(exclusion_present.sum()),
    )
    logger.info(
        "Main analysis removals due to inclusion_in_topic_model != True: %s",
        int(not_included.sum()),
    )
    logger.info(
        "Main analysis removals due to source_type == official_brand_page: %s",
        int(official_source.sum()),
    )
    logger.info(
        "Main analysis removals due to corpus_name == new_official_polaroid: %s",
        int(official_corpus.sum()),
    )
    logger.info(
        "Main analysis removals due to empty raw_text and clean_text: %s",
        int(missing_text.sum()),
    )

    keep_mask = (
        ~exclusion_present
        & ~not_included
        & ~official_source
        & ~official_corpus
        & ~missing_text
    )
    filtered = working.loc[keep_mask].copy()
    logger.info(
        "Selected main analysis corpus with %s rows; removed %s rows total.",
        len(filtered),
        len(working) - len(filtered),
    )
    return filtered


def select_brand_claims_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """Select official brand-claims documents for separate analysis."""

    working = df.copy()
    brand_mask = working.get("source_type", pd.Series("", index=working.index)).eq(
        "official_brand_page"
    ) | working.get("corpus_name", pd.Series("", index=working.index)).eq(
        "new_official_polaroid"
    )
    brand = working.loc[brand_mask].copy()
    logger.info("Selected brand-claims corpus with %s rows.", len(brand))
    return brand


def select_manual_check_corpus(df: pd.DataFrame) -> pd.DataFrame:
    """Select rows flagged for manual quality control."""

    working = df.copy()
    manual_mask = _bool_mask(working.get("needs_manual_check"))
    manual = working.loc[manual_mask].copy()
    logger.info("Selected manual-check corpus with %s rows.", len(manual))
    return manual


def create_analysis_text_column(df: pd.DataFrame) -> pd.DataFrame:
    """Create analysis_text and drop rows that remain too short for analysis."""

    working = df.copy()
    clean_series = working.get("clean_text", pd.Series("", index=working.index)).fillna("")
    raw_series = working.get("raw_text", pd.Series("", index=working.index)).fillna("")

    clean_series = clean_series.astype(str)
    raw_series = raw_series.astype(str)

    working["analysis_text"] = clean_series.where(
        clean_series.str.strip().ne(""),
        raw_series,
    ).astype(str)

    too_short_mask = working["analysis_text"].str.len() < MIN_ANALYSIS_TEXT_CHARS
    dropped = working.loc[too_short_mask].copy()

    dropped_output_path = os.path.join(OUTPUTS_TABLES, "dropped_too_short.csv")
    _save_dataframe(dropped, dropped_output_path)

    if not dropped.empty and "corpus_name" in dropped.columns:
        for corpus_name, count in dropped["corpus_name"].value_counts(dropna=False).items():
            logger.info(
                "Dropped %s too-short rows from corpus %s.",
                int(count),
                corpus_name,
            )
    logger.info(
        "Dropped %s rows with analysis_text shorter than %s characters.",
        len(dropped),
        MIN_ANALYSIS_TEXT_CHARS,
    )

    filtered = working.loc[~too_short_mask].copy()
    logger.info("Analysis corpus after text-length filtering has %s rows.", len(filtered))
    return filtered


def save_corpus_splits(
    main: pd.DataFrame,
    brand: pd.DataFrame,
    manual: pd.DataFrame,
) -> None:
    """Save the main, old, new, brand-claims, and manual-check corpora."""

    old_corpus = main.loc[main.get("product_group", pd.Series("", index=main.index)).eq(
        "old_land_camera"
    )].copy()
    new_corpus = main.loc[main.get("product_group", pd.Series("", index=main.index)).eq(
        "new_polaroid_now"
    )].copy()

    outputs = {
        os.path.join(OUTPUTS_TABLES, "corpus_main_analysis.csv"): main,
        os.path.join(OUTPUTS_TABLES, "corpus_old.csv"): old_corpus,
        os.path.join(OUTPUTS_TABLES, "corpus_new.csv"): new_corpus,
        os.path.join(OUTPUTS_TABLES, "corpus_brand_claims.csv"): brand,
        os.path.join(OUTPUTS_TABLES, "corpus_manual_check.csv"): manual,
    }

    for output_path, frame in outputs.items():
        _save_dataframe(frame, output_path)
        logger.info("Saved %s rows to %s.", len(frame), output_path)


def _non_empty_text_mask(series: pd.Series | None) -> pd.Series:
    """Return a boolean mask for non-empty text values."""

    if series is None:
        return pd.Series(False, dtype="bool")
    return series.fillna("").astype(str).str.strip().ne("")


def _bool_mask(series: pd.Series | None) -> pd.Series:
    """Return a boolean mask from a possibly missing Series."""

    if series is None:
        return pd.Series(False, dtype="bool")
    return series.fillna(False).astype(bool)


def _missing_text_mask(df: pd.DataFrame) -> pd.Series:
    """Return a mask for rows where both clean_text and raw_text are empty."""

    clean_series = df.get("clean_text", pd.Series("", index=df.index)).fillna("")
    raw_series = df.get("raw_text", pd.Series("", index=df.index)).fillna("")
    return clean_series.astype(str).str.strip().eq("") & raw_series.astype(str).str.strip().eq("")


def _save_dataframe(df: pd.DataFrame, output_path: str) -> None:
    """Save a DataFrame to CSV, preserving columns for empty outputs."""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if df.empty:
        base = get_empty_schema()
        extra_columns = [column for column in df.columns if column not in base.columns]
        empty_frame = base.reindex(columns=list(base.columns) + extra_columns)
        empty_frame.to_csv(output_path, index=False)
        return

    df.to_csv(output_path, index=False)
