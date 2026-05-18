"""Dataset summary reporting utilities for the Polaroid pipeline."""

from __future__ import annotations

import logging
import os
from typing import Any

import pandas as pd

logger = logging.getLogger(__name__)


def print_and_save_summary(df: pd.DataFrame, output_path: str) -> None:
    """Print and save a plain-text summary report for the dataset."""

    report_lines: list[str] = []

    total_documents = len(df)
    included_mask = _bool_series(df, "inclusion_in_topic_model")
    flagged_mask = _bool_series(df, "needs_manual_check")
    excluded_mask = ~included_mask

    report_lines.append("SECTION 1: Overall counts")
    report_lines.append(f"Total documents in dataset: {total_documents}")
    report_lines.append(
        f"Documents included in topic model: {int(included_mask.sum())}"
    )
    report_lines.append(f"Documents excluded: {int(excluded_mask.sum())}")
    report_lines.append(
        f"Documents flagged for manual check: {int(flagged_mask.sum())}"
    )
    report_lines.append("")

    report_lines.append("SECTION 2: Per corpus counts")
    if "corpus_name" in df.columns and not df.empty:
        for corpus_name, group in df.groupby("corpus_name", dropna=False):
            group_included = int(_bool_series(group, "inclusion_in_topic_model").sum())
            group_flagged = int(_bool_series(group, "needs_manual_check").sum())
            group_total = len(group)
            report_lines.append(
                f"{corpus_name}: total={group_total}, included={group_included}, "
                f"excluded={group_total - group_included}, flagged={group_flagged}"
            )
    else:
        report_lines.append("No corpus data available.")
    report_lines.append("")

    report_lines.append("SECTION 3: Per product group")
    if "product_group" in df.columns and not df.empty:
        counts = df["product_group"].fillna("unknown").value_counts()
        report_lines.append(
            f"old_land_camera: {int(counts.get('old_land_camera', 0))}"
        )
        report_lines.append(
            f"new_polaroid_now: {int(counts.get('new_polaroid_now', 0))}"
        )
    else:
        report_lines.append("No product group data available.")
    report_lines.append("")

    report_lines.append("SECTION 4: Language distribution")
    if "language" in df.columns and not df.empty:
        for language, count in df["language"].fillna("unknown").value_counts().items():
            report_lines.append(f"{language}: {int(count)}")
    else:
        report_lines.append("No language data available.")
    report_lines.append("")

    report_lines.append("SECTION 5: Year distribution")
    report_lines.extend(_year_distribution_lines(df))
    report_lines.append("")

    report_lines.append("SECTION 6: Text length statistics")
    report_lines.extend(_text_length_lines(df))
    report_lines.append("")

    report_lines.append("SECTION 7: Source quality flags")
    report_lines.extend(_quality_flag_lines(df))

    report_text = "\n".join(report_lines)
    print(report_text)

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(report_text)

    logger.info("Saved dataset summary to %s", output_path)


def _bool_series(df: pd.DataFrame, column: str) -> pd.Series:
    """Return a boolean Series for a column, or False values if absent."""

    if column not in df.columns:
        return pd.Series(False, index=df.index, dtype="bool")
    return df[column].fillna(False).astype(bool)


def _year_distribution_lines(df: pd.DataFrame) -> list[str]:
    """Build year distribution lines for old and new product groups."""

    if df.empty or "product_group" not in df.columns or "year" not in df.columns:
        return ["No year data available."]

    lines: list[str] = []
    year_series = pd.to_numeric(df["year"], errors="coerce")
    working = df.copy()
    working["year_numeric"] = year_series

    old_rows = working[working["product_group"] == "old_land_camera"].copy()
    old_rows = old_rows.dropna(subset=["year_numeric"])
    if old_rows.empty:
        lines.append("Old product by decade: no data.")
    else:
        old_rows["decade"] = (
            (old_rows["year_numeric"] // 10).astype(int).astype(str) + "0s"
        )
        decade_counts = old_rows["decade"].value_counts().sort_index()
        lines.append("Old product by decade:")
        for decade in ["1940s", "1950s", "1960s", "1970s"]:
            lines.append(f"{decade}: {int(decade_counts.get(decade, 0))}")

    new_rows = working[working["product_group"] == "new_polaroid_now"].copy()
    new_rows = new_rows.dropna(subset=["year_numeric"])
    if new_rows.empty:
        lines.append("New product by year: no data.")
    else:
        year_counts = new_rows["year_numeric"].astype(int).value_counts().sort_index()
        lines.append("New product by year:")
        for year, count in year_counts.items():
            lines.append(f"{year}: {int(count)}")

    return lines


def _text_length_lines(df: pd.DataFrame) -> list[str]:
    """Build median word-count lines per corpus based on clean or raw text."""

    if df.empty or "corpus_name" not in df.columns:
        return ["No text length data available."]

    working = df.copy()
    text_series = working.get("clean_text")
    if text_series is None:
        text_series = pd.Series("", index=working.index)
    fallback_series = working.get("raw_text")
    if fallback_series is None:
        fallback_series = pd.Series("", index=working.index)

    working["_text_for_count"] = text_series.fillna("").astype(str)
    empty_mask = working["_text_for_count"].str.strip().eq("")
    working.loc[empty_mask, "_text_for_count"] = (
        fallback_series.fillna("").astype(str).loc[empty_mask]
    )
    working["_word_count"] = (
        working["_text_for_count"].astype(str).str.split().str.len().fillna(0)
    )

    lines: list[str] = []
    for corpus_name, group in working.groupby("corpus_name", dropna=False):
        median_words = group["_word_count"].median()
        lines.append(f"{corpus_name}: median_word_count={float(median_words):.1f}")

    return lines if lines else ["No text length data available."]


def _quality_flag_lines(df: pd.DataFrame) -> list[str]:
    """Build lines for manual-check counts and common exclusion reasons."""

    if df.empty:
        return ["No source quality data available."]

    lines: list[str] = []
    if "corpus_name" in df.columns:
        lines.append("Manual check counts per corpus:")
        for corpus_name, group in df.groupby("corpus_name", dropna=False):
            flagged = int(_bool_series(group, "needs_manual_check").sum())
            lines.append(f"{corpus_name}: {flagged}")
    else:
        lines.append("Manual check counts per corpus: unavailable.")

    exclusion_counts = (
        df.get("exclusion_reason", pd.Series(dtype="object"))
        .dropna()
        .astype(str)
        .loc[lambda series: series.str.strip() != ""]
        .value_counts()
        .head(5)
    )
    lines.append("Top 5 exclusion reasons:")
    if exclusion_counts.empty:
        lines.append("None")
    else:
        for reason, count in exclusion_counts.items():
            lines.append(f"{reason}: {int(count)}")

    return lines
