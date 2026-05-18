"""Descriptive statistics and basic figures for the analysis phase."""

from __future__ import annotations

import logging
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    NEW_END_YEAR,
    NEW_START_YEAR,
    OUTPUTS_FIGURES,
    OUTPUTS_TABLES,
)
from utils.schema import (  # noqa: E402
    ALLOWED_CORPUS_NAMES,
    ALLOWED_PRODUCT_GROUPS,
    ALLOWED_SOURCE_TYPES,
)

logger = logging.getLogger(__name__)


def corpus_overview_table(df: pd.DataFrame) -> pd.DataFrame:
    """Create and save a corpus-level overview table."""

    working = _prepare_working_frame(df)
    rows: list[dict[str, Any]] = []

    for corpus_name in sorted(ALLOWED_CORPUS_NAMES):
        group = working.loc[working["corpus_name"] == corpus_name].copy()
        rows.append(
            {
                "corpus_name": corpus_name,
                "n_total_rows": len(group),
                "n_in_topic_model": int(group["inclusion_in_topic_model"].sum()),
                "n_manual_check": int(group["needs_manual_check"].sum()),
                "n_excluded": int(group["exclusion_non_empty"].sum()),
                "median_word_count": _safe_stat(group["word_count"], "median"),
                "mean_word_count": _safe_stat(group["word_count"], "mean"),
                "min_year": _safe_year(group["year_numeric"], "min"),
                "max_year": _safe_year(group["year_numeric"], "max"),
                "languages": _join_languages(group.get("language", pd.Series(dtype="object"))),
            }
        )

    overview = pd.DataFrame(rows)
    output_path = os.path.join(OUTPUTS_TABLES, "corpus_overview.csv")
    _save_table(overview, output_path)
    logger.info("Saved corpus overview table to %s", output_path)
    return overview


def product_group_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Create and save a product-group overview table."""

    working = _prepare_working_frame(df)
    rows: list[dict[str, Any]] = []

    for product_group in sorted(ALLOWED_PRODUCT_GROUPS):
        group = working.loc[working["product_group"] == product_group].copy()
        rows.append(
            {
                "product_group": product_group,
                "n_documents": len(group),
                "median_word_count": _safe_stat(group["word_count"], "median"),
                "mean_word_count": _safe_stat(group["word_count"], "mean"),
                "min_year": _safe_year(group["year_numeric"], "min"),
                "max_year": _safe_year(group["year_numeric"], "max"),
            }
        )

    overview = pd.DataFrame(rows)
    output_path = os.path.join(OUTPUTS_TABLES, "product_group_overview.csv")
    _save_table(overview, output_path)
    logger.info("Saved product-group overview table to %s", output_path)
    return overview


def source_type_overview(df: pd.DataFrame) -> pd.DataFrame:
    """Create and save a source-type overview table."""

    working = _prepare_working_frame(df)
    total_documents = len(working)
    rows: list[dict[str, Any]] = []

    for source_type in sorted(ALLOWED_SOURCE_TYPES):
        group = working.loc[working["source_type"] == source_type].copy()
        n_documents = len(group)
        pct_of_total = (n_documents / total_documents * 100.0) if total_documents else 0.0
        rows.append(
            {
                "source_type": source_type,
                "n_documents": n_documents,
                "pct_of_total": round(pct_of_total, 2),
            }
        )

    overview = pd.DataFrame(rows)
    output_path = os.path.join(OUTPUTS_TABLES, "source_type_overview.csv")
    _save_table(overview, output_path)
    logger.info("Saved source-type overview table to %s", output_path)
    return overview


def year_distribution_table(df: pd.DataFrame) -> pd.DataFrame:
    """Create and save a table of document counts by decade or year."""

    working = _prepare_working_frame(df)
    rows: list[dict[str, Any]] = []

    old_group = working.loc[working["product_group"] == "old_land_camera"].copy()
    old_group = old_group.dropna(subset=["year_numeric"])
    for decade_label, start_year in (
        ("1940s", 1940),
        ("1950s", 1950),
        ("1960s", 1960),
        ("1970s", 1970),
    ):
        end_year = start_year + 9
        count = int(
            old_group["year_numeric"].between(start_year, end_year, inclusive="both").sum()
        )
        rows.append(
            {
                "period": decade_label,
                "product_group": "old_land_camera",
                "n_documents": count,
            }
        )

    new_group = working.loc[working["product_group"] == "new_polaroid_now"].copy()
    new_group = new_group.dropna(subset=["year_numeric"])
    for year in range(NEW_START_YEAR, NEW_END_YEAR + 1):
        count = int((new_group["year_numeric"] == year).sum())
        rows.append(
            {
                "period": str(year),
                "product_group": "new_polaroid_now",
                "n_documents": count,
            }
        )

    overview = pd.DataFrame(rows)
    output_path = os.path.join(OUTPUTS_TABLES, "year_distribution.csv")
    _save_table(overview, output_path)
    logger.info("Saved year distribution table to %s", output_path)
    return overview


def top_terms_table(
    df: pd.DataFrame,
    group_col: str = "product_group",
    text_col: str = "lda_text",
    top_n: int = 30,
) -> pd.DataFrame:
    """Create and save a long-format top-terms table per group."""

    working = df.copy()
    if text_col not in working.columns:
        logger.warning(
            "Column %s does not exist; falling back to analysis_text for top terms.",
            text_col,
        )
        text_col = "analysis_text"
    if text_col not in working.columns:
        raise ValueError(f"Neither requested text column nor analysis_text exists: {text_col}")
    if group_col not in working.columns:
        raise ValueError(f"Grouping column not found: {group_col}")

    rows: list[dict[str, Any]] = []
    group_values = _group_values_for_column(working, group_col)

    for group_value in group_values:
        group_texts = (
            working.loc[working[group_col] == group_value, text_col]
            .fillna("")
            .astype(str)
            .tolist()
        )
        counter: Counter[str] = Counter()
        for text in group_texts:
            counter.update(token for token in text.split() if token)

        if not counter:
            rows.append(
                {
                    "group": group_value,
                    "rank": 0,
                    "term": "",
                    "frequency": 0,
                }
            )
            continue

        for rank, (term, frequency) in enumerate(counter.most_common(top_n), start=1):
            rows.append(
                {
                    "group": group_value,
                    "rank": rank,
                    "term": term,
                    "frequency": frequency,
                }
            )

    overview = pd.DataFrame(rows)
    output_path = os.path.join(OUTPUTS_TABLES, f"top_terms_by_{group_col}.csv")
    _save_table(overview, output_path)
    logger.info("Saved top-terms table to %s", output_path)
    return overview


def plot_documents_per_corpus(df: pd.DataFrame) -> None:
    """Create and save a horizontal bar chart of documents per corpus."""

    overview = corpus_overview_table(df)
    figure_path = os.path.join(OUTPUTS_FIGURES, "documents_per_corpus.png")

    plt.figure(figsize=(10, 6))
    plt.barh(overview["corpus_name"], overview["n_total_rows"])
    plt.title("Number of documents per corpus")
    plt.xlabel("Number of documents")
    plt.ylabel("Corpus")
    plt.tight_layout()
    plt.savefig(figure_path)
    plt.close()

    logger.info("Saved documents-per-corpus figure to %s", figure_path)


def plot_documents_by_year(df: pd.DataFrame) -> None:
    """Create and save side-by-side year-distribution bar charts."""

    year_table = year_distribution_table(df)
    figure_path = os.path.join(OUTPUTS_FIGURES, "documents_by_year.png")

    old_table = year_table.loc[year_table["product_group"] == "old_land_camera"].copy()
    new_table = year_table.loc[year_table["product_group"] == "new_polaroid_now"].copy()

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].bar(old_table["period"], old_table["n_documents"])
    axes[0].set_title("Old product documents by decade")
    axes[0].set_xlabel("Decade")
    axes[0].set_ylabel("Number of documents")
    axes[0].tick_params(axis="x", rotation=45)

    axes[1].bar(new_table["period"], new_table["n_documents"])
    axes[1].set_title("New product documents by year")
    axes[1].set_xlabel("Year")
    axes[1].set_ylabel("Number of documents")
    axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(figure_path)
    plt.close(fig)

    logger.info("Saved documents-by-year figure to %s", figure_path)


def plot_median_word_count(df: pd.DataFrame) -> None:
    """Create and save a bar chart of median word count per corpus."""

    overview = corpus_overview_table(df)
    figure_path = os.path.join(OUTPUTS_FIGURES, "median_word_count_per_corpus.png")

    plt.figure(figsize=(10, 6))
    plt.bar(overview["corpus_name"], overview["median_word_count"])
    plt.title("Median word count per corpus")
    plt.xlabel("Corpus")
    plt.ylabel("Median word count")
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    plt.savefig(figure_path)
    plt.close()

    logger.info("Saved median-word-count figure to %s", figure_path)


def save_all_descriptive_outputs(df: pd.DataFrame) -> None:
    """Generate and save all descriptive tables and figures."""

    corpus_overview_table(df)
    product_group_overview(df)
    source_type_overview(df)
    year_distribution_table(df)
    top_terms_table(df, group_col="product_group", text_col="lda_text", top_n=30)

    plot_documents_per_corpus(df)
    plot_documents_by_year(df)
    plot_median_word_count(df)

    logger.info("Saved all descriptive analysis outputs to %s and %s.", OUTPUTS_TABLES, OUTPUTS_FIGURES)


def _prepare_working_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Prepare shared helper columns for descriptive analyses."""

    working = df.copy()

    if "analysis_text" not in working.columns:
        text_series = working.get("raw_text", pd.Series("", index=working.index))
        working["analysis_text"] = text_series.fillna("").astype(str)
        logger.warning(
            "analysis_text column was missing; fell back to raw_text for descriptive statistics."
        )

    working["analysis_text"] = working["analysis_text"].fillna("").astype(str)
    working["word_count"] = working["analysis_text"].str.split().str.len().fillna(0).astype(int)
    working["year_numeric"] = pd.to_numeric(working.get("year"), errors="coerce")
    working["inclusion_in_topic_model"] = (
        working.get("inclusion_in_topic_model", pd.Series(False, index=working.index))
        .fillna(False)
        .astype(bool)
    )
    working["needs_manual_check"] = (
        working.get("needs_manual_check", pd.Series(False, index=working.index))
        .fillna(False)
        .astype(bool)
    )
    working["exclusion_non_empty"] = (
        working.get("exclusion_reason", pd.Series("", index=working.index))
        .fillna("")
        .astype(str)
        .str.strip()
        .ne("")
    )

    for column in ("corpus_name", "product_group", "source_type", "language"):
        if column not in working.columns:
            working[column] = ""

    return working


def _safe_stat(series: pd.Series, stat: str) -> float:
    """Return a safe float statistic for a numeric Series."""

    if series.empty:
        return 0.0
    if stat == "median":
        value = series.median()
    else:
        value = series.mean()
    if pd.isna(value):
        return 0.0
    return round(float(value), 2)


def _safe_year(series: pd.Series, stat: str) -> int | pd.NA:
    """Return a safe integer year statistic for a numeric Series."""

    valid = series.dropna()
    if valid.empty:
        return pd.NA
    value = valid.min() if stat == "min" else valid.max()
    return int(value)


def _join_languages(series: pd.Series) -> str:
    """Join unique language labels as a comma-separated string."""

    values = sorted(
        {
            str(value).strip()
            for value in series.fillna("").astype(str)
            if str(value).strip()
        }
    )
    return ", ".join(values)


def _group_values_for_column(df: pd.DataFrame, group_col: str) -> list[str]:
    """Return stable group values, including zero-document known groups where possible."""

    if group_col == "product_group":
        return sorted(ALLOWED_PRODUCT_GROUPS)
    if group_col == "corpus_name":
        return sorted(ALLOWED_CORPUS_NAMES)
    if group_col == "source_type":
        return sorted(ALLOWED_SOURCE_TYPES)

    values = df[group_col].fillna("").astype(str).tolist()
    unique_values = sorted({value for value in values if value})
    return unique_values


def _save_table(df: pd.DataFrame, output_path: str) -> None:
    """Save a DataFrame to CSV, ensuring the parent directory exists."""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
