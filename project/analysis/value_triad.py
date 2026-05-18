"""Dictionary-based scoring is a transparent but limited method.
The scores reflect how often relevant terms appear in the text,
not how important those dimensions are to the author.
Interpret scores as indicators, not as objective measurements.
The choice of dictionary terms is a researcher decision that
introduces subjectivity."""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    OUTPUTS_FIGURES,
    OUTPUTS_TABLES,
    PRICE_TERMS,
    QUALITY_TERMS,
    SERVICE_EXPERIENCE_TERMS,
)
from utils import schema as schema_utils  # noqa: E402

logger = logging.getLogger(__name__)


def count_dictionary_matches(text: str, terms: list[str]) -> int:
    """Count case-insensitive dictionary matches in text."""

    if not text:
        return 0

    total_count = 0
    for term in terms:
        normalized_term = term.strip()
        if not normalized_term:
            continue

        if " " in normalized_term:
            pattern = re.compile(re.escape(normalized_term), flags=re.IGNORECASE)
        else:
            pattern = re.compile(
                rf"\b{re.escape(normalized_term)}\b",
                flags=re.IGNORECASE,
            )
        total_count += len(pattern.findall(text))

    return total_count


def add_value_triad_scores(
    df: pd.DataFrame,
    text_col: str = "analysis_text",
) -> pd.DataFrame:
    """Add dictionary-based customer-value triad counts and shares."""

    working = df.copy()
    if text_col not in working.columns:
        raise ValueError(f"Text column not found: {text_col}")

    text_series = working[text_col].fillna("").astype(str)

    working["quality_count"] = text_series.apply(
        lambda value: count_dictionary_matches(value, QUALITY_TERMS)
    )
    working["price_count"] = text_series.apply(
        lambda value: count_dictionary_matches(value, PRICE_TERMS)
    )
    working["service_experience_count"] = text_series.apply(
        lambda value: count_dictionary_matches(value, SERVICE_EXPERIENCE_TERMS)
    )

    working["total_triad_count"] = (
        working["quality_count"]
        + working["price_count"]
        + working["service_experience_count"]
    )

    total_counts = working["total_triad_count"].replace(0, np.nan)
    working["quality_share"] = (
        working["quality_count"] / total_counts
    ).fillna(0.0)
    working["price_share"] = (
        working["price_count"] / total_counts
    ).fillna(0.0)
    working["service_experience_share"] = (
        working["service_experience_count"] / total_counts
    ).fillna(0.0)

    working["dominant_value_dimension"] = working.apply(
        _determine_dominant_dimension,
        axis=1,
    )

    logger.info("Added value-triad scores to %s documents.", len(working))
    return working


def value_triad_summary(df: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Summarize triad counts, shares, and dominant dimensions by group."""

    if group_col not in df.columns:
        raise ValueError(f"Grouping column not found: {group_col}")

    group_values = _get_group_values(df, group_col)
    rows: list[dict[str, Any]] = []

    for group_value in group_values:
        group_df = df.loc[df[group_col] == group_value].copy()
        n_documents = len(group_df)

        dominant_series = (
            group_df.get("dominant_value_dimension", pd.Series(dtype="object"))
            .fillna("none")
            .astype(str)
        )
        rows.append(
            {
                group_col: group_value,
                "mean_quality_count": _safe_mean(group_df.get("quality_count")),
                "mean_price_count": _safe_mean(group_df.get("price_count")),
                "mean_service_experience_count": _safe_mean(
                    group_df.get("service_experience_count")
                ),
                "mean_quality_share": _safe_mean(group_df.get("quality_share")),
                "mean_price_share": _safe_mean(group_df.get("price_share")),
                "mean_service_experience_share": _safe_mean(
                    group_df.get("service_experience_share")
                ),
                "n_documents": n_documents,
                "pct_dominant_quality": _share_pct(
                    dominant_series.eq("quality"), n_documents
                ),
                "pct_dominant_price": _share_pct(
                    dominant_series.eq("price"), n_documents
                ),
                "pct_dominant_service_experience": _share_pct(
                    dominant_series.eq("service_experience"), n_documents
                ),
                "pct_dominant_none": _share_pct(
                    dominant_series.eq("none"), n_documents
                ),
            }
        )

    return pd.DataFrame(rows)


def plot_value_triad(
    summary_df: pd.DataFrame,
    group_col: str,
    group_name: str,
) -> None:
    """Plot grouped mean-share bars for the value triad."""

    if summary_df.empty:
        logger.warning("Value-triad plot for %s skipped because the summary is empty.", group_name)
        return

    output_path = os.path.join(OUTPUTS_FIGURES, f"value_triad_{group_name}.png")
    x = np.arange(len(summary_df))
    width = 0.25

    plt.figure(figsize=(12, 6))
    plt.bar(x - width, summary_df["mean_quality_share"], width=width, label="Quality")
    plt.bar(x, summary_df["mean_price_share"], width=width, label="Price")
    plt.bar(
        x + width,
        summary_df["mean_service_experience_share"],
        width=width,
        label="Service/Experience",
    )

    plt.title(f"Customer value triad — {group_name}")
    plt.xlabel(group_col)
    plt.ylabel("Mean share")
    plt.ylim(0, 1)
    plt.xticks(x, summary_df[group_col].astype(str), rotation=45, ha="right")
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()

    logger.info("Saved value-triad figure to %s", output_path)


def run_value_triad_analysis(df: pd.DataFrame) -> None:
    """Run the full dictionary-based value-triad workflow and save outputs."""

    scored_df = add_value_triad_scores(df)

    scored_output_path = os.path.join(OUTPUTS_TABLES, "corpus_with_triad_scores.csv")
    _save_dataframe(scored_df, scored_output_path)
    logger.info("Saved scored corpus to %s", scored_output_path)

    by_product_group = value_triad_summary(scored_df, group_col="product_group")
    by_product_group_path = os.path.join(
        OUTPUTS_TABLES, "value_triad_by_product_group.csv"
    )
    _save_dataframe(by_product_group, by_product_group_path)
    logger.info("Saved value-triad summary to %s", by_product_group_path)

    by_corpus = value_triad_summary(scored_df, group_col="corpus_name")
    by_corpus_path = os.path.join(OUTPUTS_TABLES, "value_triad_by_corpus.csv")
    _save_dataframe(by_corpus, by_corpus_path)
    logger.info("Saved value-triad summary to %s", by_corpus_path)

    by_source_type = value_triad_summary(scored_df, group_col="source_type")
    by_source_path = os.path.join(OUTPUTS_TABLES, "value_triad_by_source_type.csv")
    _save_dataframe(by_source_type, by_source_path)
    logger.info("Saved value-triad summary to %s", by_source_path)

    plot_value_triad(by_product_group, "product_group", "by_product_group")
    plot_value_triad(by_corpus, "corpus_name", "by_corpus")


def _determine_dominant_dimension(row: pd.Series) -> str:
    """Determine the dominant triad dimension, tie, or none for one row."""

    counts = {
        "quality": int(row.get("quality_count", 0)),
        "price": int(row.get("price_count", 0)),
        "service_experience": int(row.get("service_experience_count", 0)),
    }
    total = int(row.get("total_triad_count", 0))
    if total == 0:
        return "none"

    max_count = max(counts.values())
    winners = [name for name, value in counts.items() if value == max_count]
    if len(winners) > 1:
        return "tie"
    return winners[0]


def _safe_mean(series: pd.Series | None) -> float:
    """Return a safe mean from a possibly missing Series."""

    if series is None or series.empty:
        return 0.0
    return round(float(series.fillna(0).mean()), 4)


def _share_pct(mask: pd.Series, denominator: int) -> float:
    """Return a percentage for a boolean mask and group size."""

    if denominator == 0:
        return 0.0
    return round(float(mask.sum()) / denominator * 100.0, 2)


def _get_group_values(df: pd.DataFrame, group_col: str) -> list[str]:
    """Return stable values for known grouping columns."""

    if group_col == "product_group":
        return sorted(schema_utils.ALLOWED_PRODUCT_GROUPS)
    if group_col == "corpus_name":
        return sorted(schema_utils.ALLOWED_CORPUS_NAMES)
    if group_col == "source_type":
        return sorted(schema_utils.ALLOWED_SOURCE_TYPES)

    return sorted(
        value
        for value in df[group_col].dropna().astype(str).unique().tolist()
    )


def _save_dataframe(df: pd.DataFrame, output_path: str) -> None:
    """Save a DataFrame to CSV and ensure the directory exists."""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
