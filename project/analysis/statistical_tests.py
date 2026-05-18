"""Statistical tests for topic distributions and value-triad comparisons."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import OUTPUTS_REPORTS, OUTPUTS_TABLES  # noqa: E402
from utils import schema as schema_utils  # noqa: E402

logger = logging.getLogger(__name__)


def chi_square_topic_distribution(
    doc_topics: pd.DataFrame,
    group_col: str = "product_group",
) -> dict[str, Any]:
    """Test whether dominant-topic distributions differ between groups."""

    result: dict[str, Any] = {
        "test_name": f"chi_square_topic_distribution_{group_col}",
        "chi2": None,
        "p_value": None,
        "degrees_of_freedom": None,
        "n_observations": len(doc_topics),
        "min_expected_freq": None,
        "assumption_met": False,
        "test_skipped": False,
        "skip_reason": "",
        "interpretation": "",
    }

    required_columns = {group_col, "dominant_topic"}
    missing_columns = required_columns - set(doc_topics.columns)
    if missing_columns:
        result["test_skipped"] = True
        result["skip_reason"] = f"missing_columns: {', '.join(sorted(missing_columns))}"
        result["interpretation"] = (
            "Chi-square test was skipped because the required topic columns were missing."
        )
        return result

    working = doc_topics.dropna(subset=[group_col, "dominant_topic"]).copy()
    unique_groups = working[group_col].astype(str).unique().tolist()
    if len(unique_groups) < 2:
        result["test_skipped"] = True
        result["skip_reason"] = "fewer_than_two_groups"
        result["interpretation"] = (
            "Chi-square test was skipped because there were not enough groups to compare."
        )
        return result

    contingency_table = pd.crosstab(working[group_col], working["dominant_topic"])
    if contingency_table.empty:
        result["test_skipped"] = True
        result["skip_reason"] = "empty_contingency_table"
        result["interpretation"] = (
            "Chi-square test was skipped because no valid dominant-topic data were available."
        )
        return result

    try:
        chi2, p_value, dof, expected = stats.chi2_contingency(contingency_table)
    except Exception as exc:
        result["test_skipped"] = True
        result["skip_reason"] = f"chi_square_failed: {exc}"
        result["interpretation"] = (
            "Chi-square test could not be completed because the contingency table was not valid."
        )
        return result

    min_expected_freq = float(expected.min())
    result["min_expected_freq"] = round(min_expected_freq, 4)
    if min_expected_freq < 5:
        result["test_skipped"] = True
        result["skip_reason"] = "expected_frequency_below_5"
        result["assumption_met"] = False
        result["interpretation"] = (
            "Chi-square test was not run because at least one expected cell count was below 5. "
            "The topic-distribution comparison is therefore too sparse for a reliable chi-square test."
        )
        logger.warning(
            "Chi-square assumptions not met for %s: minimum expected frequency is %.4f.",
            group_col,
            min_expected_freq,
        )
        return result

    result["chi2"] = round(float(chi2), 4)
    result["p_value"] = round(float(p_value), 6)
    result["degrees_of_freedom"] = int(dof)
    result["assumption_met"] = True
    result["interpretation"] = _interpret_chi_square_result(
        p_value=float(p_value),
        group_col=group_col,
    )
    return result


def mann_whitney_value_scores(
    df: pd.DataFrame,
    score_cols: list[str],
    group_col: str = "product_group",
) -> pd.DataFrame:
    """Run Mann-Whitney U tests for score columns between two groups."""

    if group_col not in df.columns:
        raise ValueError(f"Grouping column not found: {group_col}")

    group_values = [
        value
        for value in df[group_col].dropna().astype(str).unique().tolist()
        if value != ""
    ]
    rows: list[dict[str, Any]] = []

    if len(group_values) != 2:
        for score_col in score_cols:
            rows.append(
                {
                    "test_name": "mann_whitney_value_scores",
                    "score_column": score_col,
                    "group_1": group_values[0] if group_values else None,
                    "group_2": group_values[1] if len(group_values) > 1 else None,
                    "n_group_1": 0,
                    "n_group_2": 0,
                    "U_statistic": None,
                    "p_value": None,
                    "sample_size_adequate": False,
                    "test_skipped": True,
                    "skip_reason": "requires_exactly_two_groups",
                    "interpretation": (
                        "Mann-Whitney test was skipped because exactly two groups are required."
                    ),
                }
            )
        return pd.DataFrame(rows)

    group_1, group_2 = group_values[0], group_values[1]
    group_1_df = df.loc[df[group_col].astype(str) == group_1].copy()
    group_2_df = df.loc[df[group_col].astype(str) == group_2].copy()

    for score_col in score_cols:
        row: dict[str, Any] = {
            "test_name": "mann_whitney_value_scores",
            "score_column": score_col,
            "group_1": group_1,
            "group_2": group_2,
            "n_group_1": len(group_1_df),
            "n_group_2": len(group_2_df),
            "U_statistic": None,
            "p_value": None,
            "sample_size_adequate": False,
            "test_skipped": False,
            "skip_reason": "",
            "interpretation": "",
        }

        if score_col not in df.columns:
            row["test_skipped"] = True
            row["skip_reason"] = "missing_score_column"
            row["interpretation"] = (
                f"Mann-Whitney test for {score_col} was skipped because the score column was missing."
            )
            rows.append(row)
            continue

        group_a = pd.to_numeric(group_1_df[score_col], errors="coerce").dropna()
        group_b = pd.to_numeric(group_2_df[score_col], errors="coerce").dropna()
        assumptions = check_test_assumptions(group_a, group_b, test_name="mann_whitney")

        row["n_group_1"] = len(group_a)
        row["n_group_2"] = len(group_b)
        row["sample_size_adequate"] = assumptions["sample_size_adequate"]

        if not assumptions["assumption_met"]:
            row["test_skipped"] = True
            row["skip_reason"] = "; ".join(assumptions["warnings"])
            row["interpretation"] = (
                f"Mann-Whitney test for {score_col} was skipped because "
                f"{'; '.join(assumptions['warnings'])}."
            )
            logger.warning(
                "Skipped Mann-Whitney test for %s: %s",
                score_col,
                row["skip_reason"],
            )
            rows.append(row)
            continue

        try:
            U_statistic, p_value = stats.mannwhitneyu(
                group_a,
                group_b,
                alternative="two-sided",
            )
            row["U_statistic"] = round(float(U_statistic), 4)
            row["p_value"] = round(float(p_value), 6)
            row["interpretation"] = _interpret_mann_whitney_result(
                score_col=score_col,
                p_value=float(p_value),
                group_1=group_1,
                group_2=group_2,
            )
        except Exception as exc:
            row["test_skipped"] = True
            row["skip_reason"] = f"mann_whitney_failed: {exc}"
            row["interpretation"] = (
                f"Mann-Whitney test for {score_col} could not be completed."
            )

        rows.append(row)

    return pd.DataFrame(rows)


def check_test_assumptions(
    group_a: pd.Series,
    group_b: pd.Series,
    test_name: str,
) -> dict[str, Any]:
    """Check sample-size and all-zero assumptions for nonparametric tests."""

    warnings: list[str] = []
    n_a = len(group_a)
    n_b = len(group_b)
    sample_size_adequate = n_a >= 10 and n_b >= 10
    if not sample_size_adequate:
        warnings.append("minimum sample size per group is below 10")

    all_zero = (
        (n_a == 0 or (group_a == 0).all())
        and (n_b == 0 or (group_b == 0).all())
    )
    if all_zero:
        warnings.append("both groups contain only zero values")

    assumption_met = sample_size_adequate and not all_zero
    return {
        "test_name": test_name,
        "n_group_a": n_a,
        "n_group_b": n_b,
        "sample_size_adequate": sample_size_adequate,
        "all_zero": all_zero,
        "assumption_met": assumption_met,
        "warnings": warnings,
    }


def format_test_results_table(results: list[dict[str, Any]]) -> pd.DataFrame:
    """Combine heterogeneous test results into one readable results table."""

    if not results:
        return pd.DataFrame(
            columns=[
                "test_name",
                "score_column",
                "group_1",
                "group_2",
                "chi2",
                "degrees_of_freedom",
                "U_statistic",
                "p_value",
                "n_observations",
                "n_group_1",
                "n_group_2",
                "min_expected_freq",
                "assumption_met",
                "sample_size_adequate",
                "test_skipped",
                "skip_reason",
                "interpretation",
            ]
        )

    results_frame = pd.DataFrame(results)
    preferred_columns = [
        "test_name",
        "score_column",
        "group_1",
        "group_2",
        "chi2",
        "degrees_of_freedom",
        "U_statistic",
        "p_value",
        "n_observations",
        "n_group_1",
        "n_group_2",
        "min_expected_freq",
        "assumption_met",
        "sample_size_adequate",
        "test_skipped",
        "skip_reason",
        "interpretation",
    ]
    for column in preferred_columns:
        if column not in results_frame.columns:
            results_frame[column] = pd.NA

    return results_frame[preferred_columns].copy()


def run_all_statistical_tests(
    df: pd.DataFrame,
    doc_topics_dict: dict[str, dict[str, Any]],
) -> None:
    """Run all requested statistical tests and save the combined outputs."""

    results: list[dict[str, Any]] = []

    for model_name in ("old_land_camera", "new_polaroid_now", "combined"):
        model_bundle = doc_topics_dict.get(model_name)
        if not model_bundle:
            results.append(
                {
                    "test_name": f"chi_square_topic_distribution_{model_name}",
                    "chi2": None,
                    "p_value": None,
                    "degrees_of_freedom": None,
                    "n_observations": 0,
                    "min_expected_freq": None,
                    "assumption_met": False,
                    "test_skipped": True,
                    "skip_reason": "missing_model_output",
                    "interpretation": (
                        f"Chi-square test for {model_name} was skipped because the model output was missing."
                    ),
                }
            )
            continue

        chi_result = chi_square_topic_distribution(
            model_bundle.get("doc_topics", pd.DataFrame()),
            group_col="product_group",
        )
        chi_result["test_name"] = f"chi_square_topic_distribution_{model_name}"
        results.append(chi_result)

    score_cols = [
        "quality_count",
        "price_count",
        "service_experience_count",
        "quality_share",
        "price_share",
        "service_experience_share",
    ]
    mann_whitney_df = mann_whitney_value_scores(
        df=df,
        score_cols=score_cols,
        group_col="product_group",
    )
    results.extend(mann_whitney_df.to_dict(orient="records"))

    results_table = format_test_results_table(results)
    output_table_path = os.path.join(OUTPUTS_TABLES, "statistical_tests.csv")
    _save_dataframe(results_table, output_table_path)
    logger.info("Saved statistical test table to %s", output_table_path)

    interpretation_lines = [
        str(text)
        for text in results_table["interpretation"].fillna("").astype(str).tolist()
        if text.strip()
    ]
    output_report_path = os.path.join(
        OUTPUTS_REPORTS, "statistical_tests_interpretation.txt"
    )
    os.makedirs(os.path.dirname(output_report_path), exist_ok=True)
    with open(output_report_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(interpretation_lines))
    logger.info("Saved statistical test interpretations to %s", output_report_path)


def _interpret_chi_square_result(p_value: float, group_col: str) -> str:
    """Return a plain-language interpretation for a chi-square result."""

    if p_value < 0.05:
        return (
            f"The dominant-topic distribution differs across {group_col} groups "
            "more than would usually be expected by chance."
        )
    return (
        f"The dominant-topic distribution does not differ clearly across {group_col} "
        "groups at the conventional 0.05 significance level."
    )


def _interpret_mann_whitney_result(
    score_col: str,
    p_value: float,
    group_1: str,
    group_2: str,
) -> str:
    """Return a plain-language interpretation for a Mann-Whitney result."""

    if p_value < 0.05:
        return (
            f"{score_col} differs between {group_1} and {group_2} more than would "
            "usually be expected by chance."
        )
    return (
        f"{score_col} does not show a clear difference between {group_1} and {group_2} "
        "at the conventional 0.05 significance level."
    )


def _save_dataframe(df: pd.DataFrame, output_path: str) -> None:
    """Save a DataFrame to CSV and ensure the output directory exists."""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if df.empty:
        base = schema_utils.get_empty_schema()
        extra_columns = [column for column in df.columns if column not in base.columns]
        empty_frame = base.reindex(columns=list(base.columns) + extra_columns)
        empty_frame.to_csv(output_path, index=False)
        return

    df.to_csv(output_path, index=False)
