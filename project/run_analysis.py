"""Main entry point for the analysis phase of the Polaroid text-mining project."""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    DATA_INTERIM,
    LDA_TOPICS_COMBINED,
    LDA_TOPICS_NEW,
    LDA_TOPICS_OLD,
    OUTPUTS_DIR,
    OUTPUTS_REPORTS,
)

logger = logging.getLogger(__name__)
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s - %(message)s"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the analysis runner."""

    parser = argparse.ArgumentParser(
        description="Run the full analysis phase for the Polaroid text-mining project."
    )
    parser.add_argument(
        "--input",
        default=os.path.join(DATA_INTERIM, "all_documents_filtered.csv"),
        help="Path to the filtered corpus CSV.",
    )
    parser.add_argument(
        "--skip-topic-models",
        action="store_true",
        help="Skip topic modelling, stability checks, and statistical tests.",
    )
    parser.add_argument(
        "--old-topics",
        type=int,
        default=LDA_TOPICS_OLD,
        help="Number of topics for the old product corpus.",
    )
    parser.add_argument(
        "--new-topics",
        type=int,
        default=LDA_TOPICS_NEW,
        help="Number of topics for the new product corpus.",
    )
    parser.add_argument(
        "--combined-topics",
        type=int,
        default=LDA_TOPICS_COMBINED,
        help="Number of topics for the combined corpus.",
    )
    parser.add_argument(
        "--perplexity-range",
        default=None,
        help='Comma-separated integers for perplexity curves, e.g. "3,4,5,6,7".',
    )
    parser.add_argument(
        "--language",
        choices=["en", "nl", "all"],
        default="en",
        help="Language filter for analysis and topic modelling.",
    )
    return parser.parse_args(argv)


def configure_logging() -> str:
    """Configure console and file logging for the analysis phase."""

    os.makedirs(OUTPUTS_REPORTS, exist_ok=True)
    log_path = os.path.join(OUTPUTS_REPORTS, "analysis_run.log")

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers.clear()

    formatter = logging.Formatter(LOG_FORMAT)
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)

    root_logger.addHandler(file_handler)
    root_logger.addHandler(stream_handler)
    return log_path


def main(argv: list[str] | None = None) -> int:
    """Run the complete analysis workflow and print a final summary."""

    args = parse_args(argv)
    log_path = configure_logging()

    start_time = datetime.now(timezone.utc)
    runtime_start = time.perf_counter()
    logger.info("Analysis started at %s", start_time.isoformat())

    modules = _import_analysis_modules()
    if modules is None:
        logger.error("Analysis aborted because one or more required modules could not be imported.")
        return 1

    corpus_df = modules["prepare_corpus"].load_filtered_corpus(args.input)
    rows_loaded = len(corpus_df)

    main_corpus = modules["prepare_corpus"].select_main_analysis_corpus(corpus_df)
    brand_corpus = modules["prepare_corpus"].select_brand_claims_corpus(corpus_df)
    manual_corpus = modules["prepare_corpus"].select_manual_check_corpus(corpus_df)

    main_corpus = modules["prepare_corpus"].create_analysis_text_column(main_corpus)
    main_corpus = _apply_language_filter(main_corpus, args.language)
    rows_included = len(main_corpus)

    lda_ready_corpus = modules["preprocessing_for_lda"].apply_lda_preprocessing(main_corpus)
    rows_for_topic_models = len(lda_ready_corpus)

    modules["prepare_corpus"].save_corpus_splits(
        main=main_corpus,
        brand=brand_corpus,
        manual=manual_corpus,
    )

    modules["descriptive_stats"].save_all_descriptive_outputs(main_corpus)
    modules["value_triad"].run_value_triad_analysis(main_corpus)
    scored_corpus = modules["value_triad"].add_value_triad_scores(main_corpus)

    topic_models_result: dict[str, dict[str, Any]] = {}
    if not args.skip_topic_models:
        perplexity_range = _parse_perplexity_range(args.perplexity_range)
        if args.language == "nl" and len(lda_ready_corpus) < 20:
            logger.warning(
                "Dutch-only corpus is small (%s rows). Topic modelling may be unreliable.",
                len(lda_ready_corpus),
            )

        if args.language == "all":
            language_distribution = (
                lda_ready_corpus.get("language", pd.Series(dtype="object"))
                .fillna("unknown")
                .astype(str)
                .value_counts()
                .to_dict()
            )
            logger.warning(
                "Running topic models on all languages. Current language distribution: %s",
                language_distribution,
            )

        topic_models_result = modules["topic_modeling"].run_all_topic_models(
            lda_ready_corpus,
            n_topics_old=args.old_topics,
            n_topics_new=args.new_topics,
            n_topics_combined=args.combined_topics,
        )

        if perplexity_range is not None:
            _rerun_perplexity_curves(
                modules["topic_modeling"],
                lda_ready_corpus,
                perplexity_range,
            )

        modules["topic_stability"].run_topic_stability_checks(topic_models_result)
        modules["statistical_tests"].run_all_statistical_tests(
            scored_corpus,
            topic_models_result,
        )

    _create_topic_label_templates(modules["report_outputs"])
    modules["report_outputs"].create_methodology_notes()
    modules["report_outputs"].create_block1_results_outline()

    rows_excluded = rows_loaded - rows_included
    old_docs = int((main_corpus.get("product_group") == "old_land_camera").sum())
    new_docs = int((main_corpus.get("product_group") == "new_polaroid_now").sum())
    _print_final_summary(
        rows_loaded=rows_loaded,
        rows_included=rows_included,
        rows_for_topic_models=rows_for_topic_models,
        rows_excluded=rows_excluded,
        old_docs=old_docs,
        new_docs=new_docs,
        brand_docs=len(brand_corpus),
        manual_docs=len(manual_corpus),
        log_path=log_path,
    )

    end_time = datetime.now(timezone.utc)
    runtime_seconds = time.perf_counter() - runtime_start
    logger.info("Analysis finished at %s", end_time.isoformat())
    logger.info("Total runtime: %.2f seconds", runtime_seconds)
    return 0


def _import_analysis_modules() -> dict[str, Any] | None:
    """Import all required analysis modules and stop clearly on failure."""

    module_map = {
        "prepare_corpus": "analysis.prepare_corpus",
        "preprocessing_for_lda": "analysis.preprocessing_for_lda",
        "descriptive_stats": "analysis.descriptive_stats",
        "topic_modeling": "analysis.topic_modeling",
        "topic_stability": "analysis.topic_stability",
        "value_triad": "analysis.value_triad",
        "statistical_tests": "analysis.statistical_tests",
        "report_outputs": "analysis.report_outputs",
    }

    imported: dict[str, Any] = {}
    for alias, module_name in module_map.items():
        try:
            imported[alias] = importlib.import_module(module_name)
        except ImportError as exc:
            logger.error("Required analysis module could not be imported: %s (%s)", module_name, exc)
            return None
        except Exception as exc:
            logger.error("Error while importing analysis module %s: %s", module_name, exc)
            return None

    return imported


def _apply_language_filter(df: pd.DataFrame, language: str) -> pd.DataFrame:
    """Apply the requested language filter to the main analysis corpus."""

    if "language" not in df.columns:
        logger.error("Expected column 'language' not found. Continuing without language filtering.")
        return df.copy()

    working = df.copy()
    language_series = working["language"].fillna("unknown").astype(str).str.lower()

    if language == "en":
        filtered = working.loc[language_series == "en"].copy()
        logger.info("Filtered analysis corpus to English rows: %s rows remain.", len(filtered))
        return filtered
    if language == "nl":
        filtered = working.loc[language_series == "nl"].copy()
        logger.info("Filtered analysis corpus to Dutch rows: %s rows remain.", len(filtered))
        return filtered

    distribution = language_series.value_counts().to_dict()
    logger.warning(
        "Using all language rows for analysis. Language distribution: %s",
        distribution,
    )
    return working


def _parse_perplexity_range(value: str | None) -> list[int] | None:
    """Parse a comma-separated perplexity range into integers."""

    if value is None or not value.strip():
        return None

    try:
        topic_range = [int(part.strip()) for part in value.split(",") if part.strip()]
    except ValueError:
        logger.error("Could not parse --perplexity-range=%r; skipping custom perplexity curves.", value)
        return None

    topic_range = sorted(set(topic_range))
    if not topic_range:
        return None
    return topic_range


def _rerun_perplexity_curves(
    topic_modeling_module: Any,
    lda_ready_corpus: pd.DataFrame,
    perplexity_range: list[int],
) -> None:
    """Optionally rerun perplexity curves using a CLI-provided topic range."""

    subsets = {
        "old_land_camera": lda_ready_corpus.loc[
            lda_ready_corpus.get("product_group") == "old_land_camera"
        ].copy(),
        "new_polaroid_now": lda_ready_corpus.loc[
            lda_ready_corpus.get("product_group") == "new_polaroid_now"
        ].copy(),
        "combined": lda_ready_corpus.loc[
            lda_ready_corpus.get("product_group").isin(
                ["old_land_camera", "new_polaroid_now"]
            )
        ].copy(),
    }

    for group_name, subset in subsets.items():
        if subset.empty:
            logger.warning(
                "Skipped custom perplexity curve for %s because the subset is empty.",
                group_name,
            )
            continue

        texts = subset.get("lda_text")
        if texts is None:
            logger.error(
                "Skipped custom perplexity curve for %s because 'lda_text' is missing.",
                group_name,
            )
            continue

        perplexity_df = topic_modeling_module.calculate_perplexity_curve(
            texts=texts.fillna("").astype(str).tolist(),
            topic_range=perplexity_range,
            group_name=group_name,
        )
        topic_modeling_module.plot_perplexity_curve(perplexity_df, group_name)


def _create_topic_label_templates(report_outputs_module: Any) -> None:
    """Create label templates for every available topic-words CSV."""

    group_names = ["old_land_camera", "new_polaroid_now", "combined"]
    for group_name in group_names:
        topic_words_csv = os.path.join(
            PROJECT_ROOT,
            "outputs",
            "tables",
            f"topic_words_{group_name}.csv",
        )
        if not os.path.exists(topic_words_csv):
            logger.warning(
                "Topic label template skipped for %s because %s does not exist.",
                group_name,
                topic_words_csv,
            )
            continue

        output_path = os.path.join(
            PROJECT_ROOT,
            "outputs",
            "reports",
            f"topic_label_template_{group_name}.csv",
        )
        report_outputs_module.create_topic_label_template(topic_words_csv, output_path)


def _print_final_summary(
    rows_loaded: int,
    rows_included: int,
    rows_for_topic_models: int,
    rows_excluded: int,
    old_docs: int,
    new_docs: int,
    brand_docs: int,
    manual_docs: int,
    log_path: str,
) -> None:
    """Print the final analysis summary block to stdout."""

    summary = (
        "================================================\n"
        "ANALYSIS COMPLETE\n"
        "================================================\n"
        f"Rows loaded from corpus:        {rows_loaded}\n"
        f"Rows included in analysis:      {rows_included}\n"
        f"Rows in topic modelling:        {rows_for_topic_models}\n"
        f"Rows excluded:                  {rows_excluded}\n"
        f"Old product documents:          {old_docs}\n"
        f"New product documents:          {new_docs}\n"
        f"Brand claims documents:         {brand_docs}\n"
        f"Manual check documents:         {manual_docs}\n"
        "------------------------------------------------\n"
        f"Outputs saved to: {OUTPUTS_DIR}\n"
        f"Log saved to:     {log_path}\n"
        "================================================"
    )
    print(summary)


if __name__ == "__main__":
    raise SystemExit(main())
