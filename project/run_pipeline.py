"""Main entry point for the Polaroid brand revitalization data pipeline."""

from __future__ import annotations

import argparse
import importlib
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

from config import DATA_INTERIM, DATA_RAW, REPORTS_DIR
from utils.deduplication import run_deduplication
from utils.relevance_filter import apply_relevance_filter
from utils.schema import SCHEMA_COLUMNS, SCHEMA_DTYPES, get_empty_schema
from utils.summary import print_and_save_summary
from utils.text_cleaning import apply_cleaning_to_corpus

DEFAULT_SOURCES = ["loc", "ia", "reddit", "mediamarkt", "polaroid"]
VALID_SOURCES = {"loc", "ia", "reddit", "mediamarkt", "polaroid", "delpher"}
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s - %(message)s"

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments for the pipeline runner."""

    parser = argparse.ArgumentParser(
        description="Run the Polaroid brand revitalization data collection pipeline."
    )
    mode_group = parser.add_mutually_exclusive_group()
    mode_group.add_argument(
        "--test",
        action="store_true",
        help="Run in test mode (default behavior).",
    )
    mode_group.add_argument(
        "--full",
        action="store_true",
        help="Run in full collection mode.",
    )
    parser.add_argument(
        "--sources",
        default=",".join(DEFAULT_SOURCES),
        help=(
            "Comma-separated list of sources to run: "
            "loc, ia, reddit, mediamarkt, polaroid, delpher."
        ),
    )
    parser.add_argument(
        "--delpher-csv",
        default=None,
        help="Path to a manually exported Delpher CSV file.",
    )

    args = parser.parse_args(argv)
    args.test_mode = not args.full
    args.sources = _parse_sources_argument(args.sources)

    if "delpher" in args.sources and not args.delpher_csv:
        parser.error("--delpher-csv is required when 'delpher' is included in --sources.")

    return args


def configure_logging() -> None:
    """Configure logging to stdout and to the pipeline log file."""

    os.makedirs(REPORTS_DIR, exist_ok=True)
    log_path = os.path.join(REPORTS_DIR, "pipeline_run.log")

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


def main(argv: list[str] | None = None) -> int:
    """Run the complete pipeline from collection through summary outputs."""

    args = parse_args(argv)
    configure_logging()

    start_time = datetime.now(timezone.utc)
    runtime_start = time.perf_counter()
    logger.info("Pipeline started at %s", start_time.isoformat())
    logger.info("Selected sources: %s", ", ".join(args.sources))
    logger.info("Test mode: %s", args.test_mode)

    _run_selected_collectors(
        selected_sources=args.sources,
        test_mode=args.test_mode,
        delpher_csv=args.delpher_csv,
    )

    raw_frame = load_all_raw_csvs(DATA_RAW)
    raw_output_path = os.path.join(DATA_INTERIM, "all_documents_raw.csv")
    _write_dataframe(raw_frame, raw_output_path)
    logger.info("Saved combined raw dataset to %s", raw_output_path)

    cleaned_frame = apply_cleaning_to_corpus(raw_frame)
    filtered_frame = apply_relevance_filter(cleaned_frame)
    deduplicated_frame = run_deduplication(filtered_frame)

    filtered_output_path = os.path.join(DATA_INTERIM, "all_documents_filtered.csv")
    _write_dataframe(deduplicated_frame, filtered_output_path)
    logger.info("Saved filtered dataset to %s", filtered_output_path)

    validation_output_path = os.path.join(
        DATA_INTERIM, "manual_validation_sample.csv"
    )
    create_manual_validation_sample(deduplicated_frame, validation_output_path)
    logger.info("Saved manual validation sample to %s", validation_output_path)

    summary_output_path = os.path.join(REPORTS_DIR, "dataset_summary.txt")
    print_and_save_summary(deduplicated_frame, summary_output_path)

    end_time = datetime.now(timezone.utc)
    runtime_seconds = time.perf_counter() - runtime_start
    logger.info("Pipeline finished at %s", end_time.isoformat())
    logger.info("Total runtime: %.2f seconds", runtime_seconds)
    return 0


def load_all_raw_csvs(raw_root: str) -> pd.DataFrame:
    """Load and combine all raw CSV outputs under the raw data directory."""

    csv_paths = sorted(
        path
        for path in Path(raw_root).rglob("*.csv")
        if path.is_file() and path.name.endswith("_raw.csv")
    )

    if not csv_paths:
        logger.warning("No raw CSV files found under %s", raw_root)
        return get_empty_schema()

    frames: list[pd.DataFrame] = []
    for path in csv_paths:
        try:
            frame = pd.read_csv(path)
            frame["source_file"] = str(path)
            frames.append(frame)
            logger.info("Loaded raw CSV %s with %s rows.", path, len(frame))
        except Exception as exc:
            logger.warning("Failed to load raw CSV %s: %s", path, exc)

    if not frames:
        logger.warning("No raw CSV files could be loaded successfully.")
        return get_empty_schema()

    combined = pd.concat(frames, ignore_index=True, sort=False)
    combined = _ensure_required_columns(combined)
    logger.info("Combined raw dataset contains %s rows.", len(combined))
    return combined


def create_manual_validation_sample(df: pd.DataFrame, output_path: str) -> None:
    """Create a reproducible validation sample with up to 20 rows per corpus."""

    if df.empty:
        sample = pd.DataFrame(
            columns=[
                "doc_id",
                "corpus_name",
                "source_type",
                "title",
                "year",
                "url",
                "search_query_used",
                "extracted_context",
                "inclusion_in_topic_model",
                "needs_manual_check",
                "notes",
                "manual_relevant",
            ]
        )
        _write_dataframe(sample, output_path)
        return

    working = df.copy()
    if "corpus_name" not in working.columns:
        working["corpus_name"] = "unknown"

    working["extracted_context"] = (
        working.get("raw_text", pd.Series("", index=working.index))
        .fillna("")
        .astype(str)
        .str.slice(0, 500)
    )

    sampled_groups: list[pd.DataFrame] = []
    for _, group in working.groupby("corpus_name", dropna=False):
        sample_size = min(20, len(group))
        sampled_groups.append(group.sample(n=sample_size, random_state=42))

    sample = pd.concat(sampled_groups, ignore_index=True)
    sample = sample[
        [
            "doc_id",
            "corpus_name",
            "source_type",
            "title",
            "year",
            "url",
            "search_query_used",
            "extracted_context",
            "inclusion_in_topic_model",
            "needs_manual_check",
            "notes",
        ]
    ].copy()
    sample["manual_relevant"] = ""

    _write_dataframe(sample, output_path)


def _run_selected_collectors(
    selected_sources: Iterable[str],
    test_mode: bool,
    delpher_csv: str | None,
) -> None:
    """Import and run each selected collector while isolating import failures."""

    collector_specs: dict[str, tuple[str, str]] = {
        "loc": ("collectors.loc_collector", "run_loc_collection"),
        "ia": ("collectors.internet_archive_collector", "run_ia_collection"),
        "reddit": ("collectors.reddit_collector", "run_reddit_collection"),
        "mediamarkt": ("collectors.mediamarkt_collector", "run_mediamarkt_collection"),
        "polaroid": ("collectors.polaroid_official_collector", "run_polaroid_collection"),
        "delpher": ("collectors.delpher_import", "run_delpher_import"),
    }

    for source in selected_sources:
        module_name, function_name = collector_specs[source]
        try:
            module = importlib.import_module(module_name)
            runner: Callable[..., None] = getattr(module, function_name)
        except ImportError as exc:
            logger.warning(
                "Skipping source %s because the collector could not be imported: %s",
                source,
                exc,
            )
            continue
        except Exception as exc:
            logger.warning(
                "Skipping source %s because the collector setup failed: %s",
                source,
                exc,
            )
            continue

        try:
            logger.info("Running collector for source: %s", source)
            if source == "loc":
                runner(test_mode=test_mode)
            elif source == "ia":
                runner(test_mode=test_mode)
            elif source == "reddit":
                runner(test_mode=test_mode)
            elif source == "delpher":
                runner(csv_filepath=str(delpher_csv))
            else:
                runner()
        except Exception as exc:
            logger.exception("Collector for source %s failed: %s", source, exc)


def _parse_sources_argument(value: str) -> list[str]:
    """Parse and validate the comma-separated --sources argument."""

    requested_sources = [part.strip().lower() for part in value.split(",") if part.strip()]
    if not requested_sources:
        return list(DEFAULT_SOURCES)

    invalid_sources = sorted(set(requested_sources) - VALID_SOURCES)
    if invalid_sources:
        raise SystemExit(f"Invalid source(s): {', '.join(invalid_sources)}")

    deduplicated: list[str] = []
    for source in requested_sources:
        if source not in deduplicated:
            deduplicated.append(source)
    return deduplicated


def _ensure_required_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure schema columns exist and cast standard dtypes where possible."""

    working = df.copy()

    for column in SCHEMA_COLUMNS:
        if column not in working.columns:
            working[column] = pd.NA

    for column in ("inclusion_in_topic_model", "needs_manual_check"):
        if column in working.columns:
            working[column] = (
                working[column]
                .fillna(False)
                .astype("bool")
            )

    if "year" in working.columns:
        working["year"] = pd.to_numeric(working["year"], errors="coerce").astype("Int64")

    extra_columns = [column for column in working.columns if column not in SCHEMA_COLUMNS]
    ordered_columns = list(SCHEMA_COLUMNS) + sorted(extra_columns)
    working = working.reindex(columns=ordered_columns)

    for column, dtype in SCHEMA_DTYPES.items():
        if column == "year":
            continue
        try:
            if dtype == "bool":
                continue
            working[column] = working[column].astype(dtype)
        except Exception:
            logger.warning("Could not cast column %s to %s.", column, dtype)

    return working


def _write_dataframe(df: pd.DataFrame, output_path: str) -> None:
    """Write a DataFrame to CSV after ensuring the parent directory exists."""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)


if __name__ == "__main__":
    raise SystemExit(main())
