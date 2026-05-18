"""Topic-model stability checks based on top-word overlap across seeds."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    LDA_BASELINE_SEED,
    LDA_MAX_ITER,
    LDA_STABILITY_SEEDS,
    OUTPUTS_REPORTS,
    OUTPUTS_TABLES,
)
from utils import schema as schema_utils  # noqa: E402

logger = logging.getLogger(__name__)
_FITTED_MODELS_BY_SEED: dict[int, LatentDirichletAllocation] = {}


def fit_lda_single_seed(
    texts: list[str],
    n_topics: int,
    seed: int,
    vectorizer: CountVectorizer,
) -> np.ndarray:
    """Fit one LDA model with a fixed vocabulary and return doc-topic scores."""

    if not texts:
        raise ValueError("Cannot fit topic stability model on an empty text list.")

    dtm = vectorizer.transform(texts)
    lda_model = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=seed,
        max_iter=LDA_MAX_ITER,
        learning_method="batch",
    )
    doc_topic_matrix = lda_model.fit_transform(dtm)
    _FITTED_MODELS_BY_SEED[seed] = lda_model
    logger.info(
        "Fitted stability LDA model for seed %s with %s topics.",
        seed,
        n_topics,
    )
    return doc_topic_matrix


def get_top_words_per_topic(
    lda_model: LatentDirichletAllocation,
    vectorizer: CountVectorizer,
    top_n: int = 15,
) -> dict[int, set[str]]:
    """Return the top-N words per topic as sets for overlap comparisons."""

    feature_names = vectorizer.get_feature_names_out()
    topic_words: dict[int, set[str]] = {}

    for topic_id, topic_weights in enumerate(lda_model.components_):
        top_indices = np.argsort(topic_weights)[::-1][:top_n]
        topic_words[topic_id] = {feature_names[index] for index in top_indices}

    return topic_words


def jaccard_similarity(set_a: set[str], set_b: set[str]) -> float:
    """Compute the standard Jaccard similarity between two sets."""

    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    if not union:
        return 0.0
    return len(set_a & set_b) / len(union)


def match_topics_greedy(
    baseline_topics: dict[int, set[str]],
    other_topics: dict[int, set[str]],
) -> dict[int, int]:
    """Greedily match baseline topics to the most similar other topics."""

    candidate_pairs: list[tuple[float, int, int]] = []
    for baseline_topic_id, baseline_words in baseline_topics.items():
        for other_topic_id, other_words in other_topics.items():
            similarity = jaccard_similarity(baseline_words, other_words)
            candidate_pairs.append((similarity, baseline_topic_id, other_topic_id))

    candidate_pairs.sort(key=lambda item: item[0], reverse=True)
    matches: dict[int, int] = {}
    used_other_topics: set[int] = set()

    for _, baseline_topic_id, other_topic_id in candidate_pairs:
        if baseline_topic_id in matches or other_topic_id in used_other_topics:
            continue
        matches[baseline_topic_id] = other_topic_id
        used_other_topics.add(other_topic_id)

    return matches


def run_stability_check(
    texts: list[str],
    n_topics: int,
    seeds: list[int],
    vectorizer: CountVectorizer,
    group_name: str,
) -> pd.DataFrame:
    """Run Jaccard-based topic stability checks against the baseline seed."""

    _FITTED_MODELS_BY_SEED.clear()

    baseline_seed = LDA_BASELINE_SEED
    baseline_doc_topics = fit_lda_single_seed(
        texts=texts,
        n_topics=n_topics,
        seed=baseline_seed,
        vectorizer=vectorizer,
    )
    _ = baseline_doc_topics
    baseline_model = _FITTED_MODELS_BY_SEED[baseline_seed]
    baseline_topics = get_top_words_per_topic(baseline_model, vectorizer)

    rows: list[dict[str, Any]] = []
    comparison_seeds = [seed for seed in seeds if seed != baseline_seed]

    for seed in comparison_seeds:
        fit_lda_single_seed(
            texts=texts,
            n_topics=n_topics,
            seed=seed,
            vectorizer=vectorizer,
        )
        other_model = _FITTED_MODELS_BY_SEED[seed]
        other_topics = get_top_words_per_topic(other_model, vectorizer)
        matches = match_topics_greedy(baseline_topics, other_topics)

        for baseline_topic_id, matched_topic_id in matches.items():
            baseline_words = baseline_topics[baseline_topic_id]
            other_words = other_topics[matched_topic_id]
            similarity = jaccard_similarity(baseline_words, other_words)
            rows.append(
                {
                    "seed": seed,
                    "baseline_topic_id": baseline_topic_id,
                    "matched_topic_id": matched_topic_id,
                    "jaccard_similarity": round(float(similarity), 4),
                    "top_words_baseline": ", ".join(sorted(baseline_words)),
                    "top_words_other": ", ".join(sorted(other_words)),
                    "mean_jaccard_across_seeds": pd.NA,
                    "min_jaccard": pd.NA,
                    "max_jaccard": pd.NA,
                }
            )

    detail_df = pd.DataFrame(rows)
    summary_rows: list[dict[str, Any]] = []
    if not detail_df.empty:
        for baseline_topic_id, group_df in detail_df.groupby("baseline_topic_id"):
            summary_rows.append(
                {
                    "seed": "summary",
                    "baseline_topic_id": baseline_topic_id,
                    "matched_topic_id": pd.NA,
                    "jaccard_similarity": pd.NA,
                    "top_words_baseline": group_df["top_words_baseline"].iloc[0],
                    "top_words_other": "",
                    "mean_jaccard_across_seeds": round(
                        float(group_df["jaccard_similarity"].mean()), 4
                    ),
                    "min_jaccard": round(
                        float(group_df["jaccard_similarity"].min()), 4
                    ),
                    "max_jaccard": round(
                        float(group_df["jaccard_similarity"].max()), 4
                    ),
                }
            )

    summary_df = pd.DataFrame(summary_rows)
    if detail_df.empty:
        stability_df = summary_df.copy()
    elif summary_df.empty:
        stability_df = detail_df.copy()
    else:
        stability_df = pd.concat(
            [detail_df, summary_df],
            ignore_index=True,
            sort=False,
        )

    output_path = os.path.join(
        OUTPUTS_TABLES, f"topic_stability_{group_name}.csv"
    )
    _save_dataframe(stability_df, output_path)
    logger.info("Saved topic stability table to %s", output_path)
    return stability_df


def interpret_stability(stability_df: pd.DataFrame, group_name: str) -> str:
    """Create, append, and return a human-readable stability interpretation."""

    summary_df = stability_df.loc[
        stability_df["seed"].astype(str) == "summary"
    ].copy()
    if summary_df.empty:
        note = (
            f"{group_name}: no stability comparison rows were available. "
            "Unable to interpret topic stability."
        )
    else:
        overall_mean = float(summary_df["mean_jaccard_across_seeds"].mean())
        if overall_mean >= 0.5:
            label = "stable"
        elif overall_mean >= 0.3:
            label = "moderately stable"
        else:
            label = "unstable — consider adjusting n_topics"

        note = (
            f"{group_name}: topic model is {label} "
            f"(mean Jaccard across topics = {overall_mean:.3f})."
        )

    output_path = os.path.join(OUTPUTS_REPORTS, "topic_stability_notes.txt")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "a", encoding="utf-8") as handle:
        handle.write(note + "\n")

    logger.info("Appended topic stability note to %s", output_path)
    return note


def run_topic_stability_checks(models_dict: dict[str, dict[str, Any]]) -> None:
    """Run stability checks for every model bundle returned by run_all_topic_models."""

    for group_name, model_bundle in models_dict.items():
        texts = model_bundle.get("texts", [])
        n_topics = int(model_bundle.get("n_topics", 0))
        vectorizer = model_bundle.get("vectorizer")

        if not texts or n_topics <= 0 or vectorizer is None:
            logger.warning(
                "Skipping topic stability check for %s due to missing texts, topic count, or vectorizer.",
                group_name,
            )
            continue

        stability_df = run_stability_check(
            texts=texts,
            n_topics=n_topics,
            seeds=LDA_STABILITY_SEEDS,
            vectorizer=vectorizer,
            group_name=group_name,
        )
        interpretation = interpret_stability(stability_df, group_name)
        logger.info("Stability interpretation for %s: %s", group_name, interpretation)


def _save_dataframe(df: pd.DataFrame, output_path: str) -> None:
    """Save a DataFrame to CSV while preserving columns when empty."""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if df.empty:
        base = schema_utils.get_empty_schema()
        extra_columns = [column for column in df.columns if column not in base.columns]
        empty_frame = base.reindex(columns=list(base.columns) + extra_columns)
        empty_frame.to_csv(output_path, index=False)
        return

    df.to_csv(output_path, index=False)
