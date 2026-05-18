"""Topic models reveal statistical patterns in word co-occurrence.
They do not discover objective meanings. Topics must be interpreted
by researchers. The number of topics is a modelling choice that
should be justified by perplexity curves and stability checks,
not treated as ground truth."""

from __future__ import annotations

import logging
import os
import pickle
import sys
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import LatentDirichletAllocation
from sklearn.feature_extraction.text import CountVectorizer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    LDA_MAX_ITER,
    LDA_TOPICS_COMBINED,
    LDA_TOPICS_NEW,
    LDA_TOPICS_OLD,
    OUTPUTS_FIGURES,
    OUTPUTS_MODELS,
    OUTPUTS_REPORTS,
    OUTPUTS_TABLES,
)
from utils import schema as schema_utils  # noqa: E402
from analysis.preprocessing_for_lda import create_document_term_matrix  # noqa: E402

logger = logging.getLogger(__name__)


def fit_lda_model(
    texts: list[str],
    n_topics: int,
    random_state: int = 42,
    max_iter: int | None = None,
) -> tuple[LatentDirichletAllocation, CountVectorizer, np.ndarray, Any]:
    """Fit an sklearn LDA model and return model plus related matrices."""

    if not texts:
        raise ValueError("Cannot fit an LDA model on an empty text list.")

    vectorizer, dtm = create_document_term_matrix(texts)
    lda_model = LatentDirichletAllocation(
        n_components=n_topics,
        random_state=random_state,
        max_iter=LDA_MAX_ITER if max_iter is None else max_iter,
        learning_method="batch",
    )
    doc_topic_matrix = lda_model.fit_transform(dtm)
    logger.info(
        "Fitted LDA model with %s topics on %s documents.",
        n_topics,
        len(texts),
    )
    return lda_model, vectorizer, doc_topic_matrix, dtm


def calculate_perplexity_curve(
    texts: list[str],
    topic_range: list[int],
    random_state: int = 42,
    group_name: str = "group",
) -> pd.DataFrame:
    """Fit LDA models across topic counts and save the perplexity curve table."""

    rows: list[dict[str, Any]] = []
    for n_topics in topic_range:
        lda_model, _, _, dtm = fit_lda_model(
            texts=texts,
            n_topics=n_topics,
            random_state=random_state,
        )
        perplexity = float(lda_model.perplexity(dtm))
        rows.append({"n_topics": n_topics, "perplexity": perplexity})
        logger.info(
            "Calculated perplexity for group %s with %s topics: %.4f",
            group_name,
            n_topics,
            perplexity,
        )

    perplexity_df = pd.DataFrame(rows)
    # Researchers should inspect this table for the "elbow" where perplexity
    # stops decreasing sharply; that point helps justify the topic count choice.
    output_path = os.path.join(
        OUTPUTS_TABLES, f"perplexity_curve_{group_name}.csv"
    )
    _save_dataframe(perplexity_df, output_path)
    logger.info("Saved perplexity curve table to %s", output_path)
    return perplexity_df


def plot_perplexity_curve(perplexity_df: pd.DataFrame, group_name: str) -> None:
    """Plot and save the perplexity curve for one corpus group."""

    output_path = os.path.join(
        OUTPUTS_FIGURES, f"perplexity_curve_{group_name}.png"
    )
    plt.figure(figsize=(8, 5))
    plt.plot(perplexity_df["n_topics"], perplexity_df["perplexity"], marker="o")
    plt.title(f"Perplexity curve — {group_name}")
    plt.xlabel("Number of topics")
    plt.ylabel("Perplexity")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved perplexity curve figure to %s", output_path)


def get_topic_words(
    lda_model: LatentDirichletAllocation,
    vectorizer: CountVectorizer,
    group_name: str,
    top_n: int = 15,
) -> pd.DataFrame:
    """Return and save the top weighted words per topic."""

    feature_names = vectorizer.get_feature_names_out()
    rows: list[dict[str, Any]] = []

    for topic_id, topic_weights in enumerate(lda_model.components_):
        top_indices = np.argsort(topic_weights)[::-1][:top_n]
        for rank, term_index in enumerate(top_indices, start=1):
            rows.append(
                {
                    "topic_id": topic_id,
                    "rank": rank,
                    "term": feature_names[term_index],
                    "weight": float(topic_weights[term_index]),
                }
            )

    topic_words_df = pd.DataFrame(rows)
    output_path = os.path.join(OUTPUTS_TABLES, f"topic_words_{group_name}.csv")
    _save_dataframe(topic_words_df, output_path)
    logger.info("Saved topic words table to %s", output_path)
    return topic_words_df


def get_document_topics(doc_topic_matrix: np.ndarray, df: pd.DataFrame) -> pd.DataFrame:
    """Append topic probabilities and dominant-topic metadata to a DataFrame."""

    if len(df) != doc_topic_matrix.shape[0]:
        raise ValueError("Document-topic matrix row count must match DataFrame length.")

    doc_topics = df.copy().reset_index(drop=True)
    doc_topics["dominant_topic"] = np.argmax(doc_topic_matrix, axis=1).astype(int)
    doc_topics["dominant_topic_prob"] = np.max(doc_topic_matrix, axis=1).astype(float)

    for topic_id in range(doc_topic_matrix.shape[1]):
        doc_topics[f"topic_{topic_id}"] = doc_topic_matrix[:, topic_id].astype(float)

    return doc_topics


def calculate_topic_prominence(doc_topics: pd.DataFrame, group_col: str) -> pd.DataFrame:
    """Calculate topic prominence using mean probability and dominant-topic share."""

    if group_col not in doc_topics.columns:
        raise ValueError(f"Grouping column not found: {group_col}")

    topic_columns = sorted(
        [column for column in doc_topics.columns if column.startswith("topic_")],
        key=lambda value: int(value.split("_")[1]),
    )
    rows: list[dict[str, Any]] = []

    for group_value, group_df in doc_topics.groupby(group_col, dropna=False):
        n_group_docs = len(group_df)
        for topic_column in topic_columns:
            topic_id = int(topic_column.split("_")[1])
            dominant_count = int((group_df["dominant_topic"] == topic_id).sum())
            pct_dominant = (dominant_count / n_group_docs * 100.0) if n_group_docs else 0.0
            rows.append(
                {
                    "group": group_value,
                    "topic_id": topic_id,
                    "mean_probability": float(group_df[topic_column].mean()),
                    "pct_dominant": round(pct_dominant, 2),
                }
            )

    return pd.DataFrame(rows)


def plot_topic_prominence(prominence_df: pd.DataFrame, group_name: str) -> None:
    """Plot and save grouped topic-prominence bars for one model output."""

    output_path = os.path.join(
        OUTPUTS_FIGURES, f"topic_prominence_{group_name}.png"
    )

    groups = list(prominence_df["group"].astype(str).unique())
    topic_ids = sorted(prominence_df["topic_id"].unique())
    x = np.arange(len(topic_ids))
    width = 0.8 / max(len(groups), 1)

    plt.figure(figsize=(10, 6))
    for index, group in enumerate(groups):
        subset = (
            prominence_df.loc[prominence_df["group"].astype(str) == group]
            .sort_values("topic_id")
        )
        offsets = x + (index - (len(groups) - 1) / 2) * width
        plt.bar(offsets, subset["mean_probability"], width=width, label=group)

    plt.title(f"Topic prominence — {group_name}")
    plt.xlabel("Topic ID")
    plt.ylabel("Mean topic probability")
    plt.xticks(x, [str(topic_id) for topic_id in topic_ids])
    if len(groups) > 1:
        plt.legend(title="Group")
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close()
    logger.info("Saved topic prominence figure to %s", output_path)


def save_model(
    lda_model: LatentDirichletAllocation,
    vectorizer: CountVectorizer,
    group_name: str,
) -> None:
    """Save the fitted LDA model and vectorizer to disk via pickle."""

    os.makedirs(OUTPUTS_MODELS, exist_ok=True)
    model_path = os.path.join(OUTPUTS_MODELS, f"lda_{group_name}.pkl")
    vectorizer_path = os.path.join(
        OUTPUTS_MODELS, f"vectorizer_{group_name}.pkl"
    )

    with open(model_path, "wb") as handle:
        pickle.dump(lda_model, handle)
    with open(vectorizer_path, "wb") as handle:
        pickle.dump(vectorizer, handle)

    logger.info("Saved LDA model to %s", model_path)
    logger.info("Saved vectorizer to %s", vectorizer_path)


def run_topic_model_for_group(
    df: pd.DataFrame,
    group_name: str,
    n_topics: int,
    topic_range: list[int] | None = None,
) -> dict[str, Any]:
    """Run the full topic-modelling workflow for one analysis group."""

    if "lda_text" not in df.columns:
        raise ValueError("Input DataFrame must contain an lda_text column.")

    texts = df["lda_text"].fillna("").astype(str).tolist()
    lda_model, vectorizer, doc_topic_matrix, dtm = fit_lda_model(
        texts=texts,
        n_topics=n_topics,
    )

    perplexity_df: pd.DataFrame | None = None
    if topic_range is not None:
        perplexity_df = calculate_perplexity_curve(
            texts=texts,
            topic_range=topic_range,
            group_name=group_name,
        )
        plot_perplexity_curve(perplexity_df, group_name)

    topic_words_df = get_topic_words(
        lda_model=lda_model,
        vectorizer=vectorizer,
        group_name=group_name,
    )

    doc_topics_df = get_document_topics(doc_topic_matrix, df)
    doc_topics_output_path = os.path.join(
        OUTPUTS_TABLES, f"document_topics_{group_name}.csv"
    )
    _save_dataframe(doc_topics_df, doc_topics_output_path)
    logger.info("Saved document-topic assignments to %s", doc_topics_output_path)

    prominence_df = calculate_topic_prominence(doc_topics_df, group_col="product_group")
    prominence_output_path = os.path.join(
        OUTPUTS_TABLES, f"topic_prominence_{group_name}.csv"
    )
    _save_dataframe(prominence_df, prominence_output_path)
    logger.info("Saved topic prominence table to %s", prominence_output_path)

    plot_topic_prominence(prominence_df, group_name)
    save_model(lda_model, vectorizer, group_name)

    return {
        "group_name": group_name,
        "n_topics": n_topics,
        "model": lda_model,
        "vectorizer": vectorizer,
        "doc_topic_matrix": doc_topic_matrix,
        "dtm": dtm,
        "doc_topics": doc_topics_df,
        "topic_words": topic_words_df,
        "prominence": prominence_df,
        "texts": texts,
        "perplexity": perplexity_df,
    }


def run_all_topic_models(
    df: pd.DataFrame,
    n_topics_old: int | None = None,
    n_topics_new: int | None = None,
    n_topics_combined: int | None = None,
) -> dict[str, dict[str, Any]]:
    """Run old, new, and combined topic models and return all outputs."""

    old_n = LDA_TOPICS_OLD if n_topics_old is None else n_topics_old
    new_n = LDA_TOPICS_NEW if n_topics_new is None else n_topics_new
    combined_n = (
        LDA_TOPICS_COMBINED if n_topics_combined is None else n_topics_combined
    )

    results: dict[str, dict[str, Any]] = {}

    old_df = df.loc[df["product_group"] == "old_land_camera"].copy()
    new_df = df.loc[df["product_group"] == "new_polaroid_now"].copy()
    combined_df = df.loc[
        df["product_group"].isin(["old_land_camera", "new_polaroid_now"])
    ].copy()

    if not old_df.empty:
        results["old_land_camera"] = run_topic_model_for_group(
            old_df,
            group_name="old_land_camera",
            n_topics=old_n,
            topic_range=list(range(2, max(old_n + 3, 5))),
        )
    else:
        logger.warning("Skipping old_land_camera topic model because the subset is empty.")

    if not new_df.empty:
        results["new_polaroid_now"] = run_topic_model_for_group(
            new_df,
            group_name="new_polaroid_now",
            n_topics=new_n,
            topic_range=list(range(2, max(new_n + 3, 5))),
        )
    else:
        logger.warning("Skipping new_polaroid_now topic model because the subset is empty.")

    if not combined_df.empty:
        combined_result = run_topic_model_for_group(
            combined_df,
            group_name="combined",
            n_topics=combined_n,
            topic_range=list(range(2, max(combined_n + 3, 5))),
        )
        combined_note = (
            "The combined topic model is used to identify shared discourse "
            "themes across both time periods. Interpret combined topics "
            "in the context of old-vs-new differences, not as a single "
            "unified corpus."
        )
        note_path = os.path.join(OUTPUTS_REPORTS, "combined_topic_model_note.txt")
        os.makedirs(os.path.dirname(note_path), exist_ok=True)
        with open(note_path, "w", encoding="utf-8") as handle:
            handle.write(combined_note)
        logger.info("Saved combined-topic-model note to %s", note_path)
        combined_result["note"] = combined_note
        results["combined"] = combined_result
    else:
        logger.warning("Skipping combined topic model because the subset is empty.")

    return results


def _save_dataframe(df: pd.DataFrame, output_path: str) -> None:
    """Save a DataFrame to CSV while preserving column structure when empty."""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if df.empty:
        base = schema_utils.get_empty_schema()
        extra_columns = [column for column in df.columns if column not in base.columns]
        empty_frame = base.reindex(columns=list(base.columns) + extra_columns)
        empty_frame.to_csv(output_path, index=False)
        return

    df.to_csv(output_path, index=False)
