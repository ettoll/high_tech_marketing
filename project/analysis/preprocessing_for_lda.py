"""Final LDA-specific preprocessing utilities for the analysis phase."""

from __future__ import annotations

import logging
import os
import re
import sys
from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, ENGLISH_STOP_WORDS

try:
    import nltk
    from nltk.corpus import stopwords as nltk_stopwords

    try:
        nltk.data.find("corpora/stopwords")
    except LookupError:  # pragma: no cover - depends on local environment
        nltk.download("stopwords", quiet=True)
except ImportError:  # pragma: no cover - depends on local environment
    nltk = None
    nltk_stopwords = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    MIN_LDA_TOKENS,
    OUTPUTS_REPORTS,
    OUTPUTS_TABLES,
    STOPWORDS_NEW_EXTRA,
    STOPWORDS_OLD_EXTRA,
    STOPWORDS_SHARED_EXTRA,
    VECTORIZER_MAX_DF,
    VECTORIZER_MAX_FEATURES,
    VECTORIZER_MIN_DF,
)
from utils.schema import get_empty_schema  # noqa: E402

logger = logging.getLogger(__name__)
STOPWORD_CACHE: dict[tuple[str, str], set[str]] = {}
FALLBACK_DUTCH_STOPWORDS = {
    "de", "het", "een", "en", "van", "in", "op", "te", "dat", "die",
    "is", "was", "voor", "met", "aan", "als", "om", "er", "maar",
    "dan", "ook", "bij", "tot", "uit", "nog", "zijn", "haar", "hem",
    "hun", "wij", "jij", "zij", "dit", "deze", "door", "over",
}


def get_stopwords(language: str, corpus_group: str) -> set[str]:
    """Load language stopwords, add corpus-specific terms, and save the list."""

    language_key = _normalize_language(language)
    cache_key = (language_key, corpus_group)
    if cache_key in STOPWORD_CACHE:
        return STOPWORD_CACHE[cache_key]

    if nltk_stopwords is None:  # pragma: no cover - depends on local environment
        raise ImportError("NLTK stopwords are required for LDA preprocessing.")

    try:
        stopword_set = set(word.lower() for word in nltk_stopwords.words(language_key))
    except (LookupError, OSError):
        stopword_set = _fallback_stopwords(language_key)
        logger.warning(
            "NLTK stopwords for language %s are not available locally; using fallback stopwords instead.",
            language_key,
        )

    stopword_set.update(word.lower() for word in STOPWORDS_SHARED_EXTRA)

    if corpus_group == "old_land_camera":
        stopword_set.update(word.lower() for word in STOPWORDS_OLD_EXTRA)
    elif corpus_group == "new_polaroid_now":
        stopword_set.update(word.lower() for word in STOPWORDS_NEW_EXTRA)

    output_path = os.path.join(OUTPUTS_REPORTS, f"stopwords_{corpus_group}.txt")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write("\n".join(sorted(stopword_set)))

    logger.info(
        "Prepared %s stopwords for corpus_group=%s language=%s and saved to %s.",
        len(stopword_set),
        corpus_group,
        language_key,
        output_path,
    )

    STOPWORD_CACHE[cache_key] = stopword_set
    return stopword_set


def preprocess_text_for_lda(text: str, stopwords: set[str]) -> str:
    """Apply LDA-specific text preprocessing without stemming or lemmatization."""

    if not text:
        return ""

    normalized = text.lower()
    normalized = re.sub(r"https?://\S+|www\.\S+", " ", normalized)
    normalized = re.sub(r"<[^>]+>", " ", normalized)
    normalized = normalized.replace("-", " ")
    normalized = re.sub(r"[^\w\s']", " ", normalized, flags=re.UNICODE)
    normalized = normalized.replace("_", " ")

    tokens = normalized.split()
    cleaned_tokens: list[str] = []
    for token in tokens:
        if re.fullmatch(r"\d+", token):
            continue
        if len(token) < 3:
            continue
        if token in stopwords:
            continue
        cleaned_tokens.append(token)

    # Future improvement: lemmatization with spaCy
    return " ".join(cleaned_tokens)


def apply_lda_preprocessing(
    df: pd.DataFrame,
    text_col: str = "analysis_text",
) -> pd.DataFrame:
    """Create lda_text, save dropped short rows, and return the filtered frame."""

    working = df.copy()
    if text_col not in working.columns:
        raise ValueError(f"Column '{text_col}' not found in DataFrame.")

    if "language" not in working.columns:
        working["language"] = "unknown"
    if "product_group" not in working.columns:
        raise ValueError("Column 'product_group' is required for LDA preprocessing.")

    dutch_rows = working["language"].fillna("").astype(str).str.lower().isin({"nl", "dutch"})
    if dutch_rows.any():
        logger.warning(
            "Dutch rows are retained in the LDA corpus. Stopword handling uses Dutch "
            "stopwords when language='nl', but mixed-language content and noisy language "
            "labels remain a known limitation; some Dutch rows may effectively receive "
            "English-oriented filtering only."
        )

    stopword_cache_local: dict[tuple[str, str], set[str]] = {}
    lda_texts: list[str] = []

    for _, row in working.iterrows():
        language_value = str(row.get("language", "unknown"))
        product_group = str(row.get("product_group", ""))
        cache_key = (_normalize_language(language_value), product_group)
        if cache_key not in stopword_cache_local:
            stopword_cache_local[cache_key] = get_stopwords(language_value, product_group)
        stopword_set = stopword_cache_local[cache_key]
        lda_texts.append(preprocess_text_for_lda(str(row.get(text_col, "")), stopword_set))

    working["lda_text"] = lda_texts
    working["lda_token_count"] = working["lda_text"].str.split().str.len().fillna(0).astype(int)

    too_short_mask = working["lda_token_count"] < MIN_LDA_TOKENS
    dropped = working.loc[too_short_mask].copy()
    dropped_output_path = os.path.join(OUTPUTS_TABLES, "dropped_for_short_lda_text.csv")
    _save_dataframe(dropped, dropped_output_path)

    if not dropped.empty and "corpus_name" in dropped.columns:
        for corpus_name, count in dropped["corpus_name"].value_counts(dropna=False).items():
            logger.info(
                "Dropped %s rows from corpus %s for having fewer than %s LDA tokens.",
                int(count),
                corpus_name,
                MIN_LDA_TOKENS,
            )

    logger.info(
        "Dropped %s rows for short LDA text (< %s tokens).",
        len(dropped),
        MIN_LDA_TOKENS,
    )

    filtered = working.loc[~too_short_mask].copy()
    logger.info("LDA preprocessing produced %s rows.", len(filtered))
    return filtered


def create_document_term_matrix(
    texts: list[str],
    max_df: float | None = None,
    min_df: int | None = None,
    max_features: int | None = None,
):
    """Create and return a fitted CountVectorizer plus document-term matrix."""

    if not texts:
        raise ValueError("Cannot create a document-term matrix from an empty text list.")

    vectorizer = CountVectorizer(
        max_df=VECTORIZER_MAX_DF if max_df is None else max_df,
        min_df=VECTORIZER_MIN_DF if min_df is None else min_df,
        max_features=VECTORIZER_MAX_FEATURES if max_features is None else max_features,
    )
    dtm = vectorizer.fit_transform(texts)
    logger.info(
        "Created document-term matrix with shape %s and vocabulary size %s.",
        dtm.shape,
        len(vectorizer.vocabulary_),
    )
    return vectorizer, dtm


def save_vocabulary(vectorizer: CountVectorizer, output_path: str) -> None:
    """Save fitted vocabulary word/index pairs to a CSV file."""

    vocabulary_items = sorted(vectorizer.vocabulary_.items(), key=lambda item: item[1])
    vocabulary_frame = pd.DataFrame(vocabulary_items, columns=["word", "index"])
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    vocabulary_frame.to_csv(output_path, index=False)
    logger.info("Saved vocabulary with %s entries to %s.", len(vocabulary_frame), output_path)


def _normalize_language(language: str) -> str:
    """Normalize language labels to NLTK stopword language names."""

    normalized = str(language).strip().lower()
    if normalized in {"nl", "dutch"}:
        return "dutch"
    if normalized in {"en", "english"}:
        return "english"

    logger.warning(
        "Unknown language label %r encountered during LDA preprocessing; defaulting to english stopwords.",
        language,
    )
    return "english"


def _fallback_stopwords(language_key: str) -> set[str]:
    """Return a fallback stopword set when NLTK resources are unavailable."""

    if language_key == "dutch":
        return set(FALLBACK_DUTCH_STOPWORDS)
    return set(word.lower() for word in ENGLISH_STOP_WORDS)


def _save_dataframe(df: pd.DataFrame, output_path: str) -> None:
    """Save a DataFrame to CSV, preserving columns when the frame is empty."""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    if df.empty:
        base = get_empty_schema()
        extra_columns = [column for column in df.columns if column not in base.columns]
        empty_frame = base.reindex(columns=list(base.columns) + extra_columns)
        empty_frame.to_csv(output_path, index=False)
        return

    df.to_csv(output_path, index=False)
