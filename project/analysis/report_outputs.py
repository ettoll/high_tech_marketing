"""Report-oriented output helpers for the Block 1 write-up."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import OUTPUTS_REPORTS  # noqa: E402

logger = logging.getLogger(__name__)


def create_topic_label_template(topic_words_csv: str, output_path: str) -> None:
    """Create a researcher-facing topic-label template from topic words."""

    try:
        topic_words = pd.read_csv(topic_words_csv)
    except Exception as exc:
        logger.error("Could not load topic words CSV %s: %s", topic_words_csv, exc)
        return

    required_columns = {"topic_id", "rank", "term", "weight"}
    missing_columns = required_columns - set(topic_words.columns)
    if missing_columns:
        logger.error(
            "Topic label template could not be created because columns are missing in %s: %s",
            topic_words_csv,
            ", ".join(sorted(missing_columns)),
        )
        return

    topic_words = topic_words.sort_values(["topic_id", "rank"]).copy()
    top_words = (
        topic_words.groupby("topic_id")["term"]
        .apply(lambda values: ", ".join(values.astype(str).head(15)))
        .reset_index(name="top_15_words")
    )
    template = top_words.copy()
    template["preliminary_label"] = ""
    template["final_label"] = ""
    template["value_dimension"] = ""
    template["notes"] = ""

    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    comment_line = (
        "# Topic labels must be assigned by researchers. "
        "These labels are not produced by the algorithm.\n"
    )
    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(comment_line)
        template.to_csv(handle, index=False)

    logger.info("Saved topic label template to %s", output_path)


def create_methodology_notes() -> None:
    """Write report-ready methodology notes for the Block 1 report."""

    output_path = os.path.join(OUTPUTS_REPORTS, "methodology_notes.txt")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    notes = """DATA SOURCES
- LOC Chronicling America: historical US newspapers, OCR text, free API, 1948–1975.
- Internet Archive: supplementary historical consumer media, OCR text, 1948–1975. Not direct customer reviews.
- Delpher/KB: historical Dutch newspapers, manual export workflow. Full text limited by API access restrictions.
- Reddit (PRAW): current public discourse, posts and comments, 2020–present.
- MediaMarkt NL: current Dutch retailer, product page metadata only. Reviews not collectible (dynamic loading).
- Polaroid official page: official brand claims only. NOT independent customer opinion. Excluded from topic model.

SAMPLING LIMITATIONS
- Historical sources are not equivalent to customer reviews. LOC and Internet Archive capture public/media discourse, not verified purchase opinions.
- Reddit overrepresents engaged, English-speaking users.
- Platform bias: each source has its own voice and audience.
- OCR noise in historical texts may introduce term errors.
- Dutch corpus limited by Delpher API access. May be too small for separate reliable topic modelling.
- Amazon reviews were not collected: no legal API access available.

PREPROCESSING CHOICES
- Initial cleaning: HTML removal, whitespace normalization, encoding fixes, applied to all sources.
- LDA preprocessing: additional stopword removal, lowercasing, removal of short tokens, no stemming.
- Stemming was excluded to preserve topic interpretability.
- Separate stopword lists for old and new corpus to preserve product-name signals.

TOPIC MODELLING CHOICES
- Algorithm: sklearn LatentDirichletAllocation.
- Number of topics chosen by inspecting perplexity curves.
- Three separate models: old, new, combined.
- Combined model for cross-period theme identification only.
- Stability checked using Jaccard similarity across 5 random seeds.
- Topics require human interpretation. Labels are researcher-assigned.

VALUE TRIAD OPERATIONALIZATION
- Dictionary-based approach. Top-down. Not ground truth.
- Terms chosen to reflect quality, price, service/experience.
- Generic words excluded to reduce false positives.
- Scores are indicators. Absence of a term ≠ absence of the concept.

OLD VS NEW COMPARISON
- Historical and modern sources are structurally different. Direct comparison must be made cautiously.
- Statistical tests used: chi-square for topic distributions, Mann-Whitney for value triad scores.
- Effect sizes and practical significance should be discussed alongside p-values.
"""

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(notes)

    logger.info("Saved methodology notes to %s", output_path)


def create_block1_results_outline() -> None:
    """Write a Markdown outline for the Block 1 empirical results section."""

    output_path = os.path.join(OUTPUTS_REPORTS, "block1_results_outline.md")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    outline = """# Block 1: Empirical Text-Mining Results

## 1. Sample selection and data sources
[Guidance: describe each source, selection criteria, date range, number of documents collected, language, why each source was chosen or excluded from the topic model]

## 2. Representativeness and sampling limitations
[Guidance: discuss platform bias, OCR noise, Dutch corpus size, absence of Amazon reviews, historical vs modern source types]

## 3. Pre-processing steps
[Guidance: describe initial cleaning, LDA preprocessing, stopword lists, no stemming decision, token filters]

## 4. Descriptive corpus statistics
[Guidance: insert corpus_overview table, year distribution table, word count statistics, top terms table]

## 5. Topic modelling results
[Guidance: report topic words per model, assign topic labels, show topic prominence figures, interpret each topic]

## 6. Topic model stability
[Guidance: report Jaccard similarity results, state whether topics are stable, discuss what instability means]

## 7. Customer value triad
[Guidance: show value triad figures by product group and corpus, compare quality/price/service shares old vs new]

## 8. Old vs new statistical comparison
[Guidance: report chi-square and Mann-Whitney results, interpret p-values in plain language, note sample size caveats]

## 9. Limitations
[Guidance: consolidate all methodological limitations here, be honest about what the analysis can and cannot claim]

## 10. Key insights for Block 2
[Guidance: summarize 3–5 concrete insights about perceived value, pricing perception, and brand positioning that will feed into the pricing and branding strategy analysis]
"""

    with open(output_path, "w", encoding="utf-8") as handle:
        handle.write(outline)

    logger.info("Saved Block 1 results outline to %s", output_path)
