"""Relevance filtering rules for historical and contemporary corpora."""

from __future__ import annotations

import logging
import re

import pandas as pd

from config import NEW_EXCLUDE_TERMS, OLD_FALLBACK_TERMS, OLD_PRIMARY_TERMS

logger = logging.getLogger(__name__)


def contains_exact_term(text: str, terms: list[str]) -> bool:
    """Return True when any whole search phrase appears in text."""

    if not text:
        return False

    for term in terms:
        pattern = re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", flags=re.IGNORECASE)
        if pattern.search(text):
            return True
    return False


def contains_fallback_term(text: str) -> bool:
    """Return True when the text mentions both Land Camera and Polaroid."""

    if not text:
        return False

    return bool(
        re.search(r"land camera", text, flags=re.IGNORECASE)
        and re.search(r"polaroid", text, flags=re.IGNORECASE)
    )


def mentions_other_model(text: str, exclude_terms: list[str]) -> bool:
    """Return True when any excluded Polaroid model is mentioned."""

    if not text:
        return False

    lowered = text.lower()
    return any(term.lower() in lowered for term in exclude_terms)


def apply_relevance_filter(df: pd.DataFrame) -> pd.DataFrame:
    """Apply rule-based relevance decisions while retaining all rows."""

    updated = df.copy()

    if "needs_manual_check" not in updated.columns:
        updated["needs_manual_check"] = False
    if "exclusion_reason" not in updated.columns:
        updated["exclusion_reason"] = None
    if "inclusion_in_topic_model" not in updated.columns:
        updated["inclusion_in_topic_model"] = True

    for index, row in updated.iterrows():
        text = _clean_text(row.get("raw_text"))
        product_group = row.get("product_group")

        if product_group == "old_land_camera":
            primary_match = contains_exact_term(text, OLD_PRIMARY_TERMS)
            fallback_match = contains_fallback_term(text) or contains_exact_term(
                text, OLD_FALLBACK_TERMS
            )

            if primary_match:
                updated.at[index, "exclusion_reason"] = None
                updated.at[index, "inclusion_in_topic_model"] = True
            elif fallback_match:
                updated.at[index, "needs_manual_check"] = True
                updated.at[index, "exclusion_reason"] = None
                updated.at[index, "inclusion_in_topic_model"] = True
            else:
                updated.at[index, "exclusion_reason"] = "no_old_product_match"
                updated.at[index, "inclusion_in_topic_model"] = False

        elif product_group == "new_polaroid_now":
            mentions_now = bool(
                re.search(r"\bpolaroid now\b(?!\+)", text, flags=re.IGNORECASE)
            )
            if not mentions_now:
                updated.at[index, "exclusion_reason"] = "no_polaroid_now_match"
                updated.at[index, "inclusion_in_topic_model"] = False
            else:
                updated.at[index, "exclusion_reason"] = None
                updated.at[index, "inclusion_in_topic_model"] = True
                if mentions_other_model(text, NEW_EXCLUDE_TERMS):
                    updated.at[index, "needs_manual_check"] = True

    logger.info("Applied relevance filter to %s rows.", len(updated))
    return updated


def _clean_text(value: object) -> str:
    """Convert a value to a stripped string."""

    if value is None or pd.isna(value):
        return ""
    return str(value).strip()
