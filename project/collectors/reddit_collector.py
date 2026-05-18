"""Collector for current Polaroid Now discourse on Reddit via PRAW."""

from __future__ import annotations

import hashlib
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

try:
    import praw
except ImportError:  # pragma: no cover - depends on local environment
    praw = None

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (  # noqa: E402
    DATA_INTERIM,
    DATA_RAW,
    FULL_MAX_RESULTS_PER_QUERY,
    NEW_EXCLUDE_TERMS,
    NEW_PRIMARY_TERMS,
    REDDIT_MIN_COMMENT_LENGTH,
    REDDIT_SUBREDDITS,
    TEST_MAX_RESULTS_PER_QUERY,
)
from utils.schema import get_empty_schema, validate_row  # noqa: E402

RATE_LIMIT_SECONDS = 1.0
AUTHOR_HASH_COLUMN = "author_hash"
EXTRA_REDDIT_QUERIES = [
    "Polaroid Now review",
    "Polaroid Now worth it",
    "Polaroid Now expensive",
    "Polaroid Now film cost",
]
EVALUATIVE_KEYWORDS = (
    "review",
    "worth",
    "expensive",
    "film cost",
    "cost",
    "price",
    "pricing",
    "opinion",
    "thoughts",
    "experience",
    "recommend",
    "quality",
    "good",
    "bad",
    "problem",
    "issue",
    "buy",
    "buying",
)

logger = logging.getLogger(__name__)


def get_reddit_client() -> praw.Reddit:
    """Build and return an authenticated read-only PRAW client."""

    if praw is None:  # pragma: no cover - depends on local environment
        raise ImportError("The 'praw' package is required. Install it with 'pip install praw'.")

    required_vars = (
        "REDDIT_CLIENT_ID",
        "REDDIT_CLIENT_SECRET",
        "REDDIT_USER_AGENT",
    )
    missing_vars = [name for name in required_vars if not os.environ.get(name)]
    if missing_vars:
        missing_text = ", ".join(missing_vars)
        raise EnvironmentError(
            f"Missing required Reddit environment variables: {missing_text}"
        )

    reddit = praw.Reddit(
        client_id=os.environ["REDDIT_CLIENT_ID"],
        client_secret=os.environ["REDDIT_CLIENT_SECRET"],
        user_agent=os.environ["REDDIT_USER_AGENT"],
    )
    reddit.read_only = True
    return reddit


def search_subreddit(
    reddit: praw.Reddit,
    subreddit_name: str,
    query: str,
    max_results: int,
) -> list[Any]:
    """Search one subreddit for matching submissions and respect rate limits."""

    try:
        subreddit = reddit.subreddit(subreddit_name)
        results = list(
            subreddit.search(query, sort="relevance", limit=max_results)
        )
        logger.info(
            "Reddit search complete for r/%s query %r: %s submissions returned.",
            subreddit_name,
            query,
            len(results),
        )
        return results
    finally:
        time.sleep(RATE_LIMIT_SECONDS)


def is_relevant_post(submission: Any) -> tuple[bool, str]:
    """Return whether a Reddit submission should be kept, excluded, or flagged."""

    title = _clean_text(getattr(submission, "title", ""))
    selftext = _clean_text(getattr(submission, "selftext", ""))
    combined_text = f"{title}\n{selftext}".strip()
    lower_combined = combined_text.lower()
    lower_title = title.lower()

    if selftext in {"[deleted]", "[removed]"}:
        return False, "deleted_or_removed_post"

    mentions_plain_now = bool(re.search(r"\bpolaroid now\b(?!\+)", lower_combined))
    title_mentions_now_plus = "polaroid now+" in lower_title

    mentioned_other_models = [
        model for model in NEW_EXCLUDE_TERMS if model.lower() in lower_combined
    ]

    if title_mentions_now_plus:
        return True, "manual_check_now_plus_title"

    sale_markers = ("selling", "for sale", "$", "€")
    has_sale_marker = any(marker in lower_title for marker in sale_markers)
    has_evaluative_content = any(
        keyword in lower_combined for keyword in EVALUATIVE_KEYWORDS
    )
    if has_sale_marker and not has_evaluative_content:
        return False, "sale_listing_without_evaluation"

    if mentioned_other_models and not mentions_plain_now:
        return False, "excluded_other_polaroid_model"

    if mentions_plain_now and mentioned_other_models:
        return True, "manual_check_model_comparison"

    return True, ""


def normalize_submission(
    submission: Any,
    query_used: str,
    doc_counter: int,
) -> dict[str, Any]:
    """Normalize a PRAW submission into the shared schema plus author hash."""

    is_relevant, reason = is_relevant_post(submission)
    title = _clean_text(getattr(submission, "title", ""))
    selftext = _clean_text(getattr(submission, "selftext", ""))
    raw_text = f"{title}\n{selftext}".strip() if selftext else title
    published_at = _utc_iso_from_timestamp(getattr(submission, "created_utc", None))

    needs_manual_check = bool(reason) and is_relevant
    exclusion_reason = None if is_relevant else reason
    inclusion_in_topic_model = is_relevant
    notes = reason if needs_manual_check else None

    row: dict[str, Any] = {
        "doc_id": f"new_public_reddit_{doc_counter}",
        "product_group": "new_polaroid_now",
        "corpus_name": "new_public_reddit",
        "source_type": "reddit_post",
        "country_market": "international",
        "language": "en",
        "year": _year_from_timestamp(getattr(submission, "created_utc", None)),
        "date_published": published_at,
        "title": title or None,
        "url": f"https://reddit.com{getattr(submission, 'permalink', '')}",
        "search_query_used": query_used,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_text": raw_text or None,
        "clean_text": None,
        "inclusion_in_topic_model": inclusion_in_topic_model,
        "needs_manual_check": needs_manual_check,
        "exclusion_reason": exclusion_reason,
        "notes": notes,
        AUTHOR_HASH_COLUMN: _hash_author(getattr(submission, "author", None)),
    }

    return row


def normalize_comment(
    comment: Any,
    parent_url: str,
    query_used: str,
    doc_counter: int,
) -> dict[str, Any] | None:
    """Normalize a top-level Reddit comment into the shared schema."""

    body = _clean_text(getattr(comment, "body", ""))
    if body in {"[deleted]", "[removed]"}:
        return None
    if len(body) < REDDIT_MIN_COMMENT_LENGTH:
        return None

    published_at = _utc_iso_from_timestamp(getattr(comment, "created_utc", None))
    row: dict[str, Any] = {
        "doc_id": f"new_public_reddit_{doc_counter}",
        "product_group": "new_polaroid_now",
        "corpus_name": "new_public_reddit",
        "source_type": "reddit_comment",
        "country_market": "international",
        "language": "en",
        "year": _year_from_timestamp(getattr(comment, "created_utc", None)),
        "date_published": published_at,
        "title": None,
        "url": f"{parent_url.rstrip('/')}/_/{getattr(comment, 'id', '')}",
        "search_query_used": query_used,
        "retrieved_at": datetime.now(timezone.utc).isoformat(),
        "raw_text": body,
        "clean_text": None,
        "inclusion_in_topic_model": True,
        "needs_manual_check": False,
        "exclusion_reason": None,
        "notes": None,
        AUTHOR_HASH_COLUMN: _hash_author(getattr(comment, "author", None)),
    }

    return row


def run_reddit_collection(test_mode: bool = True) -> None:
    """Collect Reddit posts and top-level comments for Polaroid Now discourse."""

    reddit = get_reddit_client()
    max_results = (
        TEST_MAX_RESULTS_PER_QUERY if test_mode else FULL_MAX_RESULTS_PER_QUERY
    )
    raw_csv_path = Path(DATA_RAW) / "reddit" / "reddit_raw.csv"
    filtered_csv_path = Path(DATA_INTERIM) / "reddit_filtered.csv"

    queries = _deduplicate_preserve_order(list(NEW_PRIMARY_TERMS) + EXTRA_REDDIT_QUERIES)
    all_rows: list[dict[str, Any]] = []
    doc_counter = 1

    logger.info(
        "Starting Reddit collection across %s subreddits and %s queries; test_mode=%s; max_results_per_query=%s.",
        len(REDDIT_SUBREDDITS),
        len(queries),
        test_mode,
        max_results,
    )

    for subreddit_name in REDDIT_SUBREDDITS:
        for query in queries:
            logger.info("Searching r/%s for query %r.", subreddit_name, query)
            submissions = search_subreddit(
                reddit=reddit,
                subreddit_name=subreddit_name,
                query=query,
                max_results=max_results,
            )

            for submission in submissions:
                try:
                    post_row = normalize_submission(
                        submission=submission,
                        query_used=query,
                        doc_counter=doc_counter,
                    )
                    doc_counter += 1

                    warnings = validate_row(post_row)
                    if warnings:
                        logger.warning(
                            "Validation warnings for %s: %s",
                            post_row["doc_id"],
                            "; ".join(warnings),
                        )

                    all_rows.append(post_row)

                    if post_row["exclusion_reason"] is not None:
                        continue

                    submission.comments.replace_more(limit=0)
                    parent_url = post_row["url"]

                    for comment in submission.comments:
                        comment_row = normalize_comment(
                            comment=comment,
                            parent_url=parent_url,
                            query_used=query,
                            doc_counter=doc_counter,
                        )
                        if comment_row is None:
                            continue

                        doc_counter += 1
                        warnings = validate_row(comment_row)
                        if warnings:
                            logger.warning(
                                "Validation warnings for %s: %s",
                                comment_row["doc_id"],
                                "; ".join(warnings),
                            )

                        all_rows.append(comment_row)
                except Exception as exc:  # pragma: no cover - depends on PRAW/network
                    submission_id = getattr(submission, "id", "<unknown>")
                    logger.error(
                        "Failed to process submission %s from r/%s for query %r: %s",
                        submission_id,
                        subreddit_name,
                        query,
                        exc,
                    )
                    continue

    deduplicated_rows = _deduplicate_rows_by_url(all_rows)
    filtered_rows = [
        row for row in deduplicated_rows if row.get("exclusion_reason") is None
    ]

    _write_reddit_rows(raw_csv_path, deduplicated_rows)
    _write_reddit_rows(filtered_csv_path, filtered_rows)

    posts_collected = sum(
        1 for row in deduplicated_rows if row.get("source_type") == "reddit_post"
    )
    comments_collected = sum(
        1 for row in deduplicated_rows if row.get("source_type") == "reddit_comment"
    )
    excluded_count = sum(
        1 for row in deduplicated_rows if row.get("exclusion_reason") is not None
    )
    flagged_count = sum(
        1 for row in deduplicated_rows if bool(row.get("needs_manual_check"))
    )

    summary = (
        "Reddit collection complete. "
        f"Subreddits searched: {len(REDDIT_SUBREDDITS)}. "
        f"Posts collected: {posts_collected}. "
        f"Comments collected: {comments_collected}. "
        f"Excluded: {excluded_count}. "
        f"Flagged for manual check: {flagged_count}."
    )
    logger.info(summary)
    print(summary)


def _hash_author(author: Any) -> str | None:
    """Hash a Reddit author name with SHA-256 and return the first 12 chars."""

    if author is None:
        return None

    author_name = _clean_text(getattr(author, "name", ""))
    if not author_name:
        return None

    return hashlib.sha256(author_name.encode("utf-8")).hexdigest()[:12]


def _clean_text(value: Any) -> str:
    """Convert a Reddit field to a stripped string."""

    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _utc_iso_from_timestamp(timestamp: Any) -> str | None:
    """Convert a Unix timestamp to an ISO UTC datetime string."""

    if timestamp is None:
        return None

    try:
        return datetime.fromtimestamp(float(timestamp), tz=timezone.utc).isoformat()
    except (TypeError, ValueError, OSError):
        return None


def _year_from_timestamp(timestamp: Any) -> int | pd.NA:
    """Extract the UTC year from a Unix timestamp."""

    iso_value = _utc_iso_from_timestamp(timestamp)
    if not iso_value:
        return pd.NA
    return int(iso_value[:4])


def _deduplicate_preserve_order(values: list[str]) -> list[str]:
    """De-duplicate a list while preserving first-seen order."""

    seen: set[str] = set()
    deduplicated: list[str] = []

    for value in values:
        if value in seen:
            continue
        seen.add(value)
        deduplicated.append(value)

    return deduplicated


def _deduplicate_rows_by_url(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deduplicate rows by exact URL, preserving first-seen order."""

    seen_urls: set[str] = set()
    deduplicated_rows: list[dict[str, Any]] = []

    for row in rows:
        url = _clean_text(row.get("url"))
        if not url or url in seen_urls:
            continue
        seen_urls.add(url)
        deduplicated_rows.append(row)

    return deduplicated_rows


def _write_reddit_rows(filepath: Path, rows: list[dict[str, Any]]) -> None:
    """Write Reddit rows using schema columns plus author hash."""

    schema_frame = get_empty_schema()
    column_order = list(schema_frame.columns) + [AUTHOR_HASH_COLUMN]

    if rows:
        frame = pd.DataFrame(rows).reindex(columns=column_order)
        frame["year"] = frame["year"].astype("Int64")
        frame["inclusion_in_topic_model"] = frame["inclusion_in_topic_model"].fillna(
            False
        ).astype(bool)
        frame["needs_manual_check"] = frame["needs_manual_check"].fillna(False).astype(
            bool
        )
    else:
        frame = schema_frame.reindex(columns=column_order)

    filepath.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(filepath, index=False)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    run_reddit_collection()
