"""Collector for the static MediaMarkt NL Polaroid Now product page."""

from __future__ import annotations

import json
import logging
import os
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import requests
from bs4 import BeautifulSoup

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import DATA_RAW  # noqa: E402
from utils.schema import get_empty_schema, validate_row  # noqa: E402

DEFAULT_MEDIAMARKT_URL = (
    "https://www.mediamarkt.nl/nl/product/"
    "_polaroid-now-generation-3-coral-instant-camera-coral-1880313.html"
)
REQUEST_TIMEOUT_SECONDS = 10
REQUEST_DELAY_SECONDS = 2.0
USER_AGENT = "MOT133A-research-pipeline/1.0 (university research project)"

logger = logging.getLogger(__name__)


def fetch_product_page(url: str) -> str | None:
    """Fetch the static HTML for one MediaMarkt product page."""

    headers = {"User-Agent": USER_AGENT}

    try:
        response = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        logger.info("Fetched MediaMarkt product page: %s", url)
        return response.text
    except requests.RequestException as exc:
        logger.error("Failed to fetch MediaMarkt product page %s: %s", url, exc)
        return None
    finally:
        time.sleep(REQUEST_DELAY_SECONDS)


def parse_product_page(html: str, url: str) -> dict[str, Any] | None:
    """Parse static MediaMarkt product details from HTML without reviews."""

    try:
        soup = BeautifulSoup(html, "html.parser")
        product_json = _find_product_json_ld(soup)
        title = _parse_title(soup, product_json)
        price = _parse_price(soup, product_json)
        aggregate_rating = _parse_rating(soup, product_json)
        description = _parse_description(soup, product_json)
        specifications = _parse_specifications(soup)

        if not any([title, price, description, specifications]):
            logger.error("MediaMarkt parsing returned no usable content for %s", url)
            return None

        parsed = {
            "title": title,
            "price": price,
            "aggregate_rating": aggregate_rating,
            "description": description,
            "specifications": specifications,
            "url": url,
        }
        logger.info("Parsed MediaMarkt product page successfully: %s", url)
        return parsed
    except Exception as exc:
        logger.error("Failed to parse MediaMarkt product page %s: %s", url, exc)
        return None


def normalize_mediamarkt_record(parsed: dict[str, Any], url: str) -> dict[str, Any]:
    """Map parsed MediaMarkt product content to the unified schema."""

    description = _clean_text(parsed.get("description"))
    specifications = parsed.get("specifications") or {}
    specs_text = _format_specifications(specifications)
    raw_text = "\n\n".join(part for part in (description, specs_text) if part).strip()
    retrieved_at = datetime.now(timezone.utc).isoformat()

    notes_parts = ["reviews_not_collected_dynamic_loading"]
    price = _clean_text(parsed.get("price"))
    rating = _clean_text(parsed.get("aggregate_rating"))
    if price:
        notes_parts.append(f"price={price}")
    if rating:
        notes_parts.append(f"aggregate_rating={rating}")

    row: dict[str, Any] = {
        "doc_id": "new_public_mediamarkt_1",
        "product_group": "new_polaroid_now",
        "corpus_name": "new_public_mediamarkt",
        "source_type": "product_page",
        "country_market": "NL",
        "language": "nl",
        "year": datetime.now(timezone.utc).year,
        "date_published": None,
        "title": _clean_text(parsed.get("title")) or "Polaroid Now",
        "url": url,
        "search_query_used": "Polaroid Now",
        "retrieved_at": retrieved_at,
        "raw_text": raw_text or None,
        "clean_text": None,
        "inclusion_in_topic_model": False,
        "needs_manual_check": not bool(raw_text),
        "exclusion_reason": "brand_claim_product_page",
        "notes": " | ".join(notes_parts),
    }

    return row


def run_mediamarkt_collection(url: str = DEFAULT_MEDIAMARKT_URL) -> None:
    """Fetch, parse, normalize, and save the MediaMarkt Polaroid Now page."""

    logger.info("Starting MediaMarkt collection for %s", url)
    html = fetch_product_page(url)
    if html is None:
        summary = (
            "MediaMarkt collection failed: product page could not be fetched. "
            "No review text was attempted because reviews require dynamic loading."
        )
        logger.error(summary)
        print(summary)
        return

    parsed = parse_product_page(html, url)
    if parsed is None:
        summary = (
            "MediaMarkt collection failed: static HTML could not be parsed. "
            "No review text was attempted because reviews require dynamic loading."
        )
        logger.error(summary)
        print(summary)
        return

    row = normalize_mediamarkt_record(parsed, url)
    warnings = validate_row(row)
    if warnings:
        logger.warning(
            "Validation warnings for %s: %s",
            row["doc_id"],
            "; ".join(warnings),
        )

    output_path = Path(DATA_RAW) / "mediamarkt" / "mediamarkt_raw.csv"
    _write_rows(output_path, [row])

    specs_count = len(parsed.get("specifications") or {})
    summary = (
        "MediaMarkt collection complete. "
        f"Collected title={'yes' if parsed.get('title') else 'no'}, "
        f"price={'yes' if parsed.get('price') else 'no'}, "
        f"rating={'yes' if parsed.get('aggregate_rating') else 'no'}, "
        f"description={'yes' if parsed.get('description') else 'no'}, "
        f"specifications={specs_count}. "
        "Reviews were not collected because they load dynamically via JavaScript."
    )
    logger.info(summary)
    print(summary)


def _find_product_json_ld(soup: BeautifulSoup) -> dict[str, Any]:
    """Return the first Product-like JSON-LD block if available."""

    for script in soup.find_all("script", attrs={"type": "application/ld+json"}):
        raw_text = script.string or script.get_text(strip=True)
        if not raw_text:
            continue

        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError:
            continue

        product = _extract_product_from_json_ld(payload)
        if product:
            return product

    return {}


def _extract_product_from_json_ld(payload: Any) -> dict[str, Any]:
    """Extract a Product object from a JSON-LD payload."""

    if isinstance(payload, list):
        for item in payload:
            product = _extract_product_from_json_ld(item)
            if product:
                return product
        return {}

    if not isinstance(payload, dict):
        return {}

    payload_type = payload.get("@type")
    if payload_type == "Product" or (
        isinstance(payload_type, list) and "Product" in payload_type
    ):
        return payload

    for key in ("@graph", "mainEntity"):
        nested = payload.get(key)
        product = _extract_product_from_json_ld(nested)
        if product:
            return product

    return {}


def _parse_title(soup: BeautifulSoup, product_json: dict[str, Any]) -> str:
    """Parse the product title from JSON-LD, h1, or metadata."""

    candidates = [
        _clean_text(product_json.get("name")),
        _clean_text(_attr_value(soup.select_one("h1"))),
        _clean_text(_attr_value(soup.select_one("meta[property='og:title']"), "content")),
        _clean_text(_attr_value(soup.select_one("title"))),
    ]
    return next((value for value in candidates if value), "")


def _parse_price(soup: BeautifulSoup, product_json: dict[str, Any]) -> str:
    """Parse the product price from JSON-LD or HTML price markup."""

    offers = product_json.get("offers") if isinstance(product_json, dict) else None
    if isinstance(offers, list) and offers:
        offers = offers[0]
    if isinstance(offers, dict):
        price_value = _clean_text(offers.get("price"))
        currency = _clean_text(offers.get("priceCurrency"))
        if price_value and currency:
            return f"{price_value} {currency}"
        if price_value:
            return price_value

    selectors = [
        "[itemprop='price']",
        "meta[property='product:price:amount']",
        "[class*='price']",
        "[data-test*='price']",
    ]
    for selector in selectors:
        element = soup.select_one(selector)
        value = _clean_text(_attr_value(element, "content") or _attr_value(element))
        if _looks_like_price(value):
            return value

    return ""


def _parse_rating(soup: BeautifulSoup, product_json: dict[str, Any]) -> str:
    """Parse an aggregate rating if it appears in static HTML or JSON-LD."""

    aggregate = product_json.get("aggregateRating") if product_json else None
    if isinstance(aggregate, dict):
        rating_value = _clean_text(aggregate.get("ratingValue"))
        if rating_value:
            return rating_value

    selectors = [
        "[itemprop='ratingValue']",
        "[data-bv-rating]",
        "[class*='rating']",
    ]
    for selector in selectors:
        element = soup.select_one(selector)
        text = _clean_text(_attr_value(element, "content") or _attr_value(element))
        match = re.search(r"(\d+(?:[.,]\d+)?)", text)
        if match:
            return match.group(1).replace(",", ".")

    return ""


def _parse_description(soup: BeautifulSoup, product_json: dict[str, Any]) -> str:
    """Parse the product description from structured or visible page content."""

    candidates: list[str] = []
    json_description = _clean_text(product_json.get("description"))
    if json_description:
        candidates.append(json_description)

    meta_description = _clean_text(
        _attr_value(soup.select_one("meta[name='description']"), "content")
    )
    if meta_description:
        candidates.append(meta_description)

    for selector in (
        "[itemprop='description']",
        "[class*='description']",
        "[id*='description']",
        "section[class*='overview']",
        "div[class*='overview']",
    ):
        for element in soup.select(selector):
            text = _clean_text(" ".join(element.stripped_strings))
            if len(text) >= 40:
                candidates.append(text)

    return _deduplicate_text_blocks(candidates)


def _parse_specifications(soup: BeautifulSoup) -> dict[str, str]:
    """Parse visible key-value specifications from tables or definition lists."""

    specifications: dict[str, str] = {}

    for table in soup.find_all("table"):
        for row in table.find_all("tr"):
            headers = row.find_all(["th", "td"])
            if len(headers) < 2:
                continue
            key = _clean_text(headers[0].get_text(" ", strip=True))
            value = _clean_text(headers[1].get_text(" ", strip=True))
            if key and value and key not in specifications:
                specifications[key] = value

    for dl in soup.find_all("dl"):
        terms = dl.find_all("dt")
        definitions = dl.find_all("dd")
        for term, definition in zip(terms, definitions):
            key = _clean_text(term.get_text(" ", strip=True))
            value = _clean_text(definition.get_text(" ", strip=True))
            if key and value and key not in specifications:
                specifications[key] = value

    return specifications


def _format_specifications(specifications: dict[str, str]) -> str:
    """Convert a specification mapping to a readable multi-line string."""

    if not specifications:
        return ""

    return "\n".join(f"{key}: {value}" for key, value in specifications.items())


def _write_rows(filepath: Path, rows: list[dict[str, Any]]) -> None:
    """Write normalized rows using the shared schema column order."""

    schema_frame = get_empty_schema()
    if rows:
        frame = pd.DataFrame(rows).reindex(columns=schema_frame.columns)
        frame["year"] = frame["year"].astype("Int64")
        frame["inclusion_in_topic_model"] = frame["inclusion_in_topic_model"].astype(
            bool
        )
        frame["needs_manual_check"] = frame["needs_manual_check"].astype(bool)
    else:
        frame = schema_frame

    filepath.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(filepath, index=False)


def _attr_value(element: Any, attribute: str | None = None) -> str:
    """Return an element's text or a given attribute value."""

    if element is None:
        return ""
    if attribute:
        return _clean_text(element.get(attribute))
    return _clean_text(element.get_text(" ", strip=True))


def _clean_text(value: Any) -> str:
    """Convert a value to a normalized string without preprocessing content."""

    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.split())
    return " ".join(str(value).split())


def _looks_like_price(value: str) -> bool:
    """Return whether a string resembles a price."""

    return bool(re.search(r"(\d+[.,]\d{2}|\d+)\s*(EUR|€)?", value, flags=re.I))


def _deduplicate_text_blocks(values: list[str]) -> str:
    """Join unique text blocks while preserving first-seen order."""

    seen: set[str] = set()
    blocks: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        blocks.append(value)
    return "\n\n".join(blocks)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    run_mediamarkt_collection()
