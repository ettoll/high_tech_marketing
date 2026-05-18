"""Collector for the official Polaroid Now product page."""

from __future__ import annotations

import json
import logging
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

DEFAULT_POLAROID_URL = "https://www.polaroid.com/products/polaroid-now"
REQUEST_TIMEOUT_SECONDS = 10
REQUEST_DELAY_SECONDS = 2.0
USER_AGENT = "MOT133A-research-pipeline/1.0 (university research project)"

logger = logging.getLogger(__name__)


def fetch_polaroid_page(url: str) -> str | None:
    """Fetch the static HTML for the official Polaroid Now product page."""

    headers = {"User-Agent": USER_AGENT}

    try:
        response = requests.get(url, headers=headers, timeout=REQUEST_TIMEOUT_SECONDS)
        response.raise_for_status()
        logger.info("Fetched Polaroid official product page: %s", url)
        return response.text
    except requests.RequestException as exc:
        logger.error("Failed to fetch Polaroid product page %s: %s", url, exc)
        return None
    finally:
        time.sleep(REQUEST_DELAY_SECONDS)


def parse_polaroid_page(html: str, url: str) -> dict[str, Any] | None:
    """Parse static official Polaroid product claims and specifications."""

    try:
        soup = BeautifulSoup(html, "html.parser")
        product_json = _find_product_json_ld(soup)

        product_name = _parse_title(soup, product_json)
        price = _parse_price(soup, product_json)
        description = _parse_description(soup, product_json)
        feature_claims = _parse_feature_claims(soup)
        technical_specifications = _parse_technical_specifications(soup)
        sustainability_claims = _parse_sustainability_claims(
            description, feature_claims, technical_specifications
        )

        raw_text_parts = [
            description,
            _join_list(feature_claims),
            _format_specifications(technical_specifications),
            _join_list(sustainability_claims),
        ]
        raw_text = "\n\n".join(part for part in raw_text_parts if part).strip()

        if not any([product_name, price, raw_text]):
            logger.error("Polaroid parsing returned no usable content for %s", url)
            return None

        parsed = {
            "product_name": product_name,
            "price": price,
            "description": description,
            "feature_claims": feature_claims,
            "technical_specifications": technical_specifications,
            "sustainability_claims": sustainability_claims,
            "raw_text": raw_text,
            "url": url,
        }
        logger.info("Parsed Polaroid official product page successfully: %s", url)
        return parsed
    except Exception as exc:
        logger.error("Failed to parse Polaroid product page %s: %s", url, exc)
        return None


def normalize_polaroid_record(parsed: dict[str, Any], url: str) -> dict[str, Any]:
    """Map parsed official Polaroid content to the unified schema."""

    retrieved_at = datetime.now(timezone.utc).isoformat()
    notes_parts = ["official_brand_claims_not_customer_opinion"]
    price = _clean_text(parsed.get("price"))
    if price:
        notes_parts.append(f"price={price}")

    row: dict[str, Any] = {
        "doc_id": "new_official_polaroid_1",
        "product_group": "new_polaroid_now",
        "corpus_name": "new_official_polaroid",
        "source_type": "official_brand_page",
        "country_market": "international",
        "language": "en",
        "year": datetime.now(timezone.utc).year,
        "date_published": None,
        "title": _clean_text(parsed.get("product_name")) or "Polaroid Now",
        "url": url,
        "search_query_used": "Polaroid Now",
        "retrieved_at": retrieved_at,
        "raw_text": _clean_text(parsed.get("raw_text")) or None,
        "clean_text": None,
        "inclusion_in_topic_model": False,
        "needs_manual_check": not bool(_clean_text(parsed.get("raw_text"))),
        "exclusion_reason": "official_brand_claims",
        "notes": " | ".join(notes_parts),
    }

    return row


def run_polaroid_collection(url: str = DEFAULT_POLAROID_URL) -> None:
    """Fetch, parse, normalize, and save the official Polaroid Now page."""

    logger.info("Starting Polaroid official collection for %s", url)
    html = fetch_polaroid_page(url)
    if html is None:
        summary = "Polaroid official collection failed: product page could not be fetched."
        logger.error(summary)
        print(summary)
        return

    parsed = parse_polaroid_page(html, url)
    if parsed is None:
        summary = "Polaroid official collection failed: static HTML could not be parsed."
        logger.error(summary)
        print(summary)
        return

    row = normalize_polaroid_record(parsed, url)
    warnings = validate_row(row)
    if warnings:
        logger.warning(
            "Validation warnings for %s: %s",
            row["doc_id"],
            "; ".join(warnings),
        )

    output_path = Path(DATA_RAW) / "polaroid_official" / "polaroid_raw.csv"
    _write_rows(output_path, [row])

    summary = (
        "Polaroid official collection complete. "
        f"Collected product_name={'yes' if parsed.get('product_name') else 'no'}, "
        f"price={'yes' if parsed.get('price') else 'no'}, "
        f"feature_claims={len(parsed.get('feature_claims') or [])}, "
        f"technical_specifications={len(parsed.get('technical_specifications') or {})}, "
        f"sustainability_claims={len(parsed.get('sustainability_claims') or [])}. "
        "This source was stored as official brand claims, not customer opinion."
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
    """Parse the official product title."""

    candidates = [
        _clean_text(product_json.get("name")),
        _clean_text(_attr_value(soup.select_one("h1"))),
        _clean_text(_attr_value(soup.select_one("meta[property='og:title']"), "content")),
        _clean_text(_attr_value(soup.select_one("title"))),
    ]
    return next((value for value in candidates if value), "")


def _parse_price(soup: BeautifulSoup, product_json: dict[str, Any]) -> str:
    """Parse the displayed product price if present."""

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
        "[data-product-price]",
    ]
    for selector in selectors:
        element = soup.select_one(selector)
        value = _clean_text(_attr_value(element, "content") or _attr_value(element))
        if _looks_like_price(value):
            return value

    return ""


def _parse_description(soup: BeautifulSoup, product_json: dict[str, Any]) -> str:
    """Parse descriptive product copy and taglines."""

    candidates: list[str] = []
    json_description = _clean_text(product_json.get("description"))
    if json_description:
        candidates.append(json_description)

    for selector in (
        "meta[name='description']",
        "[itemprop='description']",
        "div[class*='description']",
        "section[class*='description']",
        "section[class*='hero'] p",
        "div[class*='hero'] p",
    ):
        elements = soup.select(selector)
        for element in elements:
            if selector.startswith("meta"):
                text = _clean_text(element.get("content"))
            else:
                text = _clean_text(element.get_text(" ", strip=True))
            if len(text) >= 30:
                candidates.append(text)

    return _deduplicate_text_blocks(candidates)


def _parse_feature_claims(soup: BeautifulSoup) -> list[str]:
    """Extract feature claim bullets or headings from the product page."""

    claims: list[str] = []

    for selector in (
        "section ul li",
        "div ul li",
        "section h2",
        "section h3",
        "div h2",
        "div h3",
    ):
        for element in soup.select(selector):
            text = _clean_text(element.get_text(" ", strip=True))
            if 10 <= len(text) <= 220 and _looks_like_claim(text):
                claims.append(text)

    return _deduplicate_list(claims)


def _parse_technical_specifications(soup: BeautifulSoup) -> dict[str, str]:
    """Extract visible technical specifications from tables, lists, and headings."""

    specifications: dict[str, str] = {}

    for table in soup.find_all("table"):
        for row in table.find_all("tr"):
            cells = row.find_all(["th", "td"])
            if len(cells) < 2:
                continue
            key = _clean_text(cells[0].get_text(" ", strip=True))
            value = _clean_text(cells[1].get_text(" ", strip=True))
            if key and value and key not in specifications:
                specifications[key] = value

    for dl in soup.find_all("dl"):
        for term, definition in zip(dl.find_all("dt"), dl.find_all("dd")):
            key = _clean_text(term.get_text(" ", strip=True))
            value = _clean_text(definition.get_text(" ", strip=True))
            if key and value and key not in specifications:
                specifications[key] = value

    heading_keywords = (
        "features",
        "compatible",
        "dimensions",
        "battery",
        "outer shell",
        "lenses",
        "field of view",
        "flash system",
        "packaging content",
        "product info",
    )
    for heading in soup.find_all(["h2", "h3", "h4"]):
        heading_text = _clean_text(heading.get_text(" ", strip=True))
        if heading_text.lower() not in heading_keywords:
            continue

        values: list[str] = []
        for sibling in heading.find_next_siblings(limit=5):
            sibling_text = _clean_text(sibling.get_text(" ", strip=True))
            if not sibling_text:
                continue
            if sibling.name in {"h2", "h3", "h4"}:
                break
            if len(sibling_text) <= 300:
                values.append(sibling_text)

        if values and heading_text not in specifications:
            specifications[heading_text] = " | ".join(values)

    return specifications


def _parse_sustainability_claims(
    description: str,
    feature_claims: list[str],
    technical_specifications: dict[str, str],
) -> list[str]:
    """Extract sustainability or quality-related claims from parsed text."""

    candidates = [description] + feature_claims + list(technical_specifications.values())
    claim_keywords = (
        "recycled",
        "sustain",
        "quality",
        "warranty",
        "durable",
        "optimized",
        "sharper",
        "better",
    )
    claims = [
        text
        for text in candidates
        if text and any(keyword in text.lower() for keyword in claim_keywords)
    ]
    return _deduplicate_list(claims)


def _format_specifications(specifications: dict[str, str]) -> str:
    """Convert specifications to a readable multi-line block."""

    if not specifications:
        return ""
    return "\n".join(f"{key}: {value}" for key, value in specifications.items())


def _join_list(values: list[str]) -> str:
    """Join a list of text items into a readable block."""

    if not values:
        return ""
    return "\n".join(values)


def _write_rows(filepath: Path, rows: list[dict[str, Any]]) -> None:
    """Write normalized rows using shared schema column order."""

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
    """Return an element's text or attribute value."""

    if element is None:
        return ""
    if attribute:
        return _clean_text(element.get(attribute))
    return _clean_text(element.get_text(" ", strip=True))


def _clean_text(value: Any) -> str:
    """Convert a value to a normalized string without altering semantics."""

    if value is None:
        return ""
    if isinstance(value, str):
        return " ".join(value.split())
    return " ".join(str(value).split())


def _looks_like_price(value: str) -> bool:
    """Return whether a string resembles a displayed price."""

    return bool(re.search(r"(\d+[.,]\d{2}|\d+)\s*(EUR|USD|€|\$)?", value, flags=re.I))


def _looks_like_claim(text: str) -> bool:
    """Return whether a text fragment looks like a feature claim."""

    lower_text = text.lower()
    claim_keywords = (
        "autofocus",
        "film",
        "analog",
        "camera",
        "double exposure",
        "self-timer",
        "recycled",
        "battery",
        "flash",
        "compatible",
        "clarity",
    )
    return any(keyword in lower_text for keyword in claim_keywords)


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


def _deduplicate_list(values: list[str]) -> list[str]:
    """Return unique strings in first-seen order."""

    seen: set[str] = set()
    unique_values: list[str] = []
    for value in values:
        if not value or value in seen:
            continue
        seen.add(value)
        unique_values.append(value)
    return unique_values


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s - %(message)s",
    )
    run_polaroid_collection()
