"""Shared configuration for the Polaroid brand revitalization project."""

from __future__ import annotations

import os

# Products
OLD_PRODUCT_NAME = "Polaroid Land Camera"
NEW_PRODUCT_NAME = "Polaroid Now"

# Search terms — old product
OLD_PRIMARY_TERMS = [
    "Polaroid Land Camera",
    "Polaroid Land Camera Model 95",
]
OLD_FALLBACK_TERMS = [
    "Land Camera Polaroid",
    "Polaroid camera instant",
]

# Search terms — new product
NEW_PRIMARY_TERMS = [
    "Polaroid Now",
]

# Terms to flag or exclude for new product (other models)
NEW_EXCLUDE_TERMS = [
    "Polaroid Now+",
    "Polaroid Go",
    "Polaroid Flip",
    "Polaroid I-2",
    "Polaroid SX-70",
    "Polaroid 600",
    "Polaroid OneStep",
]

# Date ranges
OLD_START_YEAR = 1948
OLD_END_YEAR = 1975
NEW_START_YEAR = 2020
NEW_END_YEAR = 2026

# Collection limits (use small values for test runs)
TEST_MAX_RESULTS_PER_QUERY = 50
FULL_MAX_RESULTS_PER_QUERY = 500

# Text settings
CONTEXT_WINDOW_CHARS = 1000
MIN_TEXT_LENGTH_CHARS = 100

# Reddit settings
REDDIT_SUBREDDITS = [
    "Polaroid",
    "AnalogCommunity",
    "AskPhotography",
    "Cameras",
    "instantphotography",
]
REDDIT_MIN_COMMENT_LENGTH = 30

# Output paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
DATA_INTERIM = os.path.join(BASE_DIR, "data", "interim")
DATA_PROCESSED = os.path.join(BASE_DIR, "data", "processed")
REPORTS_DIR = os.path.join(BASE_DIR, "reports")

# ── ANALYSIS SETTINGS ─────────────────────────────────────

# Minimum text length to include a document in analysis
MIN_ANALYSIS_TEXT_CHARS = 50

# Minimum number of tokens after LDA preprocessing
MIN_LDA_TOKENS = 5

# Default topic counts — adjust after inspecting perplexity curves
LDA_TOPICS_OLD = 4
LDA_TOPICS_NEW = 5
LDA_TOPICS_COMBINED = 6

# Random seeds for stability check
LDA_STABILITY_SEEDS = [1, 11, 21, 42, 99]
LDA_BASELINE_SEED = 42

# LDA training settings
LDA_MAX_ITER = 20

# Vectorizer settings
VECTORIZER_MAX_DF = 0.85
VECTORIZER_MIN_DF = 3
VECTORIZER_MAX_FEATURES = 5000

# Context window for keyword matching (chars)
# Reuses the shared CONTEXT_WINDOW_CHARS defined above.

# Output paths
# Reuses the shared os import and BASE_DIR defined above.
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")
OUTPUTS_TABLES = os.path.join(OUTPUTS_DIR, "tables")
OUTPUTS_FIGURES = os.path.join(OUTPUTS_DIR, "figures")
OUTPUTS_MODELS = os.path.join(OUTPUTS_DIR, "models")
OUTPUTS_REPORTS = os.path.join(OUTPUTS_DIR, "reports")

# Stopwords: terms to exclude from BOTH corpora
# "polaroid", "camera", "now", "land" are intentionally NOT in the
# shared list. They are handled separately per corpus to preserve
# product-name signals. See preprocessing_for_lda.py.
STOPWORDS_SHARED_EXTRA = [
    "photo", "photos", "photograph", "photography",
    "picture", "pictures", "film", "instant",
    "would", "could", "also", "really", "just", "like",
    "get", "got", "use", "used", "using",
]

# Old-corpus-specific extra stopwords (added to shared list for old models)
# "now" is safe to exclude for the old corpus
STOPWORDS_OLD_EXTRA = [
    "now", "new",
]

# New-corpus-specific extra stopwords (added to shared list for new models)
# "land" is safe to exclude for the new corpus
# Do NOT remove "now" from new corpus — it is part of the product name
STOPWORDS_NEW_EXTRA = [
    "land",
]

# Value triad dictionaries — see value_triad.py
# Remove "use", "user" from service terms (too generic)
QUALITY_TERMS = [
    "quality", "sharp", "sharpness", "blurry", "blur", "focus",
    "exposure", "dark", "bright", "color", "colour", "reliable",
    "reliability", "broken", "defect", "defective", "build",
    "lens", "image quality", "picture quality",
    "overexposed", "underexposed",
]

PRICE_TERMS = [
    "price", "expensive", "cheap", "cost", "costs", "worth",
    "value", "overpriced", "affordable", "money",
    "film cost", "cost per photo", "cost per picture",
]

# "use" and "user" removed — too generic
# Multi-word phrases kept where possible for precision
SERVICE_EXPERIENCE_TERMS = [
    "easy to use", "simple to use", "fun", "nostalgia", "nostalgic",
    "memory", "memories", "experience", "gift", "party",
    "customer service", "shipping", "return",
    "design", "aesthetic", "vintage", "retro", "analog", "analogue",
]

# ── END ANALYSIS SETTINGS ─────────────────────────────────
