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
