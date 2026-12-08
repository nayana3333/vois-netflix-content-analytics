"""Project-wide constants.

One source of truth shared by the notebook, the dashboard, the training CLI and
the tests, so a threshold or a mapping is never defined twice.
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent

# Paths can be overridden from the environment (useful on Render or in tests).
DATA_PATH = Path(os.environ.get("NETFLIX_DATA_PATH", ROOT_DIR / "data" / "Netflix_Dataset.csv"))
ARTIFACT_DIR = Path(os.environ.get("NETFLIX_ARTIFACT_DIR", ROOT_DIR / "artifacts"))
MODEL_ARTIFACT = ARTIFACT_DIR / "audience_classifier.joblib"

RANDOM_STATE = 42

# Analysis window. 2021 is a partial year in this extract (data ends mid-January),
# so trend tests and the forecast use complete years only.
TREND_START_YEAR = 2015
TREND_END_YEAR = 2020

ALPHA = 0.05  # significance level for every hypothesis test
HHI_CONCENTRATION_THRESHOLD = 1500  # >1500 moderately concentrated, >2500 highly
HHI_HIGH_THRESHOLD = 2500
MIN_SIGNIFICANT_GENRES = 3  # H2 is "supported" if at least this many genres trend
MIN_ACCURACY_LIFT = 0.10  # H4 is "supported" if accuracy beats baseline by 10 pts

TOP_GENRES_TESTED = 8  # genres in the H2 trend test
TOP_GENRES_IN_MODEL = 15  # genre flags used as classifier features
MIN_YEARS_FOR_TREND = 4  # a trend needs at least this many yearly points

# scikit-learn's silhouette_score builds pairwise-distance chunks of up to 1 GiB by default, which
# pushes the process past 700 MB for ~7.7k titles. A small cap gives the same score in far less memory
# (matters on a 512 MB Render instance).
SILHOUETTE_WORKING_MEMORY_MB = 32

# Bump when the training code changes so stale cached models are rebuilt.
MODEL_VERSION = 1

# Business bucketing of MPAA / TV-parental ratings into audience segments.
AUDIENCE_MAP: dict[str, str] = {
    "TV-Y": "Kids",
    "TV-Y7": "Kids",
    "TV-Y7-FV": "Kids",
    "G": "Kids",
    "TV-G": "Kids",
    "PG": "Family/Teens",
    "TV-PG": "Family/Teens",
    "PG-13": "Teens",
    "TV-14": "Teens",
    "R": "Adults",
    "TV-MA": "Adults",
    "NC-17": "Adults",
    "NR": "Unrated",
    "UR": "Unrated",
}
SEGMENT_ORDER: tuple[str, ...] = ("Kids", "Family/Teens", "Teens", "Adults")

CLUSTER_FEATURES: tuple[str, ...] = (
    "duration_num",
    "year_added",
    "num_genres",
    "num_countries",
    "is_movie",
)
