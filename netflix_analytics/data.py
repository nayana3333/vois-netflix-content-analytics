"""Loading, cleaning and feature engineering for the Netflix catalog.

The raw CSV has three data-quality problems that silently distort an analysis if
they are not handled explicitly:

* ``Release_Date`` (really the *date added to Netflix*) contains values with a
  leading space. ``pd.to_datetime`` infers one format from the first row and
  turns every non-matching value into ``NaT``, so ~88 titles used to vanish from
  every year-based statistic.
* Text columns are double-encoded UTF-8 ("JoÃ£o" instead of "João").
* A handful of rows are exact duplicates (same ``Show_Id``).
"""

from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import numpy as np
import pandas as pd

from netflix_analytics.config import AUDIENCE_MAP, DATA_PATH

logger = logging.getLogger(__name__)

REQUIRED_COLUMNS: tuple[str, ...] = (
    "Show_Id",
    "Category",
    "Title",
    "Director",
    "Cast",
    "Country",
    "Release_Date",
    "Rating",
    "Duration",
    "Type",
    "Description",
)
TEXT_COLUMNS: tuple[str, ...] = ("Title", "Director", "Cast", "Country", "Description", "Type")
UNKNOWN_COUNTRY = "Unknown"


class DataValidationError(ValueError):
    """Raised when the input file is missing or does not look like the catalog."""


def repair_mojibake(value):
    """Undo UTF-8 text that was decoded as cp1252/latin-1 ("JoÃ£o" -> "João").

    Strings that are already correct (or non-strings) are returned unchanged, so
    the repair is safe to apply to every value.
    """
    if not isinstance(value, str) or value.isascii():
        return value
    for encoding in ("cp1252", "latin-1"):
        try:
            return value.encode(encoding).decode("utf-8")
        except (UnicodeEncodeError, UnicodeDecodeError):
            continue
    return value


def load_raw(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Read the CSV and check that it has the expected schema."""
    path = Path(path)
    if not path.is_file():
        raise DataValidationError(f"Dataset not found at '{path}'.")
    try:
        raw = pd.read_csv(path)
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError) as exc:
        raise DataValidationError(f"Could not parse '{path}': {exc}") from exc
    raw.columns = [str(c).strip() for c in raw.columns]
    missing = [c for c in REQUIRED_COLUMNS if c not in raw.columns]
    if missing:
        raise DataValidationError(f"Dataset is missing required columns: {missing}")
    return raw


def _split_list(series: pd.Series, fill: str = "") -> pd.Series:
    """Comma-separated text -> list of stripped items (missing values become the single item ``fill``)."""

    def split(value) -> list[str]:
        text = value if isinstance(value, str) else fill
        return [part.strip() for part in text.split(",") if part.strip()]

    return series.map(split)


def clean_catalog(raw: pd.DataFrame) -> pd.DataFrame:
    """Return an analysis-ready copy of the raw catalog with engineered features.

    Derived columns: ``release_date_parsed``/``year_added`` (date added to Netflix),
    ``duration_num``/``duration_unit`` (minutes for movies, seasons for TV),
    ``genres_list``/``num_genres``, ``country_list``/``num_countries``/``primary_country``,
    ``audience_segment`` and ``is_movie``.
    """
    df = raw.copy()

    for col in TEXT_COLUMNS:
        # element-wise (not .str) so an entirely empty column, which pandas reads as float, still works
        df[col] = df[col].astype(object).map(lambda v: repair_mojibake(v).strip() if isinstance(v, str) else v)

    df = df.drop_duplicates(subset="Show_Id", keep="first").reset_index(drop=True)

    # Dates: strip first, then parse each value independently (format="mixed").
    df["release_date_parsed"] = pd.to_datetime(
        df["Release_Date"].astype("string").str.strip(), format="mixed", errors="coerce"
    )
    df["year_added"] = df["release_date_parsed"].dt.year

    # Duration is "93 min" for movies and "4 Seasons" for TV: keep value and unit apart.
    duration = df["Duration"].astype("string")
    df["duration_num"] = pd.to_numeric(duration.str.extract(r"(\d+)")[0], errors="coerce").astype(float)
    df["duration_unit"] = np.select(
        [duration.str.contains("Season", na=False), duration.str.contains("min", na=False)],
        ["seasons", "minutes"],
        default="unknown",
    )

    df["genres_list"] = _split_list(df["Type"])
    df["num_genres"] = df["genres_list"].map(len)

    df["country_list"] = _split_list(df["Country"], fill=UNKNOWN_COUNTRY)
    df["num_countries"] = df["country_list"].map(len)
    df["primary_country"] = df["country_list"].map(lambda c: c[0] if c else UNKNOWN_COUNTRY)

    df["audience_segment"] = df["Rating"].map(AUDIENCE_MAP)
    df["is_movie"] = (df["Category"] == "Movie").astype(int)

    logger.info("Cleaned catalog: %d rows (%d duplicates dropped)", len(df), len(raw) - len(df))
    return df


def load_catalog(path: str | Path = DATA_PATH) -> pd.DataFrame:
    """Load, validate and clean the catalog in one call."""
    return clean_catalog(load_raw(path))


def data_quality_report(path: str | Path = DATA_PATH) -> dict[str, int | float]:
    """Summarise what the cleaning step changed, for display in the UI."""
    raw = load_raw(path)
    clean = clean_catalog(raw)
    naive_dates = pd.to_datetime(raw["Release_Date"], errors="coerce")
    repaired_text = sum(int((raw[c].notna() & (raw[c].map(repair_mojibake) != raw[c])).sum()) for c in TEXT_COLUMNS)
    return {
        "raw_rows": len(raw),
        "clean_rows": len(clean),
        "duplicates_removed": len(raw) - len(clean),
        "dates_recovered": int(naive_dates.isna().sum() - raw["Release_Date"].isna().sum()),
        "dates_missing": int(clean["year_added"].isna().sum()),
        "text_cells_repaired": repaired_text,
        "country_missing": int((clean["primary_country"] == UNKNOWN_COUNTRY).sum()),
        "rating_missing": int(clean["audience_segment"].isna().sum()),
    }


def file_fingerprint(path: str | Path = DATA_PATH) -> str:
    """SHA-256 of the dataset file; used to invalidate cached models when data changes."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()
