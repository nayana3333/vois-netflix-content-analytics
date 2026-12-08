"""Statistical analysis behind the four business hypotheses (H1-H4).

Every function is pure (DataFrame in, result out) and has no Streamlit or plotting
dependency, so the same code powers the notebook, the dashboard and the tests.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from netflix_analytics.config import (
    ALPHA,
    HHI_CONCENTRATION_THRESHOLD,
    HHI_HIGH_THRESHOLD,
    MIN_ACCURACY_LIFT,
    MIN_SIGNIFICANT_GENRES,
    MIN_YEARS_FOR_TREND,
    SEGMENT_ORDER,
    TOP_GENRES_TESTED,
    TREND_END_YEAR,
    TREND_START_YEAR,
)
from netflix_analytics.data import UNKNOWN_COUNTRY


# --------------------------------------------------------------------------- #
# Generic trend test
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class TrendTest:
    """Ordinary-least-squares trend of ``y`` on ``x`` with its p-value."""

    slope: float
    intercept: float
    r_squared: float
    p_value: float
    n: int

    @property
    def significant(self) -> bool:
        return self.p_value < ALPHA

    def predict(self, x) -> np.ndarray:
        return self.intercept + self.slope * np.asarray(x, dtype=float)


def trend_test(x, y) -> TrendTest:
    """Linear regression of y on x. Needs at least 3 points to have a p-value."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 3:
        raise ValueError("A trend test needs at least 3 data points.")
    res = stats.linregress(x, y)
    return TrendTest(
        slope=float(res.slope),
        intercept=float(res.intercept),
        r_squared=float(res.rvalue**2),
        p_value=float(res.pvalue),
        n=len(x),
    )


# --------------------------------------------------------------------------- #
# H1 - is the Movie / TV Show mix really shifting?
# --------------------------------------------------------------------------- #
def yearly_content_mix(df: pd.DataFrame, start: int = TREND_START_YEAR, end: int = TREND_END_YEAR) -> pd.DataFrame:
    """Titles added per year by category, plus the TV-Show share of that year's additions."""
    known = df.dropna(subset=["year_added"])
    mix = known.groupby(["year_added", "Category"]).size().unstack(fill_value=0)
    mix = mix.reindex(columns=["Movie", "TV Show"], fill_value=0)
    mix = mix.loc[(mix.index >= start) & (mix.index <= end)]
    mix.index = mix.index.astype(int)
    mix.index.name = "year"
    mix["total"] = mix["Movie"] + mix["TV Show"]
    mix["tv_share"] = mix["TV Show"] / mix["total"].replace(0, np.nan)
    return mix


def tv_share_trend(mix: pd.DataFrame) -> TrendTest:
    """H1: regress the TV-Show share on year."""
    return trend_test(mix.index, mix["tv_share"])


# --------------------------------------------------------------------------- #
# H2 - which genres are structurally growing?
# --------------------------------------------------------------------------- #
def explode_genres(df: pd.DataFrame) -> pd.DataFrame:
    """One row per (title, genre) for titles with a known year added."""
    return df.dropna(subset=["year_added"]).explode("genres_list")


def top_genres(df: pd.DataFrame, n: int = TOP_GENRES_TESTED) -> list[str]:
    return df["genres_list"].explode().value_counts().head(n).index.tolist()


def genre_yearly_counts(
    df: pd.DataFrame, genre: str, start: int = TREND_START_YEAR, end: int = TREND_END_YEAR
) -> pd.Series:
    """Titles added per year for one genre within [start, end]."""
    exploded = explode_genres(df)
    counts = exploded.loc[exploded["genres_list"] == genre].groupby("year_added").size()
    counts = counts[(counts.index >= start) & (counts.index <= end)]
    counts.index = counts.index.astype(int)
    return counts


def genre_trends(
    df: pd.DataFrame,
    genres: list[str] | None = None,
    start: int = TREND_START_YEAR,
    end: int = TREND_END_YEAR,
) -> pd.DataFrame:
    """Per-genre trend of yearly additions (titles per year), sorted by slope.

    Genres with fewer than ``MIN_YEARS_FOR_TREND`` years of data are skipped.
    """
    exploded = explode_genres(df)
    genres = top_genres(df) if genres is None else genres
    in_window = exploded[(exploded["year_added"] >= start) & (exploded["year_added"] <= end)]
    per_year = in_window.groupby(["genres_list", "year_added"]).size()

    rows = []
    for genre in genres:
        if genre not in per_year.index.get_level_values(0):
            continue
        counts = per_year.loc[genre]
        if len(counts) < MIN_YEARS_FOR_TREND:
            continue
        test = trend_test(counts.index, counts.values)
        rows.append(
            {
                "genre": genre,
                "titles": int(counts.sum()),
                "yearly_slope": test.slope,
                "p_value": test.p_value,
                "significant": test.significant,
            }
        )
    cols = ["genre", "titles", "yearly_slope", "p_value", "significant"]
    out = pd.DataFrame(rows, columns=cols)
    return out.sort_values("yearly_slope", ascending=False).reset_index(drop=True)


# --------------------------------------------------------------------------- #
# H3 - how concentrated is country sourcing?
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CountryConcentration:
    counts: pd.Series  # titles per primary country, known origin only, descending
    hhi: float  # Herfindahl-Hirschman Index on a 0-10,000 scale
    top5_share: float  # percent
    us_share: float  # percent
    known_share: float  # percent of all titles that have a known country
    n_unknown: int

    @property
    def label(self) -> str:
        return hhi_label(self.hhi)


def hhi_label(hhi: float) -> str:
    """Standard antitrust-style reading of an HHI value."""
    if hhi > HHI_HIGH_THRESHOLD:
        return "Highly concentrated"
    if hhi > HHI_CONCENTRATION_THRESHOLD:
        return "Moderately concentrated"
    return "Unconcentrated"


def country_concentration(df: pd.DataFrame) -> CountryConcentration:
    """HHI of primary-country shares.

    Titles with no listed country are excluded: "Unknown" is a data gap, not a
    supplier, and counting it as one would understate concentration.
    """
    known = df.loc[df["primary_country"] != UNKNOWN_COUNTRY, "primary_country"]
    counts = known.value_counts()
    shares = counts / counts.sum()
    return CountryConcentration(
        counts=counts,
        hhi=float((shares**2).sum() * 10_000),
        top5_share=float(shares.head(5).sum() * 100),
        us_share=float(shares.get("United States", 0.0) * 100),
        known_share=float(len(known) / len(df) * 100),
        n_unknown=int(len(df) - len(known)),
    )


# --------------------------------------------------------------------------- #
# Audience segments x category
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AudienceAssociation:
    counts: pd.DataFrame  # Category x segment contingency table
    percent: pd.DataFrame  # row-normalised, in percent
    chi2: float
    p_value: float
    dof: int
    cramers_v: float  # effect size: with ~7k titles chi-square is significant almost regardless

    @property
    def effect_label(self) -> str:
        v = self.cramers_v
        return "negligible" if v < 0.1 else "small" if v < 0.3 else "medium" if v < 0.5 else "large"


def audience_association(df: pd.DataFrame) -> AudienceAssociation:
    known = df[df["audience_segment"].notna() & (df["audience_segment"] != "Unrated")]
    table = pd.crosstab(known["Category"], known["audience_segment"])
    table = table[[s for s in SEGMENT_ORDER if s in table.columns]]
    chi2, p, dof, _ = stats.chi2_contingency(table)
    n = table.to_numpy().sum()
    v = float(np.sqrt(chi2 / (n * (min(table.shape) - 1)))) if min(table.shape) > 1 else 0.0
    return AudienceAssociation(
        counts=table,
        percent=table.div(table.sum(axis=1), axis=0) * 100,
        chi2=float(chi2),
        p_value=float(p),
        dof=int(dof),
        cramers_v=v,
    )


# --------------------------------------------------------------------------- #
# Hypothesis scorecard
# --------------------------------------------------------------------------- #
SUPPORTED, NOT_SUPPORTED, PARTIAL, WEAK = "Supported", "Not supported", "Partial", "Weak"


@dataclass(frozen=True)
class HypothesisResult:
    code: str
    statement: str
    test: str
    evidence: str
    verdict: str


def hypothesis_scorecard(df: pd.DataFrame, model_accuracy: float, baseline_accuracy: float) -> list[HypothesisResult]:
    """Evaluate H1-H4 with the project's pre-declared decision rules."""
    h1 = tv_share_trend(yearly_content_mix(df))
    genres = genre_trends(df)
    n_sig, n_tested = int(genres["significant"].sum()), len(genres)
    conc = country_concentration(df)
    lift = model_accuracy - baseline_accuracy

    return [
        HypothesisResult(
            "H1",
            "The TV-share trend is real, not noise",
            "Linear regression of TV share on year",
            f"p = {h1.p_value:.3f}",
            SUPPORTED if h1.significant else NOT_SUPPORTED,
        ),
        HypothesisResult(
            "H2",
            "Top genres show significant growth trends",
            "Per-genre regression, 2015-2020",
            f"{n_sig} of {n_tested} genres significant",
            SUPPORTED if n_sig >= MIN_SIGNIFICANT_GENRES else PARTIAL,
        ),
        HypothesisResult(
            "H3",
            f"Country sourcing is concentrated (HHI > {HHI_CONCENTRATION_THRESHOLD:,})",
            f"Herfindahl-Hirschman Index · {conc.label.lower()}",
            f"HHI = {conc.hhi:,.0f}",
            SUPPORTED if conc.hhi > HHI_CONCENTRATION_THRESHOLD else NOT_SUPPORTED,
        ),
        HypothesisResult(
            "H4",
            "Metadata predicts audience segment above baseline",
            "Random Forest vs majority-class baseline, held-out test set",
            f"{model_accuracy:.0%} vs {baseline_accuracy:.0%} baseline",
            SUPPORTED if lift > MIN_ACCURACY_LIFT else WEAK,
        ),
    ]
