"""Machine-learning components: audience classifier, K-Means clustering, forecast.

Everything here is Streamlit-free. The classifier is trained once (``python -m
netflix_analytics.train``), persisted with joblib together with the evidence that
justifies it (held-out metrics, cross-validation, confusion matrix) and reloaded by
the dashboard, so a cold start never has to retrain.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from netflix_analytics.analysis import trend_test
from netflix_analytics.config import (
    ALPHA,
    CLUSTER_FEATURES,
    DATA_PATH,
    MODEL_ARTIFACT,
    MODEL_VERSION,
    RANDOM_STATE,
    SEGMENT_ORDER,
    SILHOUETTE_WORKING_MEMORY_MB,
    TOP_GENRES_IN_MODEL,
    TREND_END_YEAR,
    TREND_START_YEAR,
)
from netflix_analytics.data import file_fingerprint

logger = logging.getLogger(__name__)

NUMERIC_FEATURES = ["duration_num", "year_added", "num_genres", "num_countries"]
CATEGORIES = ("Movie", "TV Show")


# =========================================================================== #
# Audience-segment classifier (H4)
# =========================================================================== #
@dataclass(frozen=True)
class TitleInput:
    """Metadata of a hypothetical title, as entered in the dashboard."""

    category: str
    year_added: int
    duration: int  # minutes for a Movie, seasons for a TV Show
    num_countries: int
    genres: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.category not in CATEGORIES:
            raise ValueError(f"category must be one of {CATEGORIES}, got {self.category!r}")
        if self.duration < 1 or self.num_countries < 1:
            raise ValueError("duration and num_countries must be >= 1")
        if not self.genres:
            raise ValueError("at least one genre is required")


@dataclass
class CrossValidation:
    """Per-fold accuracy of the two candidate models under stratified k-fold CV."""

    logistic_regression: np.ndarray
    random_forest: np.ndarray

    @property
    def forest_wins(self) -> bool:
        """The forest is kept only if it beats the linear baseline by > 1 point."""
        return bool(self.random_forest.mean() > self.logistic_regression.mean() + 0.01)


@dataclass
class AudienceClassifier:
    model: RandomForestClassifier
    columns: list[str]
    top_genres: list[str]
    genre_scope: dict[str, str]  # genre -> "Movie" | "TV Show" | "Both"
    baseline_accuracy: float
    baseline_label: str
    test_accuracy: float
    macro_f1: float
    report: pd.DataFrame  # per-segment precision / recall / F1 on the test set
    confusion: pd.DataFrame  # rows = actual, columns = predicted (test set)
    importances: pd.Series
    cv: CrossValidation
    n_train: int
    n_test: int
    meta: dict = field(default_factory=dict)

    @property
    def classes(self) -> list[str]:
        return list(self.model.classes_)

    @property
    def lift(self) -> float:
        return self.test_accuracy - self.baseline_accuracy

    def feature_row(self, title: TitleInput) -> pd.DataFrame:
        """Encode a TitleInput exactly the way training rows were encoded."""
        row = dict.fromkeys(self.columns, 0)
        row.update(
            duration_num=title.duration,
            year_added=title.year_added,
            num_genres=len(title.genres),
            num_countries=title.num_countries,
        )
        row[f"cat_{title.category}"] = 1
        for genre in title.genres:
            if genre in row:  # genres outside the top-N have no flag; they still count in num_genres
                row[genre] = 1
        return pd.DataFrame([row], columns=self.columns)

    def predict_proba(self, title: TitleInput) -> pd.Series:
        proba = self.model.predict_proba(self.feature_row(title))[0]
        return pd.Series(proba, index=self.classes).sort_values(ascending=False)


def build_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series, list[str]]:
    """Feature matrix X, target y and the genre flags used, from the cleaned catalog."""
    needed = [*NUMERIC_FEATURES, "audience_segment"]
    data = df.dropna(subset=needed)
    data = data[data["audience_segment"] != "Unrated"]

    top_genres = data["genres_list"].explode().value_counts().head(TOP_GENRES_IN_MODEL).index.tolist()
    X = data[NUMERIC_FEATURES].copy()
    for cat in CATEGORIES:
        X[f"cat_{cat}"] = (data["Category"] == cat).astype(int)
    for genre in top_genres:
        X[genre] = data["genres_list"].map(lambda genres, g=genre: int(g in genres))
    return X, data["audience_segment"], top_genres


def _genre_scope(df: pd.DataFrame, genres: list[str]) -> dict[str, str]:
    """Which category each genre belongs to (>95% one-sided), so the UI can offer sensible options."""
    exploded = df.explode("genres_list")
    tv_share = exploded.groupby("genres_list")["is_movie"].apply(lambda s: 1 - s.mean())
    scope = {}
    for genre in genres:
        share = float(tv_share.get(genre, 0.5))
        scope[genre] = "TV Show" if share > 0.95 else "Movie" if share < 0.05 else "Both"
    return scope


def _new_forest(n_estimators: int) -> RandomForestClassifier:
    return RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=10,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )


def train_audience_classifier(
    df: pd.DataFrame,
    n_estimators: int = 300,
    cv_folds: int = 5,
    data_path: Path = DATA_PATH,
) -> AudienceClassifier:
    """Fit the Random Forest and gather every number the dashboard reports about it."""
    X, y, top_genres = build_features(df)
    baseline_accuracy = float(y.value_counts(normalize=True).max())
    baseline_label = str(y.value_counts().idxmax())

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y)
    forest = _new_forest(n_estimators).fit(X_train, y_train)
    forest.set_params(n_jobs=1)  # single-row inference is faster without a thread pool
    predictions = forest.predict(X_test)

    report = pd.DataFrame(classification_report(y_test, predictions, output_dict=True, zero_division=0)).T
    report = report.drop(index=["accuracy"], errors="ignore")
    labels = [s for s in SEGMENT_ORDER if s in forest.classes_]
    matrix = pd.DataFrame(confusion_matrix(y_test, predictions, labels=labels), index=labels, columns=labels)

    # 5-fold stratified CV, same folds for both models, so the comparison is apples to apples.
    folds = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=RANDOM_STATE)
    linear = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE),
    )
    cv = CrossValidation(
        logistic_regression=cross_val_score(linear, X, y, cv=folds, scoring="accuracy"),
        random_forest=cross_val_score(_new_forest(n_estimators), X, y, cv=folds, scoring="accuracy"),
    )

    data = df.loc[X.index]
    return AudienceClassifier(
        model=forest,
        columns=list(X.columns),
        top_genres=top_genres,
        genre_scope=_genre_scope(data, top_genres),
        baseline_accuracy=baseline_accuracy,
        baseline_label=baseline_label,
        test_accuracy=float(accuracy_score(y_test, predictions)),
        macro_f1=float(f1_score(y_test, predictions, average="macro")),
        report=report,
        confusion=matrix,
        importances=pd.Series(forest.feature_importances_, index=X.columns).sort_values(ascending=False),
        cv=cv,
        n_train=len(X_train),
        n_test=len(X_test),
        meta={
            "model_version": MODEL_VERSION,
            "sklearn_version": sklearn.__version__,
            "data_sha256": file_fingerprint(data_path),
            "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        },
    )


def build_explainer(classifier: AudienceClassifier):
    """SHAP TreeExplainer for the forest (imported lazily: shap is slow to import)."""
    import shap

    return shap.TreeExplainer(classifier.model)


def explain_prediction(
    classifier: AudienceClassifier, explainer, title: TitleInput, segment: str, top_n: int = 8
) -> pd.Series:
    """Per-feature SHAP contribution of this title toward ``segment`` (largest |value| first)."""
    explanation = explainer(classifier.feature_row(title))
    class_idx = classifier.classes.index(segment)
    contributions = pd.Series(explanation.values[0, :, class_idx], index=classifier.columns)
    contributions = contributions[contributions != 0]
    return contributions.reindex(contributions.abs().sort_values(ascending=False).index).head(top_n)


# ---- persistence ---------------------------------------------------------- #
def save_classifier(classifier: AudienceClassifier, path: Path = MODEL_ARTIFACT) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(classifier, path, compress=3)
    return path


def load_classifier(path: Path = MODEL_ARTIFACT, data_path: Path = DATA_PATH) -> AudienceClassifier | None:
    """Return the persisted classifier, or None if it is missing, unreadable or stale."""
    if not Path(path).is_file():
        return None
    try:
        classifier: AudienceClassifier = joblib.load(path)
    except Exception:  # corrupt / incompatible pickle: fall back to retraining
        logger.warning("Could not load %s; it will be retrained.", path, exc_info=True)
        return None
    meta = getattr(classifier, "meta", {})
    fresh = (
        meta.get("model_version") == MODEL_VERSION
        and meta.get("sklearn_version") == sklearn.__version__
        and meta.get("data_sha256") == file_fingerprint(data_path)
    )
    if not fresh:
        logger.info("Persisted classifier is stale; it will be retrained.")
        return None
    return classifier


def load_or_train_classifier(
    df: pd.DataFrame, path: Path = MODEL_ARTIFACT, data_path: Path = DATA_PATH, persist: bool = True
) -> AudienceClassifier:
    classifier = load_classifier(path, data_path)
    if classifier is not None:
        return classifier
    logger.info("Training audience classifier...")
    classifier = train_audience_classifier(df, data_path=data_path)
    if persist:
        try:
            save_classifier(classifier, path)
        except OSError:  # read-only filesystem: keep going, just don't cache on disk
            logger.warning("Could not write %s", path, exc_info=True)
    return classifier


# =========================================================================== #
# K-Means clustering
# =========================================================================== #
@dataclass(frozen=True)
class ClusterResult:
    k: int
    silhouette: float
    data: pd.DataFrame  # clustering rows with a "cluster" column (int)
    profile: pd.DataFrame  # mean of each feature per cluster, plus size and a business name
    names: dict[int, str]


def _cluster_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, np.ndarray]:
    frame = df.dropna(subset=list(CLUSTER_FEATURES)).copy()
    return frame, StandardScaler().fit_transform(frame[list(CLUSTER_FEATURES)])


def _silhouette(X: np.ndarray, labels: np.ndarray) -> float:
    """Silhouette score with the pairwise-distance chunk size capped (same value, a fraction of the memory)."""
    with sklearn.config_context(working_memory=SILHOUETTE_WORKING_MEMORY_MB):
        return float(silhouette_score(X, labels))


def silhouette_by_k(df: pd.DataFrame, ks: range = range(2, 7)) -> pd.Series:
    """Silhouette score for each candidate k (used to justify the choice of k)."""
    _, X = _cluster_matrix(df)
    scores = {k: _silhouette(X, KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit_predict(X)) for k in ks}
    return pd.Series(scores, name="silhouette").rename_axis("k")


_TRAITS = {  # feature -> (label when above the group, label when below)
    "duration_num": ("longer runtime / more seasons", "shorter runtime / fewer seasons"),
    "year_added": ("added later", "added earlier"),
    "num_genres": ("more genre tags", "fewer genre tags"),
}


def _base_name(profile_row: pd.Series) -> str:
    if profile_row["is_movie"] < 0.5:
        return "TV series"
    if profile_row["num_countries"] >= 2:
        return "International co-productions"
    return "Standard single-market movies"


def name_clusters(profile: pd.DataFrame, feature_std: pd.Series) -> dict[int, str]:
    """Business names for each cluster; look-alike clusters get the trait that tells them apart."""
    base = {int(c): _base_name(row) for c, row in profile.iterrows()}
    names = dict(base)
    for name in set(base.values()):
        members = [c for c, n in base.items() if n == name]
        if len(members) < 2:
            continue
        group = profile.loc[members, list(_TRAITS)]
        deviation = (group - group.mean()) / feature_std[list(_TRAITS)]
        for c in members:
            trait = deviation.loc[c].abs().idxmax()
            above = deviation.loc[c, trait] > 0
            names[c] = f"{name} ({_TRAITS[trait][0 if above else 1]})"
    return names


def cluster_catalog(df: pd.DataFrame, k: int) -> ClusterResult:
    frame, X = _cluster_matrix(df)
    labels = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init=10).fit_predict(X)
    frame["cluster"] = labels
    profile = frame.groupby("cluster")[list(CLUSTER_FEATURES)].mean().round(2)
    profile["titles"] = frame.groupby("cluster").size()
    names = name_clusters(profile, frame[list(CLUSTER_FEATURES)].std())
    profile.insert(0, "name", [names[int(c)] for c in profile.index])
    return ClusterResult(k=k, silhouette=_silhouette(X, labels), data=frame, profile=profile, names=names)


# =========================================================================== #
# Catalog growth forecast
# =========================================================================== #
@dataclass(frozen=True)
class Forecast:
    history: pd.DataFrame  # year, count
    fitted: pd.Series  # in-sample linear fit, indexed by year
    future: pd.DataFrame  # year, forecast, lower, upper (prediction interval)
    holdout: pd.DataFrame  # year, actual, predicted (model fit WITHOUT these years)
    mape: float  # holdout mean absolute percentage error, as a fraction


def _prediction_interval(x_fit: np.ndarray, y_fit: np.ndarray, x_new: np.ndarray, alpha: float):
    """Classical OLS prediction interval for new observations at ``x_new``."""
    n = len(x_fit)
    test = trend_test(x_fit, y_fit)
    residuals = y_fit - test.predict(x_fit)
    s = np.sqrt((residuals**2).sum() / (n - 2))
    sxx = ((x_fit - x_fit.mean()) ** 2).sum()
    t = stats.t.ppf(1 - alpha / 2, df=n - 2)
    half = t * s * np.sqrt(1 + 1 / n + (x_new - x_fit.mean()) ** 2 / sxx)
    centre = test.predict(x_new)
    return centre, centre - half, centre + half


def catalog_forecast(df: pd.DataFrame, horizon: int = 2, holdout_years: int = 2, alpha: float = ALPHA) -> Forecast:
    """Linear trend of titles added per year, validated on genuinely unseen years."""
    if horizon < 1:
        raise ValueError("horizon must be >= 1")
    yearly = df.dropna(subset=["year_added"]).groupby("year_added").size().rename("count").reset_index()
    yearly["year"] = yearly.pop("year_added").astype(int)
    yearly = yearly[(yearly["year"] >= TREND_START_YEAR) & (yearly["year"] <= TREND_END_YEAR)]
    yearly = yearly.sort_values("year").reset_index(drop=True)[["year", "count"]]
    if len(yearly) <= holdout_years + 2:
        raise ValueError("Not enough complete years to forecast.")

    train, test = yearly.iloc[:-holdout_years], yearly.iloc[-holdout_years:]
    holdout_fit = trend_test(train["year"], train["count"])
    predicted = holdout_fit.predict(test["year"])
    mape = float(np.mean(np.abs(test["count"].to_numpy() - predicted) / np.abs(test["count"].to_numpy())))

    x, y = yearly["year"].to_numpy(float), yearly["count"].to_numpy(float)
    future_years = np.arange(TREND_END_YEAR + 1, TREND_END_YEAR + 1 + horizon, dtype=float)
    centre, lower, upper = _prediction_interval(x, y, future_years, alpha)
    full_fit = trend_test(x, y)

    return Forecast(
        history=yearly,
        fitted=pd.Series(full_fit.predict(x), index=yearly["year"], name="fitted"),
        future=pd.DataFrame(
            {
                "year": future_years.astype(int),
                "forecast": centre,
                "lower": np.maximum(lower, 0),
                "upper": upper,
            }
        ),
        holdout=pd.DataFrame(
            {"year": test["year"].to_numpy(), "actual": test["count"].to_numpy(), "predicted": predicted}
        ),
        mape=mape,
    )
