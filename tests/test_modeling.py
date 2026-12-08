import numpy as np
import pandas as pd
import pytest

from netflix_analytics import modeling
from netflix_analytics.modeling import (
    TitleInput,
    build_explainer,
    catalog_forecast,
    cluster_catalog,
    explain_prediction,
    load_classifier,
    load_or_train_classifier,
    save_classifier,
    silhouette_by_k,
)

MOVIE = TitleInput("Movie", 2019, 95, 1, ("Children & Family Movies", "Comedies"))
SHOW = TitleInput("TV Show", 2018, 3, 1, ("Crime TV Shows", "TV Dramas"))


class TestTitleInput:
    @pytest.mark.parametrize(
        "kwargs",
        [dict(category="Book"), dict(duration=0), dict(num_countries=0), dict(genres=())],
    )
    def test_rejects_invalid_values(self, kwargs):
        base = dict(category="Movie", year_added=2019, duration=90, num_countries=1, genres=("Dramas",))
        with pytest.raises(ValueError):
            TitleInput(**{**base, **kwargs})


class TestClassifier:
    def test_beats_majority_baseline(self, classifier):
        assert classifier.test_accuracy > classifier.baseline_accuracy + 0.05
        assert classifier.baseline_label == "Adults"

    def test_feature_row_matches_training_columns(self, classifier):
        row = classifier.feature_row(MOVIE)
        assert list(row.columns) == classifier.columns and len(row) == 1
        assert row.loc[0, "cat_Movie"] == 1 and row.loc[0, "cat_TV Show"] == 0
        assert row.loc[0, "Comedies"] == 1 and row.loc[0, "num_genres"] == 2
        assert row.loc[0, "duration_num"] == 95

    def test_genre_outside_top_n_still_counts_toward_num_genres(self, classifier):
        row = classifier.feature_row(TitleInput("Movie", 2019, 90, 1, ("Dramas", "Totally Obscure Genre")))
        assert row.loc[0, "num_genres"] == 2 and "Totally Obscure Genre" not in row.columns

    def test_probabilities_are_a_distribution_sorted_descending(self, classifier):
        proba = classifier.predict_proba(MOVIE)
        assert proba.sum() == pytest.approx(1) and proba.is_monotonic_decreasing
        assert set(proba.index) == {"Kids", "Family/Teens", "Teens", "Adults"}

    def test_sensible_predictions(self, classifier):
        assert classifier.predict_proba(MOVIE).index[0] in {"Kids", "Family/Teens"}
        assert classifier.predict_proba(SHOW).index[0] in {"Adults", "Teens"}

    def test_evaluation_artifacts(self, classifier):
        assert classifier.confusion.to_numpy().sum() == classifier.n_test
        assert list(classifier.confusion.index) == list(classifier.confusion.columns)
        assert len(classifier.cv.random_forest) == 3 and len(classifier.cv.logistic_regression) == 3
        assert classifier.importances.is_monotonic_decreasing

    def test_genre_scope_separates_movies_and_tv(self, classifier):
        assert classifier.genre_scope["Kids' TV"] == "TV Show"
        assert classifier.genre_scope["Children & Family Movies"] == "Movie"

    def test_shap_contributions_are_additive(self, classifier):
        """expected value + sum of per-feature contributions must equal the predicted probability."""
        explainer = build_explainer(classifier)
        proba = classifier.predict_proba(MOVIE)
        segment = proba.index[0]
        contributions = explain_prediction(classifier, explainer, MOVIE, segment, top_n=len(classifier.columns))
        base = explainer.expected_value[classifier.classes.index(segment)]
        assert base + contributions.sum() == pytest.approx(proba[segment], abs=1e-6)

    def test_shap_top_n_is_sorted_by_magnitude(self, classifier):
        explainer = build_explainer(classifier)
        c = explain_prediction(classifier, explainer, SHOW, "Adults", top_n=5)
        assert len(c) <= 5 and c.abs().is_monotonic_decreasing


class TestPersistence:
    def test_round_trip(self, classifier, tmp_path):
        path = save_classifier(classifier, tmp_path / "m.joblib")
        loaded = load_classifier(path)
        assert loaded is not None
        assert loaded.predict_proba(MOVIE).equals(classifier.predict_proba(MOVIE))

    def test_missing_and_corrupt_files_return_none(self, tmp_path):
        assert load_classifier(tmp_path / "absent.joblib") is None
        bad = tmp_path / "bad.joblib"
        bad.write_bytes(b"not a pickle")
        assert load_classifier(bad) is None

    def test_stale_model_is_rejected(self, classifier, tmp_path, monkeypatch):
        path = save_classifier(classifier, tmp_path / "m.joblib")
        monkeypatch.setattr(modeling, "file_fingerprint", lambda *_: "different-data")
        assert load_classifier(path) is None

    def test_load_or_train_reuses_fresh_model(self, catalog, classifier, tmp_path, monkeypatch):
        path = save_classifier(classifier, tmp_path / "m.joblib")
        monkeypatch.setattr(modeling, "train_audience_classifier", lambda *a, **k: pytest.fail("retrained"))
        assert load_or_train_classifier(catalog, path=path) is not None


class TestClustering:
    def test_cluster_result(self, catalog):
        result = cluster_catalog(catalog, 3)
        assert result.data["cluster"].nunique() == 3 and -1 < result.silhouette < 1
        assert set(result.names) == {0, 1, 2}
        assert sorted(result.profile["name"]) == [
            "International co-productions",
            "Standard single-market movies",
            "TV series",
        ]
        assert result.profile["titles"].sum() == len(result.data)

    def test_lookalike_clusters_get_distinguishing_names(self, catalog):
        names = list(cluster_catalog(catalog, 5).names.values())
        assert len(names) == len(set(names))

    def test_silhouette_is_computed_under_a_small_memory_cap(self, monkeypatch):
        import numpy as np
        import sklearn

        from netflix_analytics import modeling
        from netflix_analytics.config import SILHOUETTE_WORKING_MEMORY_MB

        seen = []

        def spy(X, labels):
            seen.append(sklearn.get_config()["working_memory"])
            return 0.5

        monkeypatch.setattr(modeling, "silhouette_score", spy)
        assert modeling._silhouette(np.zeros((4, 2)), np.array([0, 0, 1, 1])) == 0.5
        assert seen == [SILHOUETTE_WORKING_MEMORY_MB]
        assert sklearn.get_config()["working_memory"] != SILHOUETTE_WORKING_MEMORY_MB  # restored afterwards

    def test_silhouette_picks_k3(self, catalog):
        scores = silhouette_by_k(catalog)
        assert scores.index.tolist() == [2, 3, 4, 5, 6] and scores.idxmax() == 3
        assert scores[3] == pytest.approx(0.432, abs=0.002)


class TestForecast:
    def test_shapes_and_interval(self, catalog):
        fc = catalog_forecast(catalog, horizon=3)
        assert fc.future["year"].tolist() == [2021, 2022, 2023]
        assert (fc.future["lower"] <= fc.future["forecast"]).all() and (
            fc.future["forecast"] <= fc.future["upper"]
        ).all()
        assert fc.holdout["year"].tolist() == [2019, 2020]

    def test_interval_widens_with_horizon(self, catalog):
        width = (lambda f: f["upper"] - f["lower"])(catalog_forecast(catalog, horizon=4).future)
        assert width.is_monotonic_increasing

    def test_holdout_error_is_the_published_figure(self, catalog):
        assert catalog_forecast(catalog).mape == pytest.approx(0.223, abs=0.002)

    def test_holdout_model_never_saw_holdout_years(self):
        years = np.repeat(np.arange(2015, 2021), 10)  # flat 10 titles/year, 2019-2020 jump to 100
        counts = pd.DataFrame({"year_added": years})
        extra = pd.DataFrame({"year_added": np.repeat([2019, 2020], 90)})
        fc = catalog_forecast(pd.concat([counts, extra], ignore_index=True))
        assert fc.holdout["predicted"].max() < 20 < fc.holdout["actual"].min()

    def test_invalid_horizon(self, catalog):
        with pytest.raises(ValueError):
            catalog_forecast(catalog, horizon=0)
