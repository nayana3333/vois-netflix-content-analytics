"""Every figure builder must produce a populated Plotly figure from real data."""

import plotly.graph_objects as go
import pytest

from dashboard import charts
from netflix_analytics import analysis, modeling
from netflix_analytics.modeling import TitleInput


@pytest.fixture(scope="module")
def figures(catalog, classifier):
    mix = analysis.yearly_content_mix(catalog)
    trend = analysis.tv_share_trend(mix)
    genres = analysis.genre_trends(catalog)
    counts = analysis.genre_yearly_counts(catalog, "Dramas")
    conc = analysis.country_concentration(catalog)
    assoc = analysis.audience_association(catalog)
    clusters = modeling.cluster_catalog(catalog, 3)
    title = TitleInput("Movie", 2019, 95, 1, ("Comedies",))
    proba = classifier.predict_proba(title)
    contrib = modeling.explain_prediction(classifier, modeling.build_explainer(classifier), title, proba.index[0])
    return {
        "additions": charts.additions_by_category(mix),
        "tv_share": charts.tv_share_chart(mix, trend),
        "genre_slope": charts.genre_slope_chart(genres),
        "genre_series": charts.genre_series_chart(counts, analysis.trend_test(counts.index, counts.values), "Dramas"),
        "country": charts.country_bar(conc.counts, 10),
        "segments": charts.segment_mix_chart(assoc),
        "silhouette": charts.silhouette_chart(modeling.silhouette_by_k(catalog, range(2, 4)), 3),
        "scatter": charts.cluster_scatter(clusters.data, clusters.names, "duration_num", "num_countries"),
        "proba": charts.probability_chart(proba),
        "shap": charts.shap_chart(contrib, proba.index[0]),
        "importance": charts.importance_chart(classifier.importances),
        "cv": charts.cv_chart(classifier.cv, classifier.baseline_accuracy),
        "confusion": charts.confusion_chart(classifier.confusion),
        "forecast": charts.forecast_chart(modeling.catalog_forecast(catalog)),
    }


def test_all_figures_are_populated(figures):
    for name, fig in figures.items():
        assert isinstance(fig, go.Figure), name
        assert len(fig.data) > 0, name
        assert fig.layout.template is not None and fig.layout.height, name


def test_no_dual_axis_charts(figures):
    for name, fig in figures.items():
        assert "yaxis2" not in fig.layout.to_plotly_json(), f"{name} uses a second y-axis"


def test_segment_colours_are_stable_across_charts(figures):
    seg = {t.name: t.marker.color for t in figures["segments"].data}
    proba = figures["proba"].data[0]
    for label, colour in zip(proba.y, proba.marker.color, strict=True):
        assert seg[label] == colour


def test_pretty_feature_labels():
    assert charts.pretty_feature("cat_TV Show") == "Is a TV Show"
    assert charts.pretty_feature("duration_num") == "Duration"
    assert charts.pretty_feature("Kids' TV") == "Kids' TV"
