"""Cached accessors that connect the Streamlit app to the analysis package.

Cached functions only take hashable primitives and read the catalog themselves; that
avoids hashing a DataFrame full of list columns on every call and guarantees one
computation per distinct set of parameters, however many widgets trigger reruns.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from netflix_analytics import analysis, data, modeling


@st.cache_data(show_spinner="Loading catalog…")
def catalog() -> pd.DataFrame:
    return data.load_catalog()


@st.cache_data
def quality_report() -> dict:
    return data.data_quality_report()


@st.cache_resource(show_spinner="Loading the audience model…")
def classifier() -> modeling.AudienceClassifier:
    return modeling.load_or_train_classifier(catalog())


@st.cache_resource(show_spinner="Preparing the SHAP explainer…")
def explainer():
    return modeling.build_explainer(classifier())


@st.cache_data
def content_mix() -> pd.DataFrame:
    return analysis.yearly_content_mix(catalog())


@st.cache_data(show_spinner=False)
def genre_trends(genres: tuple[str, ...]) -> pd.DataFrame:
    return analysis.genre_trends(catalog(), list(genres))


@st.cache_data
def genre_counts(genre: str) -> pd.Series:
    return analysis.genre_yearly_counts(catalog(), genre)


@st.cache_data
def all_genres() -> list[str]:
    return catalog()["genres_list"].explode().value_counts().index.tolist()


@st.cache_data
def top_genres() -> list[str]:
    return analysis.top_genres(catalog())


@st.cache_data
def concentration() -> analysis.CountryConcentration:
    return analysis.country_concentration(catalog())


@st.cache_data
def audience() -> analysis.AudienceAssociation:
    return analysis.audience_association(catalog())


@st.cache_data(show_spinner="Scoring k = 2…6 with silhouette analysis…")
def silhouettes() -> pd.Series:
    return modeling.silhouette_by_k(catalog())


@st.cache_data(show_spinner="Clustering titles…")
def clusters(k: int) -> modeling.ClusterResult:
    return modeling.cluster_catalog(catalog(), k)


@st.cache_data
def forecast(horizon: int) -> modeling.Forecast:
    return modeling.catalog_forecast(catalog(), horizon=horizon)


@st.cache_data
def scorecard() -> list[analysis.HypothesisResult]:
    clf = classifier()
    return analysis.hypothesis_scorecard(catalog(), clf.test_accuracy, clf.baseline_accuracy)
