"""K-Means clustering of the catalog."""

from __future__ import annotations

import streamlit as st

from dashboard import charts, state
from dashboard.components import insight, page_header, show_chart
from netflix_analytics.config import CLUSTER_FEATURES


def render() -> None:
    page_header(
        "Segmentation",
        "Content clusters (K-Means)",
        "Does the catalog fall into natural cohorts? The number of clusters is chosen by silhouette score rather than assumed, "
        "and each cluster is named from its profile.",
    )

    scores = state.silhouettes()
    best_k = int(scores.idxmax())
    left, right = st.columns([1, 2], gap="large")
    with left:
        k = st.slider(
            "Number of clusters (k)",
            int(scores.index.min()),
            int(scores.index.max()),
            best_k,
            help=f"The silhouette search picks k = {best_k}.",
        )
        result = state.clusters(k)
        st.metric(
            "Silhouette score",
            f"{result.silhouette:.3f}",
            "best k" if k == best_k else f"best is k = {best_k} ({scores[best_k]:.3f})",
            delta_color="off",
            delta_arrow="off",
            help="Higher is better: how well each title fits its own cluster versus the nearest other one.",
        )
        show_chart(charts.silhouette_chart(scores, k))
    with right:
        a, b = st.columns(2)
        x = a.selectbox("X axis", CLUSTER_FEATURES, index=0, format_func=charts.FEATURE_LABELS.get)
        y = b.selectbox("Y axis", CLUSTER_FEATURES, index=3, format_func=charts.FEATURE_LABELS.get)
        show_chart(charts.cluster_scatter(result.data, result.names, x, y))

    st.subheader("Cluster profiles")
    st.dataframe(
        result.profile,
        width="stretch",
        column_config={
            "name": "Cohort",
            "duration_num": st.column_config.NumberColumn("Duration", help="Minutes for movies, seasons for TV shows"),
            "year_added": st.column_config.NumberColumn("Year added", format="%.1f"),
            "num_genres": "Genres",
            "num_countries": "Countries",
            "is_movie": st.column_config.NumberColumn("Share movies", format="%.2f"),
            "titles": st.column_config.NumberColumn("Titles", format="%d"),
        },
    )
    insight(
        f"At k = {best_k} the silhouette search separates <b>TV series</b>, <b>international co-productions</b> (many production countries) "
        "and <b>standard single-market movies</b>. Higher k mostly splits the same cohorts by runtime or genre breadth, with a lower silhouette. "
        "Discrete features are jittered in the scatter plot for readability; the table shows the true means."
    )
