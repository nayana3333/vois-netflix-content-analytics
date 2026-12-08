"""Netflix Content Strategy Analysis: Streamlit entry point.

    streamlit run app.py

This file only wires things together: page config, theme CSS, navigation and the
sidebar. Analysis lives in ``netflix_analytics/`` and each page in ``dashboard/views/``.
"""

from __future__ import annotations

import logging

import streamlit as st

from dashboard import state
from dashboard.style import inject_css
from dashboard.views import (
    audience_segments,
    clustering,
    content_mix,
    country_sourcing,
    data_explorer,
    genre_growth,
    growth_forecast,
    model_comparison,
    overview,
    predict_title,
)
from netflix_analytics.data import DataValidationError

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

REPO_URL = "https://github.com/nayana3333/vois-netflix-content-analytics"

st.set_page_config(
    page_title="Netflix Content Strategy Analysis",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="auto",
    menu_items={
        "Report a bug": f"{REPO_URL}/issues",
        "About": "Netflix Content Strategy Analysis · VOIS × Edunet data analysis internship project.",
    },
)
inject_css()

try:
    state.catalog()
except DataValidationError as exc:
    st.error(f"Could not load the dataset. {exc}")
    st.stop()

NAVIGATION = {
    "Analysis": [
        st.Page(overview.render, title="Overview", icon=":material/dashboard:", url_path="overview", default=True),
        st.Page(content_mix.render, title="Content Mix", icon=":material/stacked_bar_chart:", url_path="content-mix"),
        st.Page(genre_growth.render, title="Genre Growth", icon=":material/trending_up:", url_path="genre-growth"),
        st.Page(
            country_sourcing.render, title="Country Sourcing", icon=":material/public:", url_path="country-sourcing"
        ),
        st.Page(
            audience_segments.render, title="Audience Segments", icon=":material/groups:", url_path="audience-segments"
        ),
    ],
    "Machine learning": [
        st.Page(clustering.render, title="Clustering", icon=":material/scatter_plot:", url_path="clustering"),
        st.Page(predict_title.render, title="Predict a Title", icon=":material/auto_awesome:", url_path="predict"),
        st.Page(
            model_comparison.render,
            title="Model Evaluation",
            icon=":material/compare_arrows:",
            url_path="model-evaluation",
        ),
        st.Page(growth_forecast.render, title="Growth Forecast", icon=":material/show_chart:", url_path="forecast"),
    ],
    "Data": [
        st.Page(data_explorer.render, title="Data Explorer", icon=":material/table_view:", url_path="explorer"),
    ],
}

page = st.navigation(NAVIGATION)

with st.sidebar:
    st.divider()
    st.markdown(
        "**Netflix Content Strategy Analysis**\n\n"
        '<div class="sidebar-note">Data Analysis Internship project, Vodafone Idea Foundation (VOIS) × Edunet Foundation.<br>'
        f'Built by Nayana S · <a href="{REPO_URL}" target="_blank">Source on GitHub</a></div>',
        unsafe_allow_html=True,
    )

page.run()
