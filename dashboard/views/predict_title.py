"""H4: live audience-segment prediction with a per-prediction SHAP explanation."""

from __future__ import annotations

import streamlit as st

from dashboard import charts, state
from dashboard.components import insight, page_header, show_chart
from netflix_analytics.modeling import TitleInput, explain_prediction

PRESETS = {  # one example per audience segment
    "Kids' TV series": dict(category="TV Show", year=2019, duration=2, countries=1, genres=["Kids' TV"]),
    "Family comedy film": dict(
        category="Movie", year=2019, duration=90, countries=1, genres=["Children & Family Movies", "Comedies"]
    ),
    "Teen romance film": dict(
        category="Movie", year=2019, duration=100, countries=1, genres=["Romantic Movies", "Comedies"]
    ),
    "Crime drama series": dict(
        category="TV Show", year=2018, duration=3, countries=1, genres=["Crime TV Shows", "TV Dramas"]
    ),
}
DURATION = {  # category -> (label, min, max, default)
    "Movie": ("Runtime (minutes)", 40, 200, 95),
    "TV Show": ("Seasons", 1, 15, 2),
}


def _apply_preset() -> None:
    preset = PRESETS.get(st.session_state.get("pt_preset"))
    if not preset:
        return
    cat = preset["category"]
    st.session_state.update(
        {
            "pt_category": cat,
            "pt_year": preset["year"],
            f"pt_duration_{cat}": preset["duration"],
            "pt_countries": preset["countries"],
            f"pt_genres_{cat}": preset["genres"],
        }
    )


def _genre_options(clf, category: str) -> list[str]:
    return [g for g in clf.top_genres if clf.genre_scope.get(g) in (category, "Both")]


def render() -> None:
    clf = state.classifier()
    page_header(
        "H4 · Classifier",
        "Predict a title's audience segment",
        f"Can a title's target audience be predicted from metadata alone? A Random Forest reaches <b>{clf.test_accuracy:.0%}</b> accuracy "
        f"on unseen titles versus <b>{clf.baseline_accuracy:.0%}</b> for always guessing '{clf.baseline_label}'. "
        "Describe a hypothetical title and watch the prediction and its explanation update.",
    )

    form, result = st.columns([2, 3], gap="large")
    with form, st.container(border=True):
        st.selectbox(
            "Start from an example",
            list(PRESETS),
            index=None,
            placeholder="Choose an example…",
            key="pt_preset",
            on_change=_apply_preset,
        )
        category = st.segmented_control(
            "Category", ["Movie", "TV Show"], default="Movie", required=True, key="pt_category"
        )
        year = st.slider("Year added to Netflix", 2010, 2021, 2019, key="pt_year")
        label, lo, hi, default = DURATION[category]
        duration = st.slider(label, lo, hi, default, key=f"pt_duration_{category}")
        countries = st.slider("Production countries", 1, 8, 1, key="pt_countries")
        options = _genre_options(clf, category)
        genres = st.multiselect(
            "Genres",
            options,
            default=options[:1],
            key=f"pt_genres_{category}",
            help="The 15 most common genre tags, filtered to those that occur for this category.",
        )

    with result:
        if not genres:
            st.info("Pick at least one genre to get a prediction.")
            return
        title = TitleInput(category, year, duration, countries, tuple(genres))
        proba = clf.predict_proba(title)
        segment = proba.index[0]

        st.markdown(
            f'<div class="prediction"><div class="sub">Predicted audience segment</div>'
            f'<div class="seg">{segment}</div>'
            f'<div class="sub">{proba.iloc[0]:.0%} model confidence · runner-up: {proba.index[1]} ({proba.iloc[1]:.0%})</div></div>',
            unsafe_allow_html=True,
        )
        show_chart(charts.probability_chart(proba))

    st.divider()
    contributions = explain_prediction(clf, state.explainer(), title, segment)
    show_chart(charts.shap_chart(contributions, segment))
    st.caption(
        "SHAP values split this one prediction into per-feature contributions. Red bars push the title toward "
        f"'{segment}'; blue bars push it away. Unlike global feature importance, this explains the specific title above."
    )

    weakest = clf.report.loc[list(clf.classes)].sort_values("f1-score").index[0]
    insight(
        f"Treat the model as a <b>first-pass triage aid</b>. It is weakest on <b>{weakest}</b> "
        f"(F1 {clf.report.loc[weakest, 'f1-score']:.2f}), so predictions for that segment deserve human review. "
        "See the Model Evaluation page for the full evidence.",
        tone="warn",
        label="How far to trust it",
    )
