"""H2: which genres are structurally growing?"""

from __future__ import annotations

import streamlit as st

from dashboard import charts, state
from dashboard.components import insight, page_header, show_chart
from netflix_analytics.analysis import trend_test


def render() -> None:
    page_header(
        "H2 · Genres",
        "Genre growth, 2015-2020",
        "Which genres are structurally growing, with statistical significance rather than eyeballing? "
        "Each genre's yearly title count is regressed on year; a genre only counts as growing if its trend is significant.",
    )

    defaults = state.top_genres()
    chosen = st.multiselect(
        "Genres to compare",
        state.all_genres(),
        default=defaults,
        help="Defaults to the 8 genres with the most titles. Genres with fewer than 4 years of data are skipped.",
    )
    if not chosen:
        st.info("Pick at least one genre to see its trend.")
        return
    trends = state.genre_trends(tuple(chosen))
    if trends.empty:
        st.warning("None of the selected genres has 4+ years of data in 2015-2020. Try adding larger genres.")
        return

    show_chart(charts.genre_slope_chart(trends))

    n_sig = int(trends["significant"].sum())
    growing = trends[trends["significant"] & (trends["yearly_slope"] > 0)]
    if len(growing):
        names = ", ".join(growing["genre"].head(3))
        insight(
            f"<b>{n_sig} of {len(trends)}</b> selected genres show a statistically significant trend. "
            f"The strongest are {names}: these are the defensible bets for continued acquisition budget. "
            "Grey bars may look like growth but are not distinguishable from noise.",
            tone="good",
        )
    else:
        insight("No selected genre shows a statistically significant trend.", tone="warn")

    st.dataframe(
        trends,
        hide_index=True,
        width="stretch",
        column_config={
            "genre": "Genre",
            "titles": st.column_config.NumberColumn("Titles 2015-20", format="%d"),
            "yearly_slope": st.column_config.NumberColumn("Slope (titles / year)", format="%+.1f"),
            "p_value": st.column_config.NumberColumn("p-value", format="%.4f"),
            "significant": st.column_config.CheckboxColumn("Significant (p < 0.05)"),
        },
    )

    st.subheader("Look at one genre")
    genre = st.selectbox("Genre", trends["genre"].tolist(), label_visibility="collapsed")
    counts = state.genre_counts(genre)
    show_chart(charts.genre_series_chart(counts, trend_test(counts.index, counts.values), genre))
