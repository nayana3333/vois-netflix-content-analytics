"""Overview: KPIs and the four-hypothesis scorecard."""

from __future__ import annotations

import streamlit as st

from dashboard import state
from dashboard.components import insight, page_header, verdict_badge
from netflix_analytics.analysis import NOT_SUPPORTED


def render() -> None:
    df = state.catalog()
    conc = state.concentration()
    scorecard = state.scorecard()
    n_movies, n_tv = int((df["Category"] == "Movie").sum()), int((df["Category"] == "TV Show").sum())

    page_header(
        "Overview",
        "Netflix Content Strategy Analysis",
        f"A decision-science analysis of <b>{len(df):,}</b> Netflix titles: four business hypotheses, each "
        "answered with a statistical test, a held-out validation or a baseline comparison, not by eyeballing charts.",
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Titles analysed", f"{len(df):,}")
    c2.metric("Movies / TV Shows", f"{n_movies:,} / {n_tv:,}")
    c3.metric(
        "Country sourcing HHI",
        f"{conc.hhi:,.0f}",
        help="Herfindahl-Hirschman Index of primary-country share. Above 1,500 is moderately concentrated.",
    )
    c4.metric(
        "Years covered",
        f"{int(df['year_added'].min())}-{int(df['year_added'].max())}",
        help="Year each title was added to Netflix.",
    )

    st.subheader("The four hypotheses")
    cols = st.columns(4)
    for col, h in zip(cols, scorecard, strict=True):
        with col:
            st.markdown(
                f'<div class="hyp-card"><div class="hyp-code">{h.code}</div>'
                f'<div class="hyp-statement">{h.statement}</div>'
                f'<div class="hyp-evidence">{h.evidence}</div>'
                f"{verdict_badge(h.verdict)}"
                f'<div class="hyp-test" style="margin-top:10px">{h.test}</div></div>',
                unsafe_allow_html=True,
            )

    h1 = scorecard[0]
    if h1.verdict == NOT_SUPPORTED:
        insight(
            f"<b>H1 is reported as not supported</b> ({h1.evidence}). The year-to-year swings in TV-Show share are "
            "statistically indistinguishable from noise. Reporting a null result plainly, instead of showcasing only the "
            "wins, is the reason to test hypotheses rather than read charts.",
            tone="warn",
            label="Honest reporting",
        )

    with st.expander("How each verdict is decided"):
        st.markdown(
            "- **H1** regress each year's TV-Show share on year (2015-2020); supported only if *p* < 0.05.\n"
            "- **H2** regress yearly title counts on year for each of the 8 biggest genres; supported if at least 3 trend significantly.\n"
            "- **H3** Herfindahl-Hirschman Index of primary-country shares, titles without a listed country excluded; supported above 1,500.\n"
            "- **H4** Random Forest accuracy on a stratified 25% held-out set versus always guessing the most common segment; supported if it wins by more than 10 points.\n\n"
            "2021 is a partial year (the extract ends in mid-January), so trend tests use 2015-2020."
        )
    st.caption(
        "Significance level: 5% for every test. Numbers on this page are computed from the dataset at load time, not hard-coded."
    )
