"""Audience segment mix by content category."""

from __future__ import annotations

import streamlit as st

from dashboard import charts, state
from dashboard.components import format_p, insight, page_header, show_chart


def render() -> None:
    assoc = state.audience()
    page_header(
        "Audience",
        "Audience segments by category",
        "Are Movies and TV Shows used differently to target audiences? Ratings are grouped into Kids, Family/Teens, Teens and Adults; "
        "unrated titles are excluded. This sets up the classifier on the Predict page.",
    )

    show_chart(charts.segment_mix_chart(assoc))

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Chi-square test",
        f"χ² = {assoc.chi2:.1f}",
        f"{format_p(assoc.p_value)} · dof {assoc.dof}",
        delta_color="off",
        delta_arrow="off",
        help="Tests whether category and audience segment are independent.",
    )
    m2.metric(
        "Effect size (Cramér's V)",
        f"{assoc.cramers_v:.2f}",
        assoc.effect_label,
        delta_color="off",
        delta_arrow="off",
        help="Chi-square is almost always significant with thousands of titles; Cramér's V says how strong the link really is.",
    )
    m3.metric("Titles with a usable rating", f"{int(assoc.counts.to_numpy().sum()):,}")

    pct = assoc.percent
    gap = (pct.loc["TV Show"] - pct.loc["Movie"]).sort_values()
    more_tv, more_movie = gap.index[-1], gap.index[0]
    insight(
        f"Category and audience are statistically associated ({format_p(assoc.p_value)}), but the effect is <b>{assoc.effect_label}</b> "
        f"(V = {assoc.cramers_v:.2f}). TV Shows carry proportionally more <b>{more_tv}</b> content "
        f"({pct.loc['TV Show', more_tv]:.0f}% vs {pct.loc['Movie', more_tv]:.0f}% of Movies); Movies lean toward <b>{more_movie}</b> "
        f"({pct.loc['Movie', more_movie]:.0f}% vs {pct.loc['TV Show', more_movie]:.0f}%)."
    )
    with st.expander("Counts behind the percentages"):
        st.dataframe(assoc.counts, width="stretch")
