"""H3: how concentrated is content sourcing by country?"""

from __future__ import annotations

import streamlit as st

from dashboard import charts, state
from dashboard.components import insight, page_header, show_chart
from netflix_analytics.config import HHI_CONCENTRATION_THRESHOLD, HHI_HIGH_THRESHOLD


def render() -> None:
    conc = state.concentration()
    page_header(
        "H3 · Sourcing",
        "Where Netflix sources its content",
        "How concentrated is content sourcing by country, and is that a strategic risk? "
        "Measured with the Herfindahl-Hirschman Index (HHI), the standard concentration metric in antitrust and portfolio-risk analysis.",
    )

    top_n = st.slider("Countries to show", 5, 25, 12)
    show_chart(charts.country_bar(conc.counts, top_n))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "HHI",
        f"{conc.hhi:,.0f}",
        conc.label,
        delta_color="off",
        delta_arrow="off",
        help=f"Below {HHI_CONCENTRATION_THRESHOLD:,}: unconcentrated. {HHI_CONCENTRATION_THRESHOLD:,}-{HHI_HIGH_THRESHOLD:,}: moderate. Above {HHI_HIGH_THRESHOLD:,}: high.",
    )
    m2.metric("Top-5 countries", f"{conc.top5_share:.1f}%", help="Share of titles with a known country.")
    m3.metric("United States alone", f"{conc.us_share:.1f}%")
    m4.metric(
        "Titles with a known country",
        f"{conc.known_share:.1f}%",
        f"{conc.n_unknown:,} unknown",
        delta_color="off",
        delta_arrow="off",
        help="Titles with no listed country are left out of the shares: 'Unknown' is a data gap, not a supplier.",
    )

    if conc.hhi > HHI_CONCENTRATION_THRESHOLD:
        insight(
            f"HHI of <b>{conc.hhi:,.0f}</b> ({conc.label.lower()}), with the US at {conc.us_share:.0f}% and the top five countries at "
            f"{conc.top5_share:.0f}% of titles. Single-market dependency is a diversification risk worth managing.",
            tone="warn",
        )
    else:
        insight(f"HHI of <b>{conc.hhi:,.0f}</b>: sourcing is well diversified across countries.", tone="good")
    st.caption(
        "Primary country is the first country listed for a title; co-productions are counted once, under their first-listed country."
    )
