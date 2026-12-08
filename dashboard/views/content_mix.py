"""H1: is the catalog shifting toward TV Shows?"""

from __future__ import annotations

import streamlit as st

from dashboard import charts, state
from dashboard.components import format_p, insight, page_header, show_chart
from netflix_analytics.analysis import tv_share_trend


def render() -> None:
    mix = state.content_mix()
    trend = tv_share_trend(mix)

    page_header(
        "H1 · Content mix",
        "Movies vs TV Shows",
        "Is Netflix shifting its investment toward TV Shows, and is that shift statistically real? "
        "We test the <i>share</i> of TV Shows, not raw counts, because raw counts rise every year simply as the catalog grows.",
    )

    left, right = st.columns(2)
    with left:
        show_chart(charts.additions_by_category(mix))
    with right:
        show_chart(charts.tv_share_chart(mix, trend))

    first, last = mix.index.min(), mix.index.max()
    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Trend", f"{trend.slope * 100:+.2f} pts/yr", help="Slope of the TV-Show share (in percentage points) on year."
    )
    m2.metric(
        "Significance",
        format_p(trend.p_value),
        "significant" if trend.significant else "not significant",
        delta_color="normal" if trend.significant else "off",
        delta_arrow="off",
    )
    m3.metric("R²", f"{trend.r_squared:.2f}", help="Share of the year-to-year variation explained by a straight line.")
    m4.metric(f"TV share {first} → {last}", f"{mix.loc[first, 'tv_share']:.0%} → {mix.loc[last, 'tv_share']:.0%}")

    if trend.significant:
        insight(
            f"TV-Show share is trending {'up' if trend.slope > 0 else 'down'} by {abs(trend.slope) * 100:.1f} points a year "
            f"({format_p(trend.p_value)}). The shift is real enough to plan around.",
            tone="good",
        )
    else:
        peak, low = mix["tv_share"].idxmax(), mix["tv_share"].idxmin()
        insight(
            f"TV share swings between {mix['tv_share'].min():.0%} ({low}) and {mix['tv_share'].max():.0%} ({peak}) with no "
            f"consistent direction ({format_p(trend.p_value)}, R² = {trend.r_squared:.2f}). Do not commit production budget "
            "to a TV-Show pivot on this evidence alone.",
            tone="warn",
        )
