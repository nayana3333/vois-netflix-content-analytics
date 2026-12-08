"""Catalog growth forecast with honest validation."""

from __future__ import annotations

import streamlit as st

from dashboard import charts, state
from dashboard.components import insight, page_header, show_chart


def render() -> None:
    page_header(
        "Forecast",
        "Catalog growth forecast",
        "How many titles will be added next year? A linear trend is fitted on 2015-2020 and checked on two years it never saw, "
        "so the error you see is the honest one, not training-set fit.",
    )
    horizon = st.slider("Forecast horizon (years after 2020)", 1, 5, 2)
    fc = state.forecast(horizon)
    show_chart(charts.forecast_chart(fc))

    c1, c2 = st.columns(2)
    c1.metric(
        "Holdout error (MAPE)",
        f"{fc.mape:.1%}",
        help="Mean absolute percentage error on 2019-2020, years the model was not fitted on.",
    )
    first = fc.future.iloc[0]
    c2.metric(
        f"{int(first['year'])} forecast",
        f"{first['forecast']:,.0f} titles",
        f"95% range {first['lower']:,.0f} to {first['upper']:,.0f}",
        delta_color="off",
        delta_arrow="off",
    )

    h = fc.holdout
    overshoot = (h["predicted"].iloc[-1] / h["actual"].iloc[-1] - 1) * 100
    insight(
        f"Fitted on earlier years, the straight-line trend overshot {int(h['year'].iloc[-1])} by <b>{overshoot:.0f}%</b> "
        f"(predicted {h['predicted'].iloc[-1]:,.0f}, actual {h['actual'].iloc[-1]:,.0f}), a dip consistent with COVID-era production slowdowns. "
        "Present forecasts as a range, as the shaded band does, not as a single confident number.",
        tone="warn",
        label="Read with care",
    )
    with st.expander("Forecast and holdout tables"):
        st.dataframe(
            fc.future.round(0).astype({"year": int}),
            hide_index=True,
            width="stretch",
            column_config={"year": st.column_config.NumberColumn("Year", format="%d")},
        )
        st.dataframe(
            h.round(0).astype({"year": int}),
            hide_index=True,
            width="stretch",
            column_config={"year": st.column_config.NumberColumn("Holdout year", format="%d")},
        )
