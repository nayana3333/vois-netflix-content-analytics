"""Plotly figure builders. Pure functions: data in, ``go.Figure`` out (no Streamlit calls)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from dashboard.style import (
    AWAY,
    CATEGORY_COLORS,
    MUTED,
    PALETTE,
    SEGMENT_COLORS,
    SURFACE,
    TEXT,
    TEXT_MUTED,
    TOWARD,
    style_figure,
)
from netflix_analytics.analysis import AudienceAssociation, TrendTest
from netflix_analytics.modeling import CrossValidation, Forecast

FEATURE_LABELS = {
    "duration_num": "Duration (minutes, or seasons for TV)",
    "year_added": "Year added",
    "num_genres": "Number of genre tags",
    "num_countries": "Number of countries",
    "is_movie": "Is a movie (1) / TV show (0)",
}
_DISCRETE = {"year_added", "num_genres", "num_countries", "is_movie"}
_YEAR_AXIS = dict(tickmode="linear", dtick=1, tickformat="d")
_GAP = dict(color=SURFACE, width=2)  # 2px surface-coloured gap between stacked / adjacent fills


def pretty_feature(name: str) -> str:
    """Human label for a model feature column."""
    if name.startswith("cat_"):
        return f"Is a {name[4:]}"
    return {
        "duration_num": "Duration",
        "year_added": "Year added",
        "num_genres": "Number of genres",
        "num_countries": "Number of countries",
    }.get(name, name)


# ------------------------------------------------------------------ content mix
def additions_by_category(mix: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for category in ("Movie", "TV Show"):
        fig.add_bar(
            x=mix.index,
            y=mix[category],
            name=category,
            marker=dict(color=CATEGORY_COLORS[category], line=_GAP),
            hovertemplate="%{x}: %{y:,} titles<extra>" + category + "</extra>",
        )
    fig.update_layout(barmode="stack", xaxis=_YEAR_AXIS, yaxis_title="Titles added")
    return style_figure(fig, "Titles added per year", height=340)


def tv_share_chart(mix: pd.DataFrame, trend: TrendTest) -> go.Figure:
    share = mix["tv_share"] * 100
    fig = go.Figure()
    fig.add_scatter(
        x=mix.index,
        y=share,
        mode="lines+markers",
        name="TV Show share",
        line=dict(color=CATEGORY_COLORS["TV Show"], width=2),
        marker=dict(size=9, line=_GAP),
        hovertemplate="%{x}: %{y:.1f}% TV Shows<extra></extra>",
    )
    fig.add_scatter(
        x=mix.index,
        y=trend.predict(mix.index) * 100,
        mode="lines",
        name="Linear trend",
        line=dict(color=TEXT_MUTED, width=2, dash="dash"),
        hoverinfo="skip",
    )
    fig.update_layout(
        xaxis=_YEAR_AXIS, yaxis=dict(title="% of that year's additions", range=[0, max(60, share.max() * 1.2)])
    )
    return style_figure(fig, "TV Show share of yearly additions", height=340)


# ------------------------------------------------------------------ genres
def genre_slope_chart(trends: pd.DataFrame) -> go.Figure:
    fig = go.Figure()
    for significant, name, colour in ((True, "Significant (p < 0.05)", PALETTE[0]), (False, "Not significant", MUTED)):
        part = trends[trends["significant"] == significant]
        fig.add_bar(
            x=part["yearly_slope"],
            y=part["genre"],
            orientation="h",
            name=name,
            marker=dict(color=colour, line=_GAP),
            text=part["yearly_slope"].map(lambda v: f"{v:+.0f}"),
            textposition="outside",
            cliponaxis=False,
            customdata=part[["p_value", "titles"]],
            hovertemplate="<b>%{y}</b><br>%{x:+.1f} titles / year<br>p = %{customdata[0]:.4f} · %{customdata[1]:,} titles<extra></extra>",
        )
    fig.update_layout(
        yaxis=dict(autorange="reversed", title=None), xaxis_title="Change in titles added, per year", barmode="overlay"
    )
    return style_figure(fig, "Genre growth trend, 2015-2020", height=max(300, 44 * len(trends) + 110))


def genre_series_chart(counts: pd.Series, trend: TrendTest, genre: str) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(
        x=counts.index,
        y=counts.values,
        mode="lines+markers",
        name="Titles added",
        line=dict(color=PALETTE[0], width=2),
        marker=dict(size=9, line=_GAP),
        hovertemplate="%{x}: %{y:,} titles<extra></extra>",
    )
    fig.add_scatter(
        x=counts.index,
        y=trend.predict(counts.index),
        mode="lines",
        name="Linear trend",
        line=dict(color=TEXT_MUTED, width=2, dash="dash"),
        hoverinfo="skip",
    )
    fig.update_layout(xaxis=_YEAR_AXIS, yaxis_title="Titles added", yaxis_rangemode="tozero")
    return style_figure(fig, f"{genre}: titles added per year", height=320)


# ------------------------------------------------------------------ countries
def country_bar(counts: pd.Series, top_n: int) -> go.Figure:
    top = counts.head(top_n)
    share = top / counts.sum() * 100
    fig = go.Figure(
        go.Bar(
            x=top.values,
            y=top.index,
            orientation="h",
            marker=dict(color=PALETTE[0], line=_GAP),
            text=[f"{v:,}  ({s:.1f}%)" for v, s in zip(top.values, share, strict=True)],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="<b>%{y}</b><br>%{x:,} titles<extra></extra>",
        )
    )
    fig.update_layout(
        yaxis=dict(autorange="reversed", title=None),
        xaxis=dict(title="Titles (primary country)", range=[0, top.max() * 1.25]),
    )
    return style_figure(fig, f"Top {top_n} sourcing countries", height=max(320, 30 * top_n + 120))


# ------------------------------------------------------------------ audience
def segment_mix_chart(assoc: AudienceAssociation) -> go.Figure:
    fig = go.Figure()
    for segment in assoc.percent.columns:
        pct = assoc.percent[segment]
        fig.add_bar(
            y=pct.index,
            x=pct.values,
            name=segment,
            orientation="h",
            marker=dict(color=SEGMENT_COLORS[segment], line=_GAP),
            text=[f"{v:.0f}%" for v in pct.values],
            textposition="inside",
            insidetextanchor="middle",
            customdata=assoc.counts[segment],
            textfont=dict(color=SURFACE),
            hovertemplate="<b>%{y}</b> · " + segment + "<br>%{x:.1f}% (%{customdata:,} titles)<extra></extra>",
        )
    fig.update_layout(
        barmode="stack",
        xaxis=dict(title="% of category", range=[0, 100]),
        yaxis=dict(title=None, autorange="reversed"),
        legend_traceorder="normal",
    )
    return style_figure(fig, "Audience segment mix by category", height=260)


# ------------------------------------------------------------------ clustering
def silhouette_chart(scores: pd.Series, chosen_k: int) -> go.Figure:
    best = int(scores.idxmax())
    fig = go.Figure(
        go.Scatter(
            x=scores.index,
            y=scores.values,
            mode="lines+markers",
            line=dict(color=PALETTE[0], width=2),
            marker=dict(
                size=[13 if k == chosen_k else 8 for k in scores.index],
                color=[PALETTE[1] if k == chosen_k else PALETTE[0] for k in scores.index],
                line=_GAP,
            ),
            hovertemplate="k = %{x}: silhouette %{y:.3f}<extra></extra>",
        )
    )
    fig.add_annotation(
        x=best, y=scores[best], text=f"best: k = {best}", showarrow=False, yshift=18, font=dict(color=TEXT_MUTED)
    )
    fig.update_layout(
        xaxis=dict(title="Number of clusters (k)", tickmode="linear", dtick=1), yaxis_title="Silhouette score"
    )
    return style_figure(fig, "Silhouette score by k", height=300)


def cluster_scatter(data: pd.DataFrame, names: dict[int, str], x: str, y: str, sample: int = 2500) -> go.Figure:
    frame = data.sample(min(sample, len(data)), random_state=42)
    rng = np.random.default_rng(42)

    def jittered(col: str) -> np.ndarray:  # discrete features pile up on one point; jitter is visual only
        spread = 0.12 if col == "is_movie" else 0.22
        return frame[col].to_numpy(float) + (rng.uniform(-spread, spread, len(frame)) if col in _DISCRETE else 0)

    jx, jy = jittered(x), jittered(y)
    symbols = ["circle", "diamond", "square", "triangle-up", "cross", "x"]
    fig = go.Figure()
    for i, cluster in enumerate(sorted(frame["cluster"].unique())):
        mask = (frame["cluster"] == cluster).to_numpy()
        fig.add_scatter(
            x=jx[mask],
            y=jy[mask],
            mode="markers",
            name=f"C{cluster} · {names[int(cluster)]}",
            marker=dict(color=PALETTE[i % len(PALETTE)], symbol=symbols[i % len(symbols)], size=7, opacity=0.65),
            customdata=frame.loc[mask, [x, y, "Title"]].to_numpy(),
            hovertemplate="<b>%{customdata[2]}</b><br>"
            + FEATURE_LABELS[x]
            + ": %{customdata[0]}<br>"
            + FEATURE_LABELS[y]
            + ": %{customdata[1]}<extra></extra>",
        )
    fig.update_layout(
        xaxis_title=FEATURE_LABELS[x],
        yaxis_title=FEATURE_LABELS[y],
        legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="left", x=0),
    )
    return style_figure(fig, f"Clusters (random sample of {len(frame):,} titles)", height=460)


# ------------------------------------------------------------------ classifier
def probability_chart(proba: pd.Series) -> go.Figure:
    top = proba.index[0]
    fig = go.Figure(
        go.Bar(
            x=proba.values,
            y=proba.index,
            orientation="h",
            marker=dict(color=[SEGMENT_COLORS[s] for s in proba.index], opacity=1, line=_GAP),
            text=[f"{p:.0%}" for p in proba.values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    fig.update_traces(marker_opacity=[1.0 if s == top else 0.45 for s in proba.index])
    fig.update_layout(
        yaxis=dict(autorange="reversed", title=None),
        xaxis=dict(range=[0, min(1.0, proba.max() + 0.2)], tickformat=".0%", title="Probability"),
    )
    return style_figure(fig, "Class probabilities", height=260)


def shap_chart(contributions: pd.Series, segment: str) -> go.Figure:
    labels = [pretty_feature(f) for f in contributions.index]
    toward = contributions.values > 0
    fig = go.Figure(
        go.Bar(
            x=contributions.values,
            y=labels,
            orientation="h",
            marker=dict(color=[TOWARD if t else AWAY for t in toward], line=_GAP),
            text=[f"{v:+.3f}" for v in contributions.values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:+.3f}<extra></extra>",
        )
    )
    fig.update_layout(
        yaxis=dict(autorange="reversed", title=None),
        xaxis=dict(title=f"SHAP value (push toward '{segment}')", zeroline=True),
    )
    return style_figure(fig, "Why this prediction? Per-feature contribution", height=max(280, 36 * len(labels) + 110))


def importance_chart(importances: pd.Series, n: int = 10) -> go.Figure:
    top = importances.head(n)
    fig = go.Figure(
        go.Bar(
            x=top.values,
            y=[pretty_feature(f) for f in top.index],
            orientation="h",
            marker=dict(color=PALETTE[0], line=_GAP),
            text=[f"{v:.1%}" for v in top.values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: %{x:.1%}<extra></extra>",
        )
    )
    fig.update_layout(
        yaxis=dict(autorange="reversed", title=None), xaxis=dict(title="Share of forest importance", tickformat=".0%")
    )
    return style_figure(fig, f"Top {n} features the Random Forest relies on", height=max(300, 34 * n + 110))


def cv_chart(cv: CrossValidation, baseline: float) -> go.Figure:
    models = {"Logistic Regression": (cv.logistic_regression, MUTED), "Random Forest": (cv.random_forest, PALETTE[0])}
    fig = go.Figure()
    for name, (scores, colour) in models.items():
        fig.add_bar(
            x=[name],
            y=[scores.mean()],
            name=name,
            showlegend=False,
            marker=dict(color=colour, line=_GAP),
            width=0.45,
            error_y=dict(type="data", array=[scores.std()], color=TEXT, thickness=1.5, width=6),
            text=[f"{scores.mean():.1%}"],
            textposition="inside",
            insidetextanchor="start",
            textfont=dict(color=SURFACE, size=16),
            hovertemplate=f"{name}<br>mean %{{y:.1%}} ± {scores.std():.1%}<extra></extra>",
        )
        fig.add_scatter(
            x=[name] * len(scores),
            y=scores,
            mode="markers",
            showlegend=False,
            marker=dict(color=SURFACE, size=7, line=dict(color=TEXT, width=1.5)),
            hovertemplate="fold accuracy %{y:.1%}<extra></extra>",
        )
    fig.add_scatter(
        x=[None],
        y=[None],
        mode="lines",
        name=f"Majority-class baseline ({baseline:.1%})",
        line=dict(color=PALETTE[7], dash="dash", width=2),
    )
    fig.add_hline(y=baseline, line_dash="dash", line_color=PALETTE[7], line_width=2)
    fig.update_layout(
        yaxis=dict(title="5-fold CV accuracy", tickformat=".0%", range=[0, 0.8]), legend=dict(x=0, xanchor="left")
    )
    return style_figure(fig, "Cross-validated accuracy (dots = folds, bars = mean ± SD)", height=380)


def confusion_chart(matrix: pd.DataFrame) -> go.Figure:
    recall = matrix.div(matrix.sum(axis=1), axis=0)
    fig = go.Figure(
        go.Heatmap(
            z=recall.values,
            x=matrix.columns,
            y=matrix.index,
            zmin=0,
            zmax=1,
            colorscale=[[0, "#1c2a3d"], [1, "#338ced"]],
            showscale=False,
            xgap=2,
            ygap=2,
            text=[
                [f"{matrix.iat[i, j]:,}<br>{recall.iat[i, j]:.0%}" for j in range(matrix.shape[1])]
                for i in range(matrix.shape[0])
            ],
            texttemplate="%{text}",
            hovertemplate="Actual %{y} → predicted %{x}<br>%{text}<extra></extra>",
        )
    )
    fig.update_layout(
        xaxis=dict(title="Predicted segment", side="bottom"), yaxis=dict(title="Actual segment", autorange="reversed")
    )
    return style_figure(fig, "Held-out confusion matrix (counts and % of each actual segment)", height=380)


# ------------------------------------------------------------------ forecast
def forecast_chart(fc: Forecast) -> go.Figure:
    fut = fc.future
    last_year = int(fc.fitted.index.max())
    anchor = float(fc.fitted.iloc[-1])  # forecast starts from the last fitted point so the lines connect
    years = [last_year, *fut["year"]]
    fig = go.Figure()
    fig.add_scatter(
        x=[*years, *years[::-1]],
        y=[anchor, *fut["upper"], *([*fut["lower"]][::-1]), anchor],
        fill="toself",
        mode="lines",
        fillcolor="rgba(231,102,36,0.18)",
        line=dict(width=0),
        name="95% prediction interval",
        hoverinfo="skip",
    )
    fig.add_scatter(
        x=fc.history["year"],
        y=fc.history["count"],
        mode="lines+markers",
        name="Actual",
        line=dict(color=PALETTE[0], width=2),
        marker=dict(size=9, line=_GAP),
        hovertemplate="%{x}: %{y:,} titles<extra>Actual</extra>",
    )
    fig.add_scatter(
        x=fc.fitted.index,
        y=fc.fitted.values,
        mode="lines",
        name="Linear fit",
        line=dict(color=TEXT_MUTED, width=2, dash="dash"),
        hoverinfo="skip",
    )
    fig.add_scatter(
        x=years,
        y=[anchor, *fut["forecast"]],
        mode="lines",
        name="Forecast",
        hoverinfo="skip",
        line=dict(color=PALETTE[1], width=2, dash="dot"),
    )
    fig.add_scatter(
        x=fut["year"],
        y=fut["forecast"],
        mode="markers",
        showlegend=False,
        marker=dict(color=PALETTE[1], size=9, line=_GAP),
        customdata=fut[["lower", "upper"]],
        hovertemplate="%{x}: %{y:,.0f} titles<br>95% range %{customdata[0]:,.0f} to %{customdata[1]:,.0f}<extra>Forecast</extra>",
    )
    fig.update_layout(xaxis=_YEAR_AXIS, yaxis=dict(title="Titles added", rangemode="tozero"))
    return style_figure(fig, "Catalog additions per year: history and forecast", height=420)
