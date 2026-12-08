"""Visual identity: colour palette, Plotly template and page CSS.

Categorical colours are the fixed-order dark-mode palette validated for colour-vision
deficiency and contrast on the app surface; each entity (a category, an audience
segment) keeps the same colour on every page.
"""

from __future__ import annotations

import plotly.graph_objects as go
import plotly.io as pio
import streamlit as st

SURFACE = "#141414"
TEXT = "#F2F2F2"
TEXT_MUTED = "#A8A8A8"
GRID = "rgba(255,255,255,0.08)"
BRAND_RED = "#E50914"

# Fixed order - never cycled. Slots 1-3 also pass the stricter all-pairs check used for scatter plots.
PALETTE = ["#338ced", "#e76624", "#00a888", "#d28e05", "#e24d8b", "#0aac23", "#9887ef", "#eb6263"]
MUTED = "#6b6b6b"  # "not significant" / de-emphasised marks
TOWARD, AWAY = "#eb6263", "#338ced"  # diverging pair for SHAP contributions

CATEGORY_COLORS = {"Movie": PALETTE[0], "TV Show": PALETTE[1]}
SEGMENT_COLORS = {
    "Kids": PALETTE[0],
    "Family/Teens": PALETTE[1],
    "Teens": PALETTE[2],
    "Adults": PALETTE[3],
}

STATUS = {  # verdict -> (icon, text colour, background tint)
    "Supported": ("✓", "#0aac23", "rgba(10,172,35,0.14)"),
    "Not supported": ("✕", "#f18a59", "rgba(241,138,89,0.14)"),
    "Partial": ("◐", "#fbb315", "rgba(251,179,21,0.14)"),
    "Weak": ("◐", "#fbb315", "rgba(251,179,21,0.14)"),
}


def _template() -> go.layout.Template:
    axis = dict(gridcolor=GRID, zerolinecolor=GRID, linecolor=GRID, tickcolor=GRID, title_standoff=10, automargin=True)
    return go.layout.Template(
        layout=go.Layout(
            font=dict(family="Inter, -apple-system, 'Segoe UI', Roboto, sans-serif", size=13, color=TEXT),
            paper_bgcolor=SURFACE,
            plot_bgcolor=SURFACE,
            colorway=PALETTE,
            xaxis=axis,
            yaxis=axis,
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.0,
                xanchor="right",
                x=1,
                font=dict(color=TEXT),
                bgcolor="rgba(0,0,0,0)",
            ),
            margin=dict(l=8, r=16, t=56, b=8),
            hoverlabel=dict(bgcolor="#262626", bordercolor="#3a3a3a", font=dict(color=TEXT, size=13)),
            barcornerradius=4,
            title=dict(font=dict(size=15, color=TEXT), x=0, xanchor="left"),
        )
    )


pio.templates["netflix"] = _template()
PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def style_figure(fig: go.Figure, title: str | None = None, height: int = 380) -> go.Figure:
    """Apply the shared template, size and optional title."""
    fig.update_layout(template="netflix", height=height, plot_bgcolor=SURFACE, paper_bgcolor=SURFACE)
    if title:
        fig.update_layout(title_text=title)
    return fig


CSS = f"""
<style>
.block-container {{ padding-top: 4.2rem; padding-bottom: 3rem; max-width: 1280px; }}
[data-testid="stSidebar"] {{ border-right: 1px solid rgba(255,255,255,0.06); }}
[data-testid="stMetric"] {{ background: #1c1c1c; border: 1px solid rgba(255,255,255,0.07);
    border-radius: 12px; padding: 14px 18px; }}
[data-testid="stMetricLabel"] p {{ color: {TEXT_MUTED}; font-size: 0.82rem; }}
h1 {{ letter-spacing: -0.02em; }}

.page-kicker {{ color: {BRAND_RED}; font-weight: 700; font-size: 0.78rem; letter-spacing: 0.12em;
    text-transform: uppercase; margin-bottom: 0.1rem; }}
.page-question {{ color: {TEXT_MUTED}; font-size: 1.02rem; margin: -0.4rem 0 1.2rem 0; max-width: 62rem; }}

.insight {{ border-left: 3px solid {PALETTE[0]}; background: rgba(51,140,237,0.08);
    padding: 12px 16px; border-radius: 0 10px 10px 0; margin: 0.8rem 0; line-height: 1.55; }}
.insight.warn {{ border-left-color: #fbb315; background: rgba(251,179,21,0.08); }}
.insight.good {{ border-left-color: #0aac23; background: rgba(10,172,35,0.08); }}
.insight b.label {{ display: block; font-size: 0.72rem; letter-spacing: 0.1em; text-transform: uppercase;
    color: {TEXT_MUTED}; margin-bottom: 2px; }}

.hyp-card {{ background: #1c1c1c; border: 1px solid rgba(255,255,255,0.07); border-radius: 14px;
    padding: 16px 18px; min-height: 250px; }}
.hyp-code {{ color: {TEXT_MUTED}; font-weight: 700; font-size: 0.78rem; letter-spacing: 0.1em; }}
.hyp-statement {{ font-size: 1.02rem; font-weight: 600; margin: 4px 0 8px 0; min-height: 2.9em; }}
.hyp-test {{ color: {TEXT_MUTED}; font-size: 0.82rem; }}
.hyp-evidence {{ font-size: 1.15rem; font-weight: 700; margin: 6px 0 10px 0; }}
.badge {{ display: inline-block; padding: 3px 11px; border-radius: 999px; font-size: 0.8rem; font-weight: 700; }}

.prediction {{ background: linear-gradient(135deg, rgba(229,9,20,0.16), rgba(229,9,20,0.04));
    border: 1px solid rgba(229,9,20,0.35); border-radius: 14px; padding: 18px 22px; }}
.prediction .seg {{ font-size: 2rem; font-weight: 800; letter-spacing: -0.02em; line-height: 1.1; }}
.prediction .sub {{ color: {TEXT_MUTED}; font-size: 0.9rem; margin-top: 4px; }}

.sidebar-brand {{ font-weight: 800; font-size: 1.15rem; letter-spacing: -0.01em; }}
.sidebar-brand span {{ color: {BRAND_RED}; }}
.sidebar-note {{ color: {TEXT_MUTED}; font-size: 0.8rem; line-height: 1.5; }}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)
