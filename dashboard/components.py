"""Small reusable UI pieces so every page looks and reads the same."""

from __future__ import annotations

import html

import plotly.graph_objects as go
import streamlit as st

from dashboard.style import PLOTLY_CONFIG, STATUS


def page_header(kicker: str, title: str, question: str) -> None:
    """Page title with the business question the page answers."""
    st.markdown(f'<div class="page-kicker">{html.escape(kicker)}</div>', unsafe_allow_html=True)
    st.title(title)
    st.markdown(f'<div class="page-question">{question}</div>', unsafe_allow_html=True)


def insight(text: str, tone: str = "info", label: str = "What this means") -> None:
    """Call-out box. ``text`` may contain simple inline markup (it is trusted, built from computed values)."""
    css = {"info": "", "warn": " warn", "good": " good"}[tone]
    st.markdown(
        f'<div class="insight{css}"><b class="label">{html.escape(label)}</b>{text}</div>', unsafe_allow_html=True
    )


def verdict_badge(verdict: str) -> str:
    icon, colour, tint = STATUS.get(verdict, ("•", "#a8a8a8", "rgba(168,168,168,0.14)"))
    return f'<span class="badge" style="color:{colour};background:{tint}">{icon}&nbsp;{html.escape(verdict)}</span>'


def show_chart(fig: go.Figure, key: str | None = None) -> None:
    st.plotly_chart(fig, width="stretch", theme=None, config=PLOTLY_CONFIG, key=key)


def format_p(p: float) -> str:
    return "p < 0.0001" if p < 1e-4 else f"p = {p:.3f}" if p >= 0.001 else f"p = {p:.4f}"
