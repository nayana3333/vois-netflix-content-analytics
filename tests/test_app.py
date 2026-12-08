"""Headless smoke tests: every page renders without raising."""

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parent.parent / "app.py"
PAGES = [
    "overview",
    "content_mix",
    "genre_growth",
    "country_sourcing",
    "audience_segments",
    "clustering",
    "predict_title",
    "model_comparison",
    "growth_forecast",
    "data_explorer",
]


def run_page(module: str) -> AppTest:
    script = f"from dashboard.views import {module}\n{module}.render()"
    return AppTest.from_string(script, default_timeout=180).run()


@pytest.mark.parametrize("module", PAGES)
def test_page_renders_without_exceptions(module):
    at = run_page(module)
    assert not at.exception, [e.value for e in at.exception]
    assert at.title, f"{module} has no title"


def test_overview_reports_the_four_hypotheses_and_kpis():
    at = run_page("overview")
    assert [m.label for m in at.metric] == [
        "Titles analysed",
        "Movies / TV Shows",
        "Country sourcing HHI",
        "Years covered",
    ]
    assert at.metric[0].value == "7,787"


def test_data_explorer_filters_and_empty_state():
    at = run_page("data_explorer")
    at.text_input(key="de_search").set_value("zzzzzzzzzz-no-match").run()
    assert not at.exception
    assert any("0** of 7,787" in m.value or "**0**" in m.value for m in at.markdown)
    assert any("No titles match" in i.value for i in at.info)


def test_data_explorer_search_finds_known_title():
    at = run_page("data_explorer")
    at.text_input(key="de_search").set_value("Stranger Things").run()
    assert not at.exception
    assert not any("**0** of" in m.value for m in at.markdown)


def test_app_entrypoint_loads():
    at = AppTest.from_file(str(APP), default_timeout=180).run()
    assert not at.exception
