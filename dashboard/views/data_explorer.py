"""Searchable, filterable, downloadable view of the raw catalog."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from dashboard import state
from dashboard.components import page_header

FILTER_KEYS = ("de_search", "de_category", "de_country", "de_genre", "de_rating", "de_years", "de_unknown")
COLUMNS = {
    "Title": "Title",
    "Category": "Category",
    "primary_country": "Country",
    "release_date_parsed": "Date added",
    "Rating": "Rating",
    "Duration": "Duration",
    "Type": "Genres",
    "Description": "Description",
}


def _reset() -> None:
    for key in FILTER_KEYS:
        st.session_state.pop(key, None)


def render() -> None:
    df = state.catalog()
    page_header(
        "Data",
        "Explore the catalog",
        "Search and filter every title, then export the slice you are looking at. No need to trust a static chart.",
    )

    years = (int(df["year_added"].min()), int(df["year_added"].max()))
    search = st.text_input(
        "Search title, cast or director", key="de_search", placeholder="e.g. Stranger, Almodóvar, documentary…"
    )
    a, b, c = st.columns(3)
    categories = a.multiselect("Category", sorted(df["Category"].dropna().unique()), key="de_category")
    countries = b.multiselect(
        "Primary country", df["primary_country"].value_counts().head(40).index.tolist(), key="de_country"
    )
    genres = c.multiselect("Genre", state.all_genres(), key="de_genre")
    d, e, f = st.columns([2, 2, 1])
    ratings = d.multiselect("Rating", df["Rating"].value_counts().index.tolist(), key="de_rating")
    year_range = e.slider("Year added", *years, value=years, key="de_years")
    with f:
        include_unknown = st.checkbox(
            "Include unknown date",
            value=True,
            key="de_unknown",
            help="Titles whose date added is missing in the source data.",
        )
        st.button("Reset filters", on_click=_reset, width="stretch")

    mask = pd.Series(True, index=df.index)
    if search.strip():
        needle = search.strip()
        mask &= (
            sum(
                df[col].fillna("").str.contains(needle, case=False, regex=False)
                for col in ("Title", "Cast", "Director")
            )
            > 0
        )
    if categories:
        mask &= df["Category"].isin(categories)
    if countries:
        mask &= df["primary_country"].isin(countries)
    if genres:
        mask &= df["genres_list"].map(lambda g: any(x in g for x in genres))
    if ratings:
        mask &= df["Rating"].isin(ratings)
    in_range = df["year_added"].between(*year_range)
    mask &= in_range | (df["year_added"].isna() & include_unknown)

    view = df.loc[mask, list(COLUMNS)].rename(columns=COLUMNS)
    st.markdown(f"**{len(view):,}** of {len(df):,} titles match")
    if view.empty:
        st.info("No titles match these filters. Try removing one, or use Reset filters.")
    else:
        st.dataframe(
            view,
            hide_index=True,
            width="stretch",
            height=430,
            column_config={
                "Date added": st.column_config.DateColumn("Date added", format="MMM D, YYYY"),
                "Description": st.column_config.TextColumn("Description", width="large"),
                "Genres": st.column_config.TextColumn("Genres", width="medium"),
            },
        )
    st.download_button(
        "Download filtered results (CSV)",
        view.to_csv(index=False).encode("utf-8-sig"),  # BOM keeps accents intact in Excel
        file_name="netflix_filtered.csv",
        mime="text/csv",
        icon=":material/download:",
        disabled=view.empty,
    )

    with st.expander("Data quality: what the cleaning step fixed"):
        q = state.quality_report()
        st.markdown(
            f"- **{q['duplicates_removed']}** duplicate rows removed ({q['raw_rows']:,} → {q['clean_rows']:,} titles)\n"
            f"- **{q['dates_recovered']}** dates recovered: they carried a leading space that makes a naive parser drop them silently\n"
            f"- **{q['text_cells_repaired']:,}** text cells repaired from double-encoded UTF-8 (e.g. 'JoÃ£o' → 'João')\n"
            f"- **{q['dates_missing']}** titles with no date added, **{q['country_missing']}** with no country, **{q['rating_missing']}** with no rating (kept, excluded only where a test needs the field)"
        )
