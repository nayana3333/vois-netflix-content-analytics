import numpy as np
import pandas as pd
import pytest

from netflix_analytics.data import (
    REQUIRED_COLUMNS,
    DataValidationError,
    clean_catalog,
    data_quality_report,
    load_raw,
    repair_mojibake,
)


def make_raw(**overrides) -> pd.DataFrame:
    row = {
        "Show_Id": "s1",
        "Category": "Movie",
        "Title": "Café",
        "Director": "A",
        "Cast": "B, C",
        "Country": "Brazil, France",
        "Release_Date": "August 14, 2020",
        "Rating": "TV-MA",
        "Duration": "93 min",
        "Type": "Dramas, International Movies",
        "Description": "d",
    }
    row.update(overrides)
    return pd.DataFrame([row])


class TestRepairMojibake:
    def test_fixes_double_encoded_utf8(self):
        assert repair_mojibake("JoÃ£o Miguel") == "João Miguel"
        assert repair_mojibake("Â¡Ay, mi madre!") == "¡Ay, mi madre!"

    @pytest.mark.parametrize("value", ["Café", "plain ascii", "日本語", ""])
    def test_leaves_correct_text_alone(self, value):
        assert repair_mojibake(value) == value

    def test_non_strings_pass_through(self):
        assert repair_mojibake(np.nan) is np.nan
        assert repair_mojibake(None) is None


class TestCleanCatalog:
    def test_dates_with_leading_space_are_not_dropped(self):
        raw = pd.concat(
            [make_raw(Show_Id="s1"), make_raw(Show_Id="s2", Release_Date=" July 1, 2017")], ignore_index=True
        )
        df = clean_catalog(raw)
        assert df["year_added"].tolist() == [2020, 2017]

    def test_unparseable_date_becomes_missing_not_error(self):
        df = clean_catalog(make_raw(Release_Date="not a date"))
        assert df["year_added"].isna().all()

    def test_duplicate_show_ids_are_dropped(self):
        raw = pd.concat([make_raw(), make_raw()], ignore_index=True)
        assert len(clean_catalog(raw)) == 1

    def test_duration_is_split_by_unit(self):
        raw = pd.concat(
            [
                make_raw(Show_Id="s1", Duration="93 min"),
                make_raw(Show_Id="s2", Category="TV Show", Duration="4 Seasons"),
                make_raw(Show_Id="s3", Category="TV Show", Duration="1 Season"),
            ],
            ignore_index=True,
        )
        df = clean_catalog(raw)
        assert df["duration_num"].tolist() == [93, 4, 1]
        assert df["duration_unit"].tolist() == ["minutes", "seasons", "seasons"]

    def test_lists_and_counts(self):
        df = clean_catalog(make_raw())
        assert df.loc[0, "genres_list"] == ["Dramas", "International Movies"]
        assert df.loc[0, "num_genres"] == 2
        assert df.loc[0, "country_list"] == ["Brazil", "France"]
        assert df.loc[0, "primary_country"] == "Brazil"

    def test_missing_country_is_unknown(self):
        df = clean_catalog(make_raw(Country=np.nan))
        assert df.loc[0, "primary_country"] == "Unknown"
        assert df.loc[0, "num_countries"] == 1

    @pytest.mark.parametrize(
        ("rating", "segment"),
        [("TV-Y", "Kids"), ("PG", "Family/Teens"), ("TV-14", "Teens"), ("R", "Adults"), ("NR", "Unrated")],
    )
    def test_audience_mapping(self, rating, segment):
        assert clean_catalog(make_raw(Rating=rating)).loc[0, "audience_segment"] == segment

    def test_unknown_rating_has_no_segment(self):
        assert clean_catalog(make_raw(Rating="74 min")).loc[0, "audience_segment"] != "Kids"
        assert pd.isna(clean_catalog(make_raw(Rating=np.nan)).loc[0, "audience_segment"])

    def test_input_is_not_mutated(self):
        raw = make_raw()
        before = raw.copy()
        clean_catalog(raw)
        pd.testing.assert_frame_equal(raw, before)


class TestLoadRaw:
    def test_missing_file(self, tmp_path):
        with pytest.raises(DataValidationError, match="not found"):
            load_raw(tmp_path / "nope.csv")

    def test_missing_columns(self, tmp_path):
        path = tmp_path / "bad.csv"
        path.write_text("a,b\n1,2\n")
        with pytest.raises(DataValidationError, match="missing required columns"):
            load_raw(path)

    def test_empty_file(self, tmp_path):
        path = tmp_path / "empty.csv"
        path.write_text("")
        with pytest.raises(DataValidationError):
            load_raw(path)

    def test_header_whitespace_is_stripped(self, tmp_path):
        path = tmp_path / "ok.csv"
        make_raw().rename(columns=lambda c: f" {c} ").to_csv(path, index=False)
        assert set(REQUIRED_COLUMNS) <= set(load_raw(path).columns)


class TestRealCatalog:
    def test_ids_unique_and_row_count(self, catalog):
        assert catalog["Show_Id"].is_unique
        assert len(catalog) == 7787

    def test_no_residual_mojibake(self, catalog):
        for col in ("Title", "Cast", "Director", "Description"):
            assert not catalog[col].dropna().str.contains("Ã|Â|â€", regex=True).any()

    def test_dates_cover_expected_window(self, catalog):
        years = catalog["year_added"].dropna()
        assert years.min() == 2008 and years.max() == 2021
        assert catalog["year_added"].isna().sum() == 10

    def test_every_title_has_a_duration_unit(self, catalog):
        assert set(catalog["duration_unit"]) == {"minutes", "seasons"}
        assert ((catalog["duration_unit"] == "minutes") == (catalog["Category"] == "Movie")).all()

    def test_quality_report_adds_up(self):
        q = data_quality_report()
        assert q["raw_rows"] - q["duplicates_removed"] == q["clean_rows"]
        assert q["dates_recovered"] == 88
