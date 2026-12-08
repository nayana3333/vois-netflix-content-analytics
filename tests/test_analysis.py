import numpy as np
import pandas as pd
import pytest

from netflix_analytics.analysis import (
    NOT_SUPPORTED,
    SUPPORTED,
    audience_association,
    country_concentration,
    genre_trends,
    hhi_label,
    hypothesis_scorecard,
    trend_test,
    tv_share_trend,
    yearly_content_mix,
)


def frame(**cols) -> pd.DataFrame:
    return pd.DataFrame(cols)


class TestTrendTest:
    def test_perfect_line(self):
        t = trend_test([1, 2, 3, 4, 5], [3, 5, 7, 9, 11])
        assert t.slope == pytest.approx(2) and t.intercept == pytest.approx(1)
        assert t.r_squared == pytest.approx(1) and t.significant
        assert t.predict([6])[0] == pytest.approx(13)

    def test_flat_noise_is_not_significant(self):
        assert not trend_test(range(6), [5, 6, 5, 6, 5, 6]).significant

    def test_needs_three_points(self):
        with pytest.raises(ValueError):
            trend_test([1, 2], [1, 2])


class TestContentMix:
    def test_share_and_window(self):
        df = frame(
            year_added=[2014, 2015, 2015, 2016, 2016, 2016, 2021],
            Category=["Movie", "Movie", "TV Show", "TV Show", "TV Show", "Movie", "Movie"],
        )
        mix = yearly_content_mix(df, 2015, 2016)
        assert mix.index.tolist() == [2015, 2016]
        assert mix["tv_share"].round(3).tolist() == [0.5, 0.667]

    def test_missing_category_column_is_zero_filled(self):
        mix = yearly_content_mix(frame(year_added=[2015, 2016], Category=["Movie", "Movie"]), 2015, 2016)
        assert (mix["TV Show"] == 0).all() and (mix["tv_share"] == 0).all()

    def test_rows_without_a_year_are_ignored(self):
        mix = yearly_content_mix(frame(year_added=[np.nan, 2015], Category=["Movie", "Movie"]), 2015, 2015)
        assert mix["total"].tolist() == [1]


class TestCountryConcentration:
    def test_hhi_of_two_equal_countries(self):
        c = country_concentration(frame(primary_country=["A", "B"] * 5))
        assert c.hhi == pytest.approx(5000)

    def test_monopoly(self):
        assert country_concentration(frame(primary_country=["A"] * 4)).hhi == pytest.approx(10_000)

    def test_unknown_is_excluded_not_counted_as_a_country(self):
        c = country_concentration(frame(primary_country=["United States", "United States", "India", "Unknown"]))
        assert c.n_unknown == 1 and c.known_share == pytest.approx(75)
        assert c.us_share == pytest.approx(200 / 3) and c.hhi == pytest.approx((4 / 9 + 1 / 9) * 10_000)

    @pytest.mark.parametrize(
        ("hhi", "label"),
        [
            (1000, "Unconcentrated"),
            (1500, "Unconcentrated"),
            (1870, "Moderately concentrated"),
            (2500, "Moderately concentrated"),
            (2501, "Highly concentrated"),
        ],
    )
    def test_labels(self, hhi, label):
        assert hhi_label(hhi) == label


class TestGenreTrends:
    @staticmethod
    def make() -> pd.DataFrame:
        rows = []
        for year in range(2015, 2021):
            rows += [{"year_added": year, "genres_list": ["Growing"]}] * (10 * (year - 2014))
            rows += [{"year_added": year, "genres_list": ["Flat"]}] * (50 + (-1) ** year)
        rows += [{"year_added": 2019, "genres_list": ["Sparse"]}] * 5  # only 1 year of data
        return pd.DataFrame(rows)

    def test_significance_and_ordering(self):
        trends = genre_trends(self.make(), ["Growing", "Flat", "Sparse"])
        assert trends["genre"].tolist() == ["Growing", "Flat"]  # Sparse skipped, sorted by slope
        assert trends.set_index("genre")["significant"].to_dict() == {"Growing": True, "Flat": False}

    def test_unknown_genre_is_skipped(self):
        assert genre_trends(self.make(), ["Nope"]).empty


class TestRealData:
    def test_audience_association(self, catalog):
        a = audience_association(catalog)
        assert a.counts.shape == (2, 4) and list(a.counts.columns) == ["Kids", "Family/Teens", "Teens", "Adults"]
        assert np.allclose(a.percent.sum(axis=1), 100)
        assert 0 < a.cramers_v < 1 and a.p_value < 0.001 and a.effect_label == "small"

    def test_published_h1_result(self, catalog):
        trend = tv_share_trend(yearly_content_mix(catalog))
        assert trend.p_value == pytest.approx(0.517, abs=0.001) and not trend.significant

    def test_scorecard(self, catalog):
        h1, h2, h3, h4 = hypothesis_scorecard(catalog, model_accuracy=0.60, baseline_accuracy=0.46)
        assert [h.code for h in (h1, h2, h3, h4)] == ["H1", "H2", "H3", "H4"]
        assert h1.verdict == NOT_SUPPORTED and h2.verdict == SUPPORTED and h3.verdict == SUPPORTED
        assert h4.verdict == SUPPORTED
        assert hypothesis_scorecard(catalog, 0.50, 0.46)[3].verdict == "Weak"
