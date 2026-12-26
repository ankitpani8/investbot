"""Weekly decisions, gold purchases, borrowing (docs/research/PREREG_cadence.md)."""

import numpy as np
import pandas as pd
import pytest

from investbot.slow import cadence, features, gold


def test_week_ends_are_the_last_session_of_each_week():
    s = pd.DatetimeIndex(["2026-12-21", "2026-12-24", "2026-12-28", "2026-12-31", "2027-01-01", "2027-01-04"])  # Friday the 25th is a holiday
    assert list(features.week_ends(s)) == [pd.Timestamp(x) for x in ("2026-12-24", "2027-01-01", "2027-01-04")]


def test_week_samples_do_not_see_later_bars():
    d = pd.bdate_range("2020-01-01", periods=400)
    rng = np.random.default_rng(1)
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.02, 400)))
    g = pd.DataFrame({"root": "A", "symbol": "A", "ser": "EQ", "d": d, "o": c, "h": c * 1.01, "l": c * 0.99, "c": c, "raw": c, "v": 1e5, "tv": c * 1e5})
    ends = features.week_ends(d)
    cut = ends[60]
    full = features.company_months(g, d, ends)
    short = features.company_months(g[g["d"] <= cut], d[d <= cut], ends[ends <= cut])
    both = [*features.SLOW, "tv_126", "age", "c"]
    pd.testing.assert_frame_equal(full.loc[full["m"] <= cut, both], short[both])


def test_carry_uses_the_latest_list_and_nothing_before_the_first():
    ends = pd.date_range("2026-01-02", periods=5, freq="7D")
    got = cadence.carry({ends[1]: "a", ends[3]: "b"}, ends)
    assert [got.get(m) for m in ends] == [None, "a", "a", "b", "b"]


def test_a_book_equal_to_the_index_is_never_told_apart():
    r = np.random.default_rng(2).normal(0.01, 0.05, 200)
    t = cadence.paper_length(r, r, (3, 12))
    assert (t.iloc[:, 1:] == 0).all().all()


def test_gold_plans_by_hand():
    price, on, none = np.array([10.0, 20.0, 10.0]), np.array([True, False, True]), np.zeros(3)
    assert gold.buy_plan(price, on, none, "FLAT") == pytest.approx((10 + 5 + 10) * 10)
    assert gold.buy_plan(price, on, none, "TREND") == pytest.approx((10 + 20) * 10)
    assert gold.buy_plan(price, on, none, "DIP") == pytest.approx(200 / 20 * 10 + 100)
    # interest is earned on waiting money only
    assert gold.buy_plan(price, on, np.array([0, 0, 0.1]), "TREND") == pytest.approx((10 + 21) * 10)


def test_the_gold_signal_of_a_month_is_used_the_month_after():
    months = [f"{y}-{m:02d}" for y in range(1979, 1991) for m in range(1, 13)]
    price = np.linspace(100, 200, len(months))
    a = gold.timing(months, price, np.zeros(len(months)))
    price[-1] = 1.0  # the crash of the very last month cannot change what was bought in it
    b = gold.timing(months, price, np.zeros(len(months)))
    assert a["TREND"].tolist() == pytest.approx([0.0] * len(a)) and b["TREND"].iloc[-1] == pytest.approx(0.0)


def test_borrowing_by_hand():
    r, on = np.array([0.10, -0.10]), np.array([1.0, 0.0])
    got = gold.borrow(r, 2.0, on, rate=0.12)
    assert got[0] == pytest.approx(0.10 + (0.10 - 0.01) - 0.001 * (1 + 0.2))
    assert got[1] == pytest.approx(-0.10 - 0.001)  # closing what was borrowed; nothing borrowed in cash
    np.testing.assert_allclose(gold.borrow(r, 1.0, on), r)


def test_mix_goes_back_to_its_weights_and_pays_tax():
    months, w = ["2025-12", "2026-01"], np.array([0.5, 0.5])
    r = np.array([[1.0, 0.0], [0.0, 0.0]])
    got = gold.blend(months, r, w, np.array([0.1, 0.0]), cost=0.0)
    assert got[0] == pytest.approx(0.5)
    assert 1.5 * (1 + got[1]) == pytest.approx(1.5 - 0.25 * 0.5 * 0.1)  # sold 0.25, half of it gain, 10% tax


def test_decision_days_are_counted_in_sessions():
    d = pd.bdate_range("2026-01-01", "2026-03-31")
    e = features.month_ends(d)
    assert list(cadence.day_dates(d, e, 0)) == list(e)
    assert list(cadence.day_dates(d, e, 2)) == [pd.Timestamp("2026-02-03"), pd.Timestamp("2026-03-03")]  # none after the last session
    assert cadence.day_dates(d, e, -1)[0] == pd.Timestamp("2026-01-29")
