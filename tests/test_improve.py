"""New information and simulator options (docs/research/PREREG_improve.md)."""


import numpy as np
import pandas as pd
import pytest

from investbot.slow import extra, funds, improve, portfolio


def _market(close: np.ndarray, start="2020-01-31") -> portfolio.Market:
    ends = pd.date_range(start, periods=len(close), freq="ME")
    n = close.shape[1]
    return portfolio.Market(ends, [(d + pd.Timedelta(days=1)).date() for d in ends], np.array([f"C{i}" for i in range(n)]), close, close.copy(),
                            np.zeros_like(close), np.ones_like(close), np.full(n, len(close) - 1), np.full(n, np.nan), np.zeros_like(close))


def _run(m, order, **k):
    return portfolio.simulate(m, {d: np.array(o) for d, o in zip(m.ends, order)}, str(m.ends[0].date()), capital=1e5, **{"n_names": 1, "keep_rank": 1, **k})


def test_a_filing_after_the_close_counts_for_the_next_session_and_is_known_one_later():
    days = pd.bdate_range("2024-01-01", periods=10)
    close = pd.DataFrame({"A": [100, 100, 100, 100, 120, 130, 130, 130, 130, 130.0], "B": 50.0, "C": 70.0}, index=days)
    late = pd.DataFrame({"root": ["A"], "at": [days[3] + pd.Timedelta(hours=16)]})
    r = extra.reactions(late, close).iloc[0]
    assert r["ready"] == days[5] and r["value"] == pytest.approx(0.30)  # close of day 5 over close of day 2; the median company did nothing
    early = extra.reactions(late.assign(at=days[3] + pd.Timedelta(hours=11)), close).iloc[0]
    assert early["ready"] == days[4] and early["value"] == pytest.approx(0.20)


def test_the_same_quarter_filed_twice_counts_once():
    f = pd.DataFrame({"root": "A", "at": pd.to_datetime(["2024-01-20", "2024-01-22", "2024-02-08", "2024-04-25"])})
    assert extra.first_filings(f)["at"].dt.month.tolist() == [1, 4]


def test_as_of_never_uses_what_was_not_known_and_drops_old_news():
    e = pd.DataFrame({"root": ["A", "A"], "filed": pd.to_datetime(["2024-01-10", "2024-04-10"]), "ready": pd.to_datetime(["2024-01-12", "2024-04-12"]), "value": [1.0, 2.0]})
    days = pd.DatetimeIndex(["2024-01-11", "2024-01-12", "2024-04-11", "2024-04-12", "2024-08-30"])
    got = extra.as_of(e, days, "ready", "value", 100, "filed")
    assert dict(zip(got["m"], got["x"])) == {days[1]: 1.0, days[2]: 1.0, days[3]: 2.0}


def test_delivery_change_uses_only_the_past():
    rng = np.random.default_rng(3)
    d = pd.DataFrame({"v": rng.uniform(1, 2, 300)})
    d["delivered"] = d["v"] * rng.uniform(0.2, 0.8, 300)
    pd.testing.assert_series_equal(extra.delivery_change(d)[:260], extra.delivery_change(d[:260]))


def test_dividends_reach_the_cash_of_those_who_held():
    m = _market(np.full((4, 2), 100.0))
    pay = pd.DataFrame({"root": ["C0", "C1", "C0"], "d": [m.ends[1], m.ends[1], m.ends[0]], "amount": [5.0, 7.0, 9.0]})
    grid = extra.income_grid(pay, m.ends, m.roots, taxed=True)
    assert grid.tolist() == [[0, 0], [5.0, 7.0], [0, 0], [0, 0]]  # February 2020: before the tax fell on the holder
    a, b = _run(m, [[0, 1]] * 4, tax=False, charges=False), _run(m, [[0, 1]] * 4, tax=False, charges=False, income=grid)
    assert b.nav.iloc[1] - a.nav.iloc[1] == pytest.approx(5.0 * 1e5 / 1.002 / 100, rel=2e-3)


def test_a_gain_waits_for_its_anniversary_only_when_asked():
    close = np.full((15, 4), 100.0)
    close[1:, 0] = 150.0
    m, order = _market(close), [[0, 1, 2, 3]] * 10 + [[1, 0, 2, 3]] * 5
    sold = lambda r: [o[0] for o in r.orders if o[1] == "SELL" and o[2] == 0]  # noqa: E731
    assert sold(_run(m, order)) == [m.exec_day[10]]
    late = sold(_run(m, order, tax_aware=True))
    assert len(late) == 1 and (late[0] - m.exec_day[0]).days > 365
    order[10:] = [[1, 2, 3, 0]] * 5  # in the lower half: out at once
    assert sold(_run(m, order, tax_aware=True)) == [m.exec_day[10]]


def test_the_count_can_follow_a_rule_without_forced_sales():
    m = _market(np.full((4, 6), 100.0))
    r = _run(m, [[0, 1, 2, 3, 4, 5]] * 4, count=dict(zip(m.ends, (3, 3, 2, 2))), charges=False, tax=False)
    assert [len(x) for x in r.holdings.values()] == [3, 3, 3]


def test_no_charges_and_no_tax_leave_the_price_change_alone():
    close = np.array([[100.0], [100.0], [110.0]])
    r = _run(_market(close), [[0]] * 3, tax=False, charges=False)
    assert r.final == pytest.approx(1.1e5)


def test_only_unbiased_rules_enter_the_combination():
    t = pd.DataFrame({"base": "COMBO", "rule": ["PATIENT", "RESULTS", "SMALLER"], "return early": [0.2, 0.3, 0.2], "base return early": [0.1, 0.1, 0.1],
                      "sharpe early": [0.7, 0.9, 0.5], "base sharpe early": [0.6, 0.6, 0.6]})
    assert improve.qualified(t) == ("PATIENT",)


def test_fund_windows_need_a_full_record():
    m = [str(x) for x in pd.period_range("2019-01", "2023-12", freq="M")]
    r = pd.DataFrame({"a": 0.01, "b": 0.02}, index=m)
    r.loc[:"2021-06", "b"] = np.nan
    assert funds.window(r, "2023-12", 3).index.tolist() == ["a"]
    assert funds.window(r, "2023-12", 3)["a"] == pytest.approx(1.01**12 - 1)
    assert funds.place(pd.Series([0.1, 0.2, 0.3, 0.4]), 0.25) == 0.5


def test_a_list_with_a_company_twice_is_refused():
    with pytest.raises(ValueError, match="twice"):
        _run(_market(np.full((3, 2), 100.0)), [[0, 0, 1]] * 3)


def test_reversal_season_and_yield_by_hand():
    m = pd.date_range("2018-01-31", periods=73, freq="ME")
    close = pd.DataFrame({"A": np.arange(100.0, 173.0)}, index=m)
    assert extra.long_reversal(close)["A"].iloc[72] == pytest.approx(-(160 / 112 - 1))
    # at the end of January 2024 the coming month is February: February 2019 to 2022
    want = np.mean([close["A"].iloc[i + 1] / close["A"].iloc[i] - 1 for i in (48, 36, 24, 12)])
    assert extra.same_month(close)["A"].iloc[72] == pytest.approx(want)
    pd.testing.assert_frame_equal(extra.same_month(close).iloc[:60], extra.same_month(close.iloc[:60]))
    pay = pd.DataFrame({"root": ["A"] * 3, "d": pd.to_datetime(["2023-01-31", "2023-06-01", "2024-02-01"]), "amount": [9.0, 2.0, 9.0]})
    assert extra.yearly_yield(pay, pd.DataFrame({"root": ["A", "B"], "m": m[72], "c": [100.0, 50.0]}))["x"].tolist() == [0.02, 0.0]
