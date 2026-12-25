"""Settings file, the optional simulator rules, the pre-registered overlays (no lookahead) and the measures."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from investbot.slow import metrics, overlays, paper, portfolio, settings, signals
from tests.test_slow_sleeve import ENDS, market


def test_the_shipped_file_names_every_setting():
    import yaml
    shipped = yaml.safe_load(settings.FILE.read_text())
    assert {k: set(v) for k, v in shipped.items()} == {k: set(v) for k, v in settings.DEFAULTS.items()}


def test_settings_override_the_registered_values_and_say_so(tmp_path: Path):
    f = tmp_path / "s.yaml"
    f.write_text("portfolio:\n  names: 20\n")
    s = settings.load(f)
    assert s["portfolio"]["names"] == 20 and s["portfolio"]["keep_rank"] == 60
    assert settings.differences(s) == {"portfolio.names": 20}
    assert settings.fingerprint(s) != settings.fingerprint(settings.DEFAULTS)


@pytest.mark.parametrize("text", [
    "portfolio:\n  nmaes: 20\n", "portfoli:\n  names: 20\n", "portfolio:\n  names: twenty\n", "portfolio:\n  names: 80\n",
    "signals:\n  skip_months: 12\n", "paper:\n  max_days_late: 40\n", "costs:\n  slippage: 0.001\n",
])
def test_a_wrong_setting_stops_the_program(tmp_path: Path, text):
    f = tmp_path / "s.yaml"
    f.write_text(text)
    with pytest.raises(ValueError):
        settings.load(f)


def flat(names="ABCD", n=6, level=100.0):
    return market({r: np.full(n, level) for r in names})


def every(m, order):
    return {e: np.array(order) for e in m.ends}


def held(run, m):
    return [len(run.holdings[e]) for e in m.ends[:-1]]


def test_rules_that_are_off_change_nothing():
    m = market({r: 100 * np.exp(np.cumsum(np.random.default_rng(i).normal(0, 0.05, 30))) for i, r in enumerate("ABCD")})
    ranks, start = every(m, [2, 0, 3, 1]), f"{m.ends[0]:%Y-%m-%d}"
    a = portfolio.simulate(m, ranks, start, n_names=2, keep_rank=3)
    b = portfolio.simulate(m, ranks, start, n_names=2, keep_rank=3, exposure=None, no_buy=set(), cash_rate={}, fill_slots=False)
    assert (a.final, a.orders) == (b.final, b.orders)


def test_exposure_sells_the_lowest_ranked_first_and_buys_back_one_slot_each():
    m = flat()
    share = {m.ends[1]: 0.5, m.ends[2]: 0.0, m.ends[3]: 0.5}
    run = portfolio.simulate(m, every(m, [0, 1, 2, 3]), f"{m.ends[0]:%Y-%m-%d}", n_names=4, keep_rank=4, exposure=share, tax=False)
    assert held(run, m) == [4, 2, 0, 2, 4]
    assert run.holdings[m.ends[1]] == [0, 1]
    bought = [q * p for day, side, r, q, p, c in run.orders if side == "BUY" and day == m.exec_day[3]]
    assert len(bought) == 2 and max(bought) <= run.nav[m.ends[3]] / 4


def test_no_buy_keeps_the_holdings_and_replaces_nothing():
    m = flat()
    ranks = every(m, [0, 1, 2, 3])
    ranks[m.ends[1]] = np.array([2, 3, 1])  # company 0 drops out of the ranking
    run = portfolio.simulate(m, ranks, f"{m.ends[0]:%Y-%m-%d}", n_names=2, keep_rank=3, no_buy={m.ends[1]}, tax=False)
    assert run.holdings[m.ends[1]] == [1]


def test_unfilled_slots_stay_in_cash_and_cash_earns_the_rate():
    m = flat()
    rate = {e: 0.01 for e in m.ends}
    run = portfolio.simulate(m, every(m, [0]), f"{m.ends[0]:%Y-%m-%d}", n_names=4, keep_rank=4, fill_slots=True,
                             cash_rate=rate, tax=False)
    cost = sum(o[5] for o in run.orders)
    assert held(run, m) == [1] * 5
    assert run.nav.iloc[1] == pytest.approx(375_000 * 1.01 + 125_000 - run.orders[0][5], abs=1)
    assert cost > 0


def test_weights_split_the_new_money():
    m = flat("AB")
    w = {e: np.array([3.0, 1.0]) for e in m.ends}
    run = portfolio.simulate(m, every(m, [0, 1]), f"{m.ends[0]:%Y-%m-%d}", n_names=2, keep_rank=2, weights=w, tax=False)
    value = [q * p for _, _, _, q, p, _ in run.orders[:2]]
    assert value[0] / value[1] == pytest.approx(3, rel=0.01)


def series(n=90, seed=1, scale=0.05):
    return pd.Series(np.random.default_rng(seed).normal(0.01, scale, n), pd.date_range("2010-01-31", periods=n, freq="ME"))


def test_trend_signal_is_truncation_invariant_and_turns_off_in_a_fall():
    s = series()
    s.iloc[50:56] = -0.15
    full = overlays.trend_on(s)
    pd.testing.assert_series_equal(full.iloc[:60], overlays.trend_on(s.iloc[:60]))
    assert full.iloc[:9].all() and not full.iloc[55]


def test_volatility_exposure_uses_the_past_only_and_falls_when_volatility_jumps():
    days = pd.bdate_range("2014-01-01", "2019-12-31")
    r = pd.Series(np.random.default_rng(0).normal(0, 0.01, len(days)), days)
    r.loc["2018-01-01":"2018-12-31"] *= 3
    full = overlays.volatility_exposure(r, ENDS, 30)
    cut = ENDS[30]
    part = overlays.volatility_exposure(r[r.index <= cut], ENDS[:31], 30)
    assert {m: v for m, v in full.items() if m <= cut} == part
    assert min(v for m, v in full.items() if m.year == 2018) < 0.6 and max(full.values()) <= 1


def monthly_frame(n=60, roots=8):
    ends = pd.date_range("2010-01-31", periods=n, freq="ME")
    rng = np.random.default_rng(3)
    mkt = rng.normal(0.01, 0.04, n)
    rows = []
    for k in range(roots):
        alpha = 0.03 if k == 0 else 0.0
        drift = np.where(np.arange(n) >= n - 12, alpha, 0.0)
        c = 100 * np.cumprod(1 + mkt + drift + rng.normal(0, 0.02, n))
        rows.append(pd.DataFrame({"root": f"S{k}", "m": ends, "c": c, "tv_126": 1e8}))
    return pd.concat(rows, ignore_index=True)


def test_residual_momentum_finds_the_company_that_beat_the_market_lately_without_lookahead():
    months = monthly_frame()
    ends = pd.DatetimeIndex(np.sort(months["m"].unique()))
    weights = overlays.month_weights(months, ends)
    mkt = overlays.market_monthly(months, weights)
    score = months.assign(x=overlays.residual_momentum(months, mkt))
    assert score[score["m"] == ends[-1]].set_index("root")["x"].idxmax() == "S0"
    part = months[months["m"] <= ends[45]]
    again = overlays.residual_momentum(part, overlays.market_monthly(part, overlays.month_weights(part, ends[:46])))
    pd.testing.assert_series_equal(score.loc[part.index, "x"], again.rename("x"))


def test_market_weights_come_from_the_month_before():
    months = monthly_frame(n=3, roots=2)
    months.loc[(months["root"] == "S0") & (months["m"] == months["m"].max()), "tv_126"] = 9e9  # later: must not count
    ends = pd.DatetimeIndex(np.sort(months["m"].unique()))
    w = overlays.month_weights(months, ends)
    assert np.allclose(w["w"], 0.5)


def test_sharpe_difference_p_separates_a_better_book_from_the_same_book():
    base = series(240, 1, 0.05)
    base.index = base.index.to_period("M")
    better = base * 0.6 + 0.004
    assert metrics.sharpe_difference_p(better, base) < 0.05
    assert metrics.sharpe_difference_p(base, base) > 0.5


def test_a_decision_logs_the_settings_and_the_trend_known_at_the_time(monkeypatch):
    from tests.test_slow_sleeve import fake_rankings, ist
    monkeypatch.setattr(paper, "rankings", fake_rankings)
    monkeypatch.setattr(signals, "in_universe", lambda months, floor: pd.Series(True, index=months.index))
    months = monthly_frame(n=40)
    months.loc[months["m"] == months["m"].max(), "c"] *= 0.5  # a crash after the decision month must not show
    ends = np.sort(months["m"].unique())
    m = pd.Timestamp(ends[-2])
    record = paper.make_decision(months, m, ist(m.year, m.month, m.day, 18))
    assert record["market_above_10m_average"] is paper.market_trend(months[months["m"] <= m], m)
    assert record["settings"] == settings.fingerprint(settings.S)
    assert record["changed_from_registered"] == settings.differences(settings.S)
    assert not paper.market_trend(months, pd.Timestamp(ends[-1]))
