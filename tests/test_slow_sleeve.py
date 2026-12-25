"""Slow-factor sleeve: features without lookahead, the taxed simulator, ranks, ML purge, paper log, Dynora row."""

from datetime import date, datetime, timezone

import numpy as np
import pandas as pd
import pytest

from investbot.slow import contract, features, ml, paper, portfolio, signals, study
from investbot.trading import tax_rules

SESSIONS = pd.bdate_range("2015-01-01", "2019-12-31")
ENDS = features.month_ends(SESSIONS)


def bars(root="A", seed=0, n=None, drift=0.0004):
    rng = np.random.default_rng(seed)
    d = SESSIONS[:n]
    c = 100 * np.exp(np.cumsum(drift + 0.015 * rng.standard_normal(len(d))))
    o = c * (1 + 0.003 * rng.standard_normal(len(d)))
    v = rng.integers(1e5, 1e6, len(d)).astype(float)
    return pd.DataFrame({"root": root, "symbol": root, "d": d, "o": o, "h": np.maximum(o, c) * 1.005, "l": np.minimum(o, c) * 0.995,
                         "c": c, "raw": c, "v": v, "tv": v * c, "ser": "EQ"})


def test_features_are_truncation_invariant():
    g, cut = bars(), ENDS[40]
    full = features.company_months(g, SESSIONS, ENDS).set_index("m")
    s = SESSIONS[SESSIONS <= cut]
    part = features.company_months(g[g["d"] <= cut], s, features.month_ends(s)).set_index("m")
    cols = features.ML + ["c", "raw", "tv_126", "traded"]
    pd.testing.assert_frame_equal(full.loc[:cut, cols], part[cols])
    assert np.isfinite(full.loc[cut, features.ML].to_numpy(float)).all()


def test_momentum_skips_the_last_month():
    f = features.daily_features(*(bars()[x].to_numpy(float) for x in ("o", "h", "l", "c", "v", "tv")))
    c = bars()["c"].to_numpy()
    assert f["mom_12_1"][600] == pytest.approx(c[579] / c[348] - 1)
    assert np.isnan(f["mom_12_1"][251])


def test_next_open_is_the_fill_and_a_dead_company_has_none():
    g = bars(n=500)
    m = features.company_months(g, SESSIONS, ENDS)
    row = m.iloc[5]
    assert row["exec_open"] == g.loc[g["d"] > row["m"], "o"].iloc[0]
    assert m["ended"].sum() <= 1 and m["m"].max() <= g["d"].max() + pd.Timedelta(days=10)


def market(paths: dict[str, np.ndarray], fills: dict | None = None, slip=0.0, ends=None):
    ends = ENDS[-len(next(iter(paths.values()))):] if ends is None else ends
    roots = np.array(sorted(paths))
    close = np.column_stack([paths[r] for r in roots]).astype(float)
    fill = close.copy() if fills is None else np.column_stack([fills[r] for r in roots]).astype(float)
    return portfolio.Market(
        ends, [(d + pd.Timedelta(days=1)).date() for d in ends], roots, close, fill, np.full(close.shape, slip),
        np.ones(close.shape), len(ends) - 1 - np.argmax(np.isfinite(close)[::-1], axis=0),
        np.full(len(roots), np.nan), np.zeros(close.shape))


def test_one_holding_matches_hand_computed_cost_and_tax():
    px = np.linspace(100, 200, 7)  # held under a year: STCG at 15% plus 4% cess in FY 2019-20
    m = market({"A": px}, ends=ENDS[-7:])
    held = portfolio.simulate(m, {e: np.array([0]) for e in ENDS[-7:]}, f"{ENDS[-7]:%Y-%m-%d}", n_names=1, keep_rank=1)
    regime = tax_rules.regime_for("equity", date(2019, 7, 1))
    buy = portfolio._order_cost("BUY", 500_000 / 1.002, date(2019, 7, 1)).total
    qty = (500_000 - buy) / 100
    sell = portfolio._order_cost("SELL", qty * 200, ENDS[-1].date())
    gain = qty * 200 - 500_000 - (sell.total - sell.stt)
    assert held.trades == 2 and regime.stcg_rate == 0.15
    assert held.final == pytest.approx(qty * 200 - sell.total - 0.15 * 1.04 * gain, rel=1e-9)
    assert held.tax == pytest.approx(0.15 * 1.04 * gain, rel=1e-9)


def test_buffer_keeps_a_holding_until_it_leaves_the_keep_rank():
    m = market({r: np.full(6, 100.0) for r in "ABC"})
    e = m.ends
    ranks = {e[0]: np.array([0, 1, 2]), e[1]: np.array([1, 0, 2]), e[2]: np.array([1, 2, 0])}
    ranks |= {x: ranks[e[2]] for x in e[3:]}
    run = portfolio.simulate(m, ranks, f"{e[0]:%Y-%m-%d}", n_names=1, keep_rank=2)
    assert [run.holdings[x] for x in e[:3]] == [[0], [0], [1]]


def test_a_book_opened_today_has_no_yearly_figures():
    m = market({"A": np.full(3, 100.0)})
    run = portfolio.simulate(m, {m.ends[-1]: np.array([0])}, f"{m.ends[-1]:%Y-%m-%d}")
    assert (run.cagr, run.turnover, len(run.nav), run.orders) == (0.0, 0.0, 1, [])


def test_random_trading_stays_solvent_within_the_name_limit():
    rng = np.random.default_rng(3)
    m = market({f"S{i:02d}": 100 * np.exp(np.cumsum(0.08 * rng.standard_normal(48))) for i in range(20)}, slip=0.0025)
    ranks = {e: rng.permutation(20) for e in m.ends}
    run = portfolio.simulate(m, ranks, f"{m.ends[0]:%Y-%m-%d}", n_names=5, keep_rank=8)
    assert (run.nav > 0).all() and run.final > 0
    free = portfolio.simulate(m, ranks, f"{m.ends[0]:%Y-%m-%d}", n_names=5, keep_rank=8, tax=False)
    assert free.tax == 0 and all(len(h) <= 5 for h in run.holdings.values())
    # gains already carry every cost except the securities tax on sales, which is not deductible
    stt = 0.001 * sum(r.sale_value for r in free.realised)
    assert free.final == pytest.approx(500_000 + sum(r.gain for r in free.realised) - stt, rel=1e-6)


def test_delisted_holding_is_written_down_only_when_it_had_collapsed():
    a = np.r_[100.0, 100.0, 30.0, [np.nan] * 3]
    for high, expected in ((0.3, 0.5), (0.9, 1.0)):
        m = market({"A": a, "B": np.full(6, 100.0)})
        m.hi52[:, 0] = high
        run = portfolio.simulate(m, {m.ends[0]: np.array([0])} | {e: np.array([0]) for e in m.ends[1:]},
                                 f"{m.ends[0]:%Y-%m-%d}", n_names=1, keep_rank=1, tax=False)
        assert run.realised[0].sale_value / (30 * run.realised[0].quantity) == pytest.approx(expected)


def test_circuit_locked_orders_do_not_fill():
    m = market({"A": np.full(5, 100.0)})
    m.locked[0, 0] = 1
    run = portfolio.simulate(m, {e: np.array([0]) for e in m.ends}, f"{m.ends[0]:%Y-%m-%d}", n_names=1, keep_rank=1, respect_circuits=True)
    assert run.holdings[m.ends[0]] == [] and run.holdings[m.ends[1]] == [0]


def frame(n=80, months=6):
    rng = np.random.default_rng(1)
    d = pd.DataFrame([{"root": f"R{i:03d}", "symbol": f"R{i:03d}", "m": m} for m in ENDS[-months:] for i in range(n)])
    d["ser"], d["raw"], d["age"], d["traded"], d["tv_126"] = "EQ", 100.0, 500.0, 1.0, 1e9
    for c in features.ML:
        if c not in d:
            d[c] = rng.random(len(d)) + 0.01
    d["exec_open"], d["c"] = 100 + rng.random(len(d)), 100.0
    return d


def test_universe_filter_and_rank_order():
    d = frame()
    d.loc[0, "raw"], d.loc[1, "tv_126"], d.loc[2, "age"], d.loc[3, "ser"] = 4.0, 1e5, 100, "BZ"
    keep = signals.in_universe(d, signals.FLOORS["LIQ"])
    assert not keep[:4].any() and keep[4:].all()
    u = signals.add_signals(d[keep])
    roots = np.sort(d["root"].unique())
    top = signals.rank_lists(u, "COMBO", roots)[ENDS[-1]]
    month = u[u["m"] == ENDS[-1]].set_index("root")["COMBO"]
    assert month[roots[top[0]]] == month.max() and len(top) == len(month)


class FakeModel:
    """Stands in for LightGBM and remembers which rows each fit saw."""

    seen: list = []
    booster_ = type("B", (), {"feature_importance": staticmethod(lambda kind: np.ones(len(features.ML)))})

    def __init__(self, **kw): ...

    def fit(self, x, y):
        FakeModel.seen.append(x.index)
        return self

    def predict(self, x):
        return np.arange(len(x), dtype=float)


@pytest.fixture
def fake_model(monkeypatch):
    import lightgbm
    FakeModel.seen = []
    monkeypatch.setattr(lightgbm, "LGBMRegressor", FakeModel)
    return FakeModel


def big_frame(horizon):
    d = ml.add_label(frame(months=30), horizon)
    return pd.concat([d.assign(root=d["root"] + str(i)) for i in range(8)], ignore_index=True)


def test_ml_label_spans_open_to_open():
    d = frame(months=30)
    x = d[d["root"] == "R005"].set_index("m")["exec_open"]
    for h in (1, 6):
        y = ml.add_label(d, h)
        y = y[y["root"] == "R005"].set_index("m")["fwd"]
        assert y.iloc[0] == pytest.approx(x.iloc[h] / x.iloc[0] - 1)
        assert y.iloc[-h:].isna().all() and y.iloc[:-h].notna().all()


def test_ml_label_uses_the_last_price_of_a_company_that_died_inside_the_horizon():
    d = frame(months=10)
    ends = np.sort(d["m"].unique())
    d.loc[d["root"] == "R005", "c"] = 40.0
    d = d[~((d["root"] == "R005") & (d["m"] > ends[2]))]
    y = ml.add_label(d, 6)
    row = y[(y["root"] == "R005") & (y["m"] == ends[0])]
    assert row["fwd"].iat[0] == pytest.approx(40.0 / row["exec_open"].iat[0] - 1)


@pytest.mark.parametrize("horizon, last_label_month", [(1, "2018-11"), (6, "2018-06")])
def test_training_labels_end_before_the_first_prediction(fake_model, horizon, last_label_month):
    big = big_frame(horizon)
    score, _ = ml.walk_forward(big, first_year=2019, horizon=horizon)
    # a label from month t ends at the open after month t + horizon, which must lie before January 2019's month-end
    assert big.loc[fake_model.seen[0], "m"].max().strftime("%Y-%m") == last_label_month
    assert score[big["m"].dt.year == 2019].notna().all() and score[big["m"].dt.year < 2019].isna().all()


def test_the_monthly_refit_is_purged_for_every_month_it_scores(fake_model, monkeypatch):
    monkeypatch.setattr(ml, "MIN_NAMES", 10)
    big = big_frame(6)
    score, gain = ml.fit_latest(big)
    assert [big.loc[i, "m"].max().strftime("%Y-%m") for i in fake_model.seen] == ["2019-03", "2019-04", "2019-05"]  # for Oct, Nov, Dec
    assert score.notna().all() and set(big.loc[score.index, "m"]) == {ENDS[-1]} and gain.sum() == pytest.approx(1)


def test_smoothing_averages_only_the_months_a_company_has():
    u = pd.DataFrame({"root": ["A"] * 3 + ["B"], "m": [*ENDS[-3:], ENDS[-1]]})
    out = ml.smoothed(u, pd.Series([1.0, 2.0, 6.0, 5.0]), 3)
    assert out.tolist() == [1.0, 1.5, 3.0, 5.0]


def test_bootstrap_p_separates_signal_from_noise():
    rng = np.random.default_rng(0)
    assert study.bootstrap_p(0.02 + 0.03 * rng.standard_normal(200)) < 0.01
    assert study.bootstrap_p(-0.01 + 0.03 * rng.standard_normal(200)) > 0.9


def ist(*a):
    return datetime(*a, tzinfo=paper.IST)


def fake_rankings(months, m):
    names = [[f"R{i:03d}", f"S{i:03d}"] for i in range(60)]
    return {s: names for s in paper.STRATEGIES}, 60, pd.Series({"hi52": 1.0})


def test_paper_log_is_append_only_and_refuses_hindsight(tmp_path, monkeypatch):
    monkeypatch.delenv("INVESTBOT_AGENT", raising=False)
    monkeypatch.setattr(paper, "rankings", fake_rankings)
    monkeypatch.setattr(paper, "market_trend", lambda months, m: True)
    with pytest.raises(ValueError, match="hindsight"):
        paper.make_decision(None, ENDS[-1], ist(2020, 1, 20, 8))
    rec = paper.make_decision(None, ENDS[-1], ist(2020, 1, 1, 8))
    path = tmp_path / "paper" / "log.jsonl"
    paper.append(path, rec)
    with pytest.raises(ValueError, match="append-only"):
        paper.append(path, rec | {"month_end": "2019-12-30"})  # same month, a day off after a data refresh
    log = paper.read_log(path)
    assert paper.is_logged(log, ENDS[-1]) and not paper.is_logged(log, ENDS[-2])
    hold, buy, sell = paper.target_names(log)
    assert len(hold) == portfolio.N_NAMES and buy == hold and sell == []
    monkeypatch.setenv("INVESTBOT_AGENT", "1")
    with pytest.raises(ValueError, match="agents never"):
        paper.append(path, rec | {"month_end": "2020-01-31"})


def test_the_month_is_over_in_india_not_in_utc():
    ends = pd.DatetimeIndex(["2019-11-29", "2019-12-31"])
    assert paper.last_complete_month(ends, datetime(2019, 12, 31, 20, tzinfo=timezone.utc)) == ends[1]  # 01:30 on 1 January in India
    assert paper.last_complete_month(ends, datetime(2019, 12, 31, 12, tzinfo=timezone.utc)) == ends[0]


@pytest.mark.parametrize("logged, filled", [
    (ist(2019, 7, 1, 8, 0), "2019-07-01"),  # Monday before the bell
    (ist(2019, 7, 1, 9, 15), "2019-07-02"),  # the bell has gone
    (ist(2019, 7, 5, 18, 0), "2019-07-08"),  # Friday evening
    (ist(2019, 12, 31, 18, 0), None),  # the next session isn't here yet
])
def test_paper_orders_fill_only_after_they_were_logged(logged, filled):
    day = paper.fill_day(logged.astimezone(timezone.utc).isoformat(), SESSIONS)
    assert day == (None if filled is None else pd.Timestamp(filled))


def test_replay_buys_whole_shares_at_the_first_open_after_the_log_entry():
    m = market({f"R{i:03d}": np.full(4, 1000.0 if i else 90_000.0) for i in range(40)})
    names = [[f"R{i:03d}", f"S{i:03d}"] for i in range(40)]
    log = [{"month_end": f"{m.ends[0]:%Y-%m-%d}", "logged_at": ist(2019, 10, 3, 20).isoformat(), "COMBO": names}]
    asked = []

    def opens_on(day):
        asked.append(day)
        return pd.Series(1100.0, m.roots).where(m.roots != "R000", 90_000.0)

    m.ends = pd.DatetimeIndex(["2019-09-30", *m.ends[1:]])
    log[0]["month_end"] = "2019-09-30"
    run = paper.replay(log, m, SESSIONS, opens_on)
    assert asked == [pd.Timestamp("2019-10-04")]
    buys = [o for o in run.orders if o[1] == "BUY"]
    assert buys == run.orders  # the sale that values the book at the end is not an order
    assert len(buys) == 30 and all(o[3] == 15 and o[4] == 1100 and o[0] == date(2019, 10, 4) for o in buys)
    assert 0 not in {o[2] for o in buys}  # one share of it costs more than a slot
    assert run.nav.iloc[1] < 500_000 and len(run.holdings[m.ends[2]]) == 30  # later months had no decision: held


def test_only_a_live_signal_may_tilt():
    kw = dict(as_of=date(2027, 1, 1), holdings=["O'NEIL"], equity={"ret": 10.1, "vol": 21.6}, evidence={})
    with pytest.raises(ValueError, match="only a live"):
        contract.build(status="paper", views={"equity": 2}, **kw)
    with pytest.raises(ValueError, match="may not exceed"):
        contract.build(status="live", views={"equity": 25}, **kw)
    sql = contract.to_sql(contract.build(status="paper", **kw))
    assert "O''NEIL" in sql and sql.count(";") == 1


def test_external_check_correlates_with_itself():
    rng, d = np.random.default_rng(5), []
    for i in range(300):
        c = 100 * np.exp(np.cumsum(0.05 * rng.standard_normal(30)))
        d.append(pd.DataFrame({"root": f"R{i:02d}", "m": ENDS[-30:], "c": c, "mom_12_1": rng.random(30), "tv_126": 1e8 + 1e6 * i,
                               "traded": 1.0, "age": 500, "raw": 50.0}))
    months = pd.concat(d, ignore_index=True)
    zero = pd.DataFrame({"WML": 0.0, "MF": 0.0, "RF": 0.0}, index=[f"{m:%Y-%m}" for m in ENDS[-30:]])
    first = study.external_check(months, zero, "2015-01-01")
    assert list(first["series"]) == ["wml", "market"] and (first["months"] == 29).all() and (first["IIMA"] == 0).all()


def test_capacity_is_set_by_the_thinner_names_and_today():
    m = pd.DataFrame({"m": pd.to_datetime(["2020-01-31"] * 4 + ["2020-02-28"] * 4), "symbol": list("ABCD") * 2,
                      "tv_126": [1.0] * 4 + [1e8, 2e8, 3e8, 9e9]})
    assert paper.capacity(m, ["A", "B", "C"]) == pytest.approx(portfolio.N_NAMES * 0.1 * 1.5e8)
    assert paper.capacity(m, []) == 0.0


def test_the_model_can_be_created_from_what_requirements_txt_installs():
    import lightgbm

    lightgbm.LGBMRegressor(**ml.PARAMS)  # raises without scikit-learn, which lightgbm doesn't install
