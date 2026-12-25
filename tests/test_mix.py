"""The gold mix and its placebo: accounting, tax on rebalancing, no lookahead, and the pass rule."""

import numpy as np
import pandas as pd
import pytest

from investbot.slow import mix

MONTHS = [f"{y}-{m:02d}" for y in range(2005, 2013) for m in range(1, 13)]
N = len(MONTHS)
RNG = np.random.default_rng(1)
STOCKS, GOLD = RNG.normal(0.012, 0.05, N), RNG.normal(0.008, 0.04, N)


def test_a_mix_of_equals_earns_what_they_earn():
    r = np.full(N, 0.01)
    for m in mix.MIXES:
        out = mix.blend(MONTHS, r, r, r, m, 1.0)
        np.testing.assert_allclose(out[1:11], 0.01)
        assert 0.01 - 0.0011 < out[0] < 0.01  # only the cost of buying gold


def test_rebalancing_pays_tax_and_cost_on_what_is_sold():
    pot, basis = np.array([1.6, 0.4, 0.0]), np.array([0.8, 0.4, 0.0])
    new, cost_base = mix.rebalance(pot, basis, np.array([0.5, 0.5, 0.0]), None)
    assert new[0] == pytest.approx(1.0) and new[1] == pytest.approx(0.4 + (0.6 - 0.6 * 0.5 * 0.125) * 0.999)
    assert cost_base[0] == pytest.approx(0.8 * (1 - 0.6 / 1.6)) and cost_base[1] == pytest.approx(0.4 + 0.6 - 0.0375)
    kept, _ = mix.rebalance(pot, basis, np.array([0.5, 0.5, 0.0]), 0.95)
    assert kept[1] == pytest.approx(0.4 + 0.6 * 0.95 * 0.999)


def test_a_small_drift_is_left_alone():
    quiet = mix.blend(MONTHS, np.full(N, 0.002), np.zeros(N), np.zeros(N), "80/20/0", 0.5)  # selling would cost half
    assert quiet[1:].min() > 0


@pytest.mark.parametrize("name", list(mix.MIXES))
def test_no_mix_uses_the_future(name):
    full = mix.blend(MONTHS, STOCKS, GOLD, np.zeros(N), name, 0.97)
    for cut in (30, 61, 84):
        np.testing.assert_allclose(mix.blend(MONTHS[:cut], STOCKS[:cut], GOLD[:cut], np.zeros(cut), name, 0.97), full[:cut])


def test_risk_weights_favour_the_calmer_one():
    w = mix.risk_weights(STOCKS * 3, GOLD, 40)
    assert w[1] > 0.6 and sum(w) == pytest.approx(1)
    assert mix.risk_weights(STOCKS, GOLD, 35) == (0.5, 0.5, 0.0)


def test_shifts_keep_the_time_in_cash_and_never_repeat_the_real_one():
    on = pd.Series([True] * 5 + [False] * 3 + [True] * 4)
    s = mix.shifts(on)
    assert len(s) == 11 and all(x.sum() == on.sum() for x in s) and not any(x.equals(on) for x in s)


def test_only_gold_that_helps_can_pass():
    rng = np.random.default_rng(5)
    months = [f"{y}-{m:02d}" for y in range(2005, 2027) for m in range(1, 13)]
    n = len(months)
    index, rf = rng.normal(0.01, 0.05, n), np.full(n, 0.005)
    book = index + 0.003
    twin = mix.run_tests(months, index, {"B": book}, book - 0.004, rf, rf * 0.7, {"B": 1.0})  # moves with the book, earns less
    calm = mix.run_tests(months, index, {"B": book}, rng.normal(0.014, 0.03, n), rf, rf * 0.7, {"B": 1.0})
    assert not twin["passes"].any() and calm["passes"].any()
    assert twin["p"].notna().sum() == 3 and (twin["book"] == "INDEX").sum() == 4
