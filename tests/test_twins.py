"""Digital twins: the same rule as Dynora's engine, no money lost or made, paths inside their half, the registered choice."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from investbot.slow import twins


def flat(months=132, index=0.0, books=0.0, keep=1.0, **kw):
    z = np.zeros(months)
    r = {k: z + kw.get(k, 0.0) for k in ("debt", "gold", "cash", "intl")}
    return twins.Returns([str(i) for i in range(months)], z + index, **r, books=np.full((3, 4, months), float(books)), exit=np.full(3, keep))


def test_new_money_goes_where_dynoras_own_engine_sends_it():
    cases = json.loads((Path(__file__).parent / "fixtures" / "dynora_rule.json").read_text())
    a = lambda k: np.array([c[k] for c in cases], float)  # noqa: E731
    target = np.array([twins.TARGETS[c["risk"]] for c in cases], float).T / 100
    safety, goal, new = twins.allocate(a("free"), list(a("have").T), a("gap"), a("months"), a("need"), target)
    assert len(cases) == 400
    np.testing.assert_allclose(safety, a("safety"))
    np.testing.assert_allclose(np.where(goal >= 500, goal, 0), a("goal"))
    np.testing.assert_allclose(np.where(new >= 500, new, 0).T, a("long"))


def test_without_returns_or_tax_every_rupee_is_accounted_for():
    homes, table = twins.households(60), twins.settings()
    out = twins.live(homes, table, flat(), twins.paths(homes, 0, 132, False))
    np.testing.assert_allclose(out["worth"] + out["paid_out"], out["put_in_nominal"], atol=0.01)
    assert out["sleeve"].max() > 0 and out["taxed"].max() < 0.01


def test_a_better_book_helps_only_those_who_hold_it():
    homes, table = twins.households(60), twins.settings()
    path = twins.paths(homes, 0, 132, False)
    a, b = (twins.live(homes, table, flat(index=0.01, books=x), path)["multiple"] for x in (0.01, 0.02))
    index_only = (table["book"] == "INDEX").to_numpy()
    np.testing.assert_allclose(a[:, index_only], b[:, index_only])
    assert (b[:, ~index_only] >= a[:, ~index_only] - 1e-9).all() and b[:, ~index_only].mean() > a[:, ~index_only].mean()


def test_yearly_rebalancing_sells_what_ran_away_and_pays_tax():
    homes = twins.households(40)
    homes = {**homes, "due": homes["due"] * 0, "jobless": homes["jobless"] & False, "start": homes["income"] * 60}
    table = twins.settings().query("book == 'INDEX' and risk == 'balanced' and emergency == 3").reset_index(drop=True)
    out = twins.live(homes, table, flat(gold=0.03), twins.paths(homes, 0, 132, False))
    monthly_only, yearly = (table["rebalance"] == x for x in twins.REBALANCE)
    assert out["taxed"][:, monthly_only].max() < 1 < out["taxed"][:, yearly].min()


@pytest.mark.parametrize("resampled", [False, True])
def test_paths_stay_inside_their_half(resampled):
    homes = twins.households(300)
    p = twins.paths(homes, 132, 264, resampled)
    assert p.min() >= 132 and p.max() < 264
    real = twins.paths(homes, 132, 264, False)
    steps = np.diff(real, axis=1)
    lived = np.arange(131)[None] < homes["horizon"][:, None] - 1
    assert (steps[lived] == 1).all()


def test_the_choice_is_made_on_the_first_half_and_can_fail_on_the_second():
    t = twins.settings().query("risk == 'balanced'").reset_index(drop=True)
    t = t.assign(goals_met=0.9, broke=0.01, fall=-0.3, unlucky=1.0)
    star = t.index[(t["book"] == "COMBO") & (t["share"] == 25) & (t["emergency"] == 6) & (t["rebalance"] == "yearly")][0]
    wild = t.index[(t["book"] == "MOMVOL") & (t["share"] == 60) & (t["emergency"] == 6) & (t["rebalance"] == "yearly")][0]
    early = t.copy()
    early.loc[star, "unlucky"], early.loc[wild, ["unlucky", "fall"]] = 1.2, [1.5, -0.5]
    late = t.copy()
    late.loc[star, "unlucky"] = 1.1
    good = twins.choose(early, late, "balanced")
    assert good["pick"]["book"] == "COMBO" and good["confirmed"]
    late.loc[star, "unlucky"] = 0.9
    assert not twins.choose(early, late, "balanced")["confirmed"]


def test_a_lump_sum_grows_at_the_index_when_everything_does():
    t = twins.lump_sum(flat(24, index=0.01, books=0.01, debt=0.01, gold=0.01, cash=0.01, intl=0.01))
    assert (t["cagr"] < 1.01**12 - 1 + 1e-9).all() and t["cagr"].min() > 0.11


def test_paper_twins_live_only_the_months_there_are():
    ret = flat(3, index=0.02, books=0.05)
    out = twins.since(twins.households(50), twins.settings(), ret)
    assert np.isfinite(out["multiple"]).all() and (out["worth"] > 0).all()
    longer = twins.since(twins.households(50), twins.settings(), flat(6, index=0.02, books=0.05))
    assert (longer["put_in_nominal"] >= out["put_in_nominal"]).all()
