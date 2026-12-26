"""Events on top of a monthly list, and other countries (docs/research/PREREG_world_and_pace.md)."""

import numpy as np
import pandas as pd
import pytest

from investbot.slow import abroad, pace

ENDS = pd.date_range("2026-01-02", periods=6, freq="7D")
ROOTS = np.array(["A", "B", "C", "D"])


def _events(*rows):
    return pd.DataFrame(rows, columns=["root", "d", "kind"]).astype({"d": "datetime64[ns]"})


def test_price_events_do_not_see_later_bars():
    rng = np.random.default_rng(5)
    c, tv = 100 * np.exp(np.cumsum(rng.normal(0, 0.03, 700))), rng.lognormal(10, 1.2, 700)
    full, cut = pace.price_events(c, tv), pace.price_events(c[:500], tv[:500])
    assert all((full[k][:500] == cut[k]).all() for k in full) and full["SURGE-UP"].any() and full["BREAKDOWN"].any()


def test_a_break_counts_only_after_a_quiet_spell():
    on = np.zeros(200, bool)
    on[[70, 75, 150]] = True
    assert np.flatnonzero(pace._first(on)).tolist() == [70, 150]


def test_a_bad_event_drops_a_company_until_the_next_monthly_list():
    slow = {ENDS[0]: np.array([0, 1, 2, 3]), ENDS[4]: np.array([1, 0, 2, 3])}
    got = pace.overlay(slow, ENDS, _events(("A", ENDS[1] - pd.Timedelta(days=1), "BREAKDOWN")), ROOTS, out=True, into=False)
    assert [got[m].tolist() for m in ENDS] == [[0, 1, 2, 3], [1, 2, 3, 0], [1, 2, 3, 0], [1, 2, 3, 0], [1, 0, 2, 3], [1, 0, 2, 3]]


def test_a_good_event_lifts_a_company_once_and_is_not_known_early():
    slow = {ENDS[0]: np.array([0, 1, 2, 3])}
    twice = _events(("D", ENDS[2] - pd.Timedelta(days=2), "SURGE-UP"), ("D", ENDS[2], "BREAKOUT"))
    got = pace.overlay(slow, ENDS, twice, ROOTS, out=False, into=True)
    assert got[ENDS[1]].tolist() == [0, 1, 2, 3] and got[ENDS[2]].tolist() == [3, 0, 1, 2]


def test_result_events_are_ranked_against_the_year_before_only():
    days = pd.bdate_range("2024-01-01", periods=600)
    r = pd.DataFrame({"root": "A", "ready": days, "value": np.linspace(-1, 1, 600)})
    got = pace.result_events(pd.concat([r.assign(root=x) for x in "ABCD"], ignore_index=True))
    assert set(got["kind"]) == {"RESULTS-UP"}  # every new value is the highest so far
    assert got["d"].min() > days[100]


def test_fading_starts_at_the_next_open():
    days = pd.bdate_range("2024-01-01", periods=140)
    closes = np.full((140, 2), 100.0)
    opens = closes.copy()
    closes[11:, 0], opens[11, 0], opens[12:, 0] = 110.0, 105.0, 110.0  # event at 10, opens up 5%, closes up 10%
    x = pace.fading(_events(("A", days[10], "SURGE-UP")), opens, closes, np.ones((140, 2), bool), days, np.array(["A", "B"]))
    first = x[x["span"] == "1-5"].iloc[0]
    assert first["lead"] == pytest.approx((110 / 105 - 1) / 2)  # less the average of both companies


def test_many_related_markets_are_worth_few():
    assert abroad.worth(8, 0.0) == 8 and abroad.worth(8, 1.0) == 1
    assert abroad.worth(8, 0.43) == pytest.approx(2.0, abs=0.01)


def test_countries_need_a_full_record_and_enough_stocks():
    m = pd.period_range("2005-01", "2025-12", freq="M").astype(str)
    row = lambda c, n, months: pd.concat([pd.DataFrame({"country": c, "date": [x + "-28" for x in months], "factor": f, "n_stocks": n, "ret": 0.01}) for f in (abroad.MOMENTUM, abroad.LOW_VOL)])  # noqa: E731
    got = abroad.rule_by_country(pd.concat([row("USA", 500, m), row("SAU", 60, m), row("DEU", 300, m[10:])]))
    assert list(got) == ["USA"] and got["USA"].iloc[0] == pytest.approx(0.01)
