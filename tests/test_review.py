"""The monthly Claude review: what it may say and save, and the facts it gets."""

import json
from datetime import date

import numpy as np
import pandas as pd
import pytest

from investbot.slow import portfolio, review
from tests.test_slow_sleeve import market

PLAN = {"title": "Published accounts!", "idea": "i", "new_information": "n", "rule": "r", "pass_rule": "p", "why_it_may_fail": "w", "tests": 4}


def answer(**kw):
    return {"summary": "Up 6.5% against 11.4%.", "gained": "SBIN made Rs 3,445.", "lost": "IPCALAB.", "versus_history": "4% of months were as bad.",
            "data_faults": [], "watch": ["Is SBIN still held?"], "test_plan": None} | kw


PACKET = json.dumps({"month_pct": 6.5, "index": 11.4, "rupees": 3445, "share": 4, "value": 548375, "worst": -1300})


def test_a_good_answer_is_saved_as_one_file(tmp_path):
    out = review.save(review.parse("Here it is:\n```json\n" + json.dumps(answer()) + "\n```"), PACKET, "2027-01", date(2027, 2, 2), tmp_path)
    assert [str(p.relative_to(tmp_path)) for p in out] == ["reviews/2027-01.md"]
    assert "Every number above 12 was found" in out[0].read_text() and "None this month." in out[0].read_text()
    with pytest.raises(ValueError, match="already has a review"):
        review.save(answer(), PACKET, "2027-01", date(2027, 2, 3), tmp_path)


@pytest.mark.parametrize("change, reason", [
    ({"summary": ""}, "summary"), ({"summary": "x" * 701}, "701 characters"), ({"watch": ["a"] * 4}, "watch"), ({"set_champion": "MOMVOL"}, "unknown fields"),
    ({"test_plan": PLAN | {"tests": 13}}, "from 1 to 12"), ({"test_plan": {"title": "x"}}, "test_plan 'idea'"),
])
def test_an_answer_outside_the_limits_is_refused_with_a_reason(change, reason):
    with pytest.raises(ValueError, match=reason):
        review.parse(json.dumps(answer(**change)))
    with pytest.raises(ValueError, match="no JSON"):
        review.parse("All good this month.")


def test_one_test_plan_a_quarter_and_it_waits_for_ankit(tmp_path):
    review.save(answer(test_plan=PLAN), PACKET, "2027-01", date(2027, 2, 2), tmp_path)
    review.save(answer(test_plan=PLAN | {"title": "../../config/sleeve"}), PACKET, "2027-02", date(2027, 3, 2), tmp_path)
    files = sorted(str(p.relative_to(tmp_path)) for p in tmp_path.rglob("*.md"))
    assert files == ["proposals/2027-Q1-published-accounts.md", "reviews/2027-01.md", "reviews/2027-02.md"]
    assert "waiting for Ankit" in (tmp_path / files[0]).read_text() and "offered and dropped" in (tmp_path / files[2]).read_text()
    review.save(answer(test_plan=PLAN | {"title": "../../config/sleeve"}), PACKET, "2027-03", date(2027, 4, 2), tmp_path)
    assert (tmp_path / "proposals" / "2027-Q2-config-sleeve.md").exists()


def test_numbers_that_are_not_in_the_facts_are_named():
    assert review.unsupported("Up 6.5% and 11%, SBIN Rs 3,445, value 5.48 lakh, 3 names, worst Rs 1,300 or -1300", PACKET) == []
    assert review.unsupported("It fell 27.3% and made Rs 9,100.", PACKET) == ["27.3", "9,100"]


def test_contributions_add_up_to_the_change_in_value_before_costs():
    rng = np.random.default_rng(4)
    m = market({r: 100 * np.exp(np.cumsum(rng.normal(0, 0.08, 8))) for r in "ABCDE"})
    ranks = {e: rng.permutation(5) for e in m.ends}
    run = portfolio.simulate(m, ranks, f"{m.ends[0]:%Y-%m-%d}", n_names=2, keep_rank=2, tax=False)
    a, b = m.ends[3], m.ends[4]
    c = review.contributions(run, m, {"A": "Alpha"}, a, b)
    costs = sum(o[5] for o in run.orders if a < pd.Timestamp(o[0]) <= b)
    assert costs > 0 and c["rupees"].sum() - costs == pytest.approx(run.nav[b] - run.nav[a], abs=0.01)


def test_flags_name_jumps_adjustments_and_missing_sessions():
    d = pd.date_range("2027-01-01", periods=4)
    good = pd.DataFrame({"company": "CALM", "d": d, "c": [10, 10.1, 10, 10.2], "raw": [10, 10.1, 10, 10.2]})
    split = pd.DataFrame({"company": "SPLIT", "d": d, "c": [5, 5, 5.1, 5], "raw": [10, 10, 5.1, 5]})
    jump = pd.DataFrame({"company": "JUMP", "d": d[:3], "c": [10, 13, 13], "raw": [10, 13, 13]})
    out = review.data_flags(pd.concat([good, split, jump]), 4)
    assert len(out) == 3 and not any("CALM" in x for x in out)
    assert any("+30.0% on 2027-01-02" in x for x in out) and any("SPLIT" in x and "adjusted" in x for x in out) and any("3 of 4" in x for x in out)


def test_a_months_place_in_history():
    assert review.place_in_history(-2.0, np.array([-3.0, -1.0, 0.0, 1.0])) == 0.25 and review.quarter(date(2027, 3, 31)) == "2027-Q1"
