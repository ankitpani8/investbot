"""
A pace for each indicator: how fast its news fades, and events read weekly on top of a monthly list
(docs/research/PREREG_world_and_pace.md, part C). Pure: arrays and frames in, tables out.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investbot.evaluation.stats import bh_adjust
from investbot.slow import cadence, portfolio, study

SPANS = {"1-5": (1, 5), "6-21": (6, 21), "22-63": (22, 63), "64-126": (64, 126)}
BIG, MOVE, QUIET, HIGH, SUPPORT = 5.0, 0.03, 60, 252, 200
BAD, GOOD = ("SURGE-DOWN", "BREAKDOWN", "RESULTS-DOWN"), ("SURGE-UP", "BREAKOUT", "RESULTS-UP")
NEAR, FRONT, LASTS = 150, 30, 13  # names on the list a good event can lift, places it lifts them to, weeks it counts


def _first(on: np.ndarray, quiet: int = QUIET) -> np.ndarray:
    """True where ``on`` holds and held on none of the ``quiet`` bars before."""
    before = pd.Series(on).shift(1, fill_value=False).rolling(quiet, min_periods=quiet).max().to_numpy()
    return on & (before == 0)


def price_events(c: np.ndarray, tv: np.ndarray) -> dict[str, np.ndarray]:
    """Bars at whose close each event became known. One company, adjusted closes and traded value."""
    s, ret = pd.Series(c), np.r_[np.nan, c[1:] / c[:-1] - 1]
    usual = pd.Series(tv).shift(1).rolling(126, min_periods=100).median().to_numpy()
    with np.errstate(invalid="ignore"):
        surge = tv >= BIG * usual
        high = c >= s.rolling(HIGH).max().to_numpy()
        under = c < s.rolling(SUPPORT).mean().to_numpy()
        return {"SURGE-UP": surge & (ret > MOVE), "SURGE-DOWN": surge & (ret < -MOVE), "BREAKOUT": _first(high), "BREAKDOWN": _first(under)}


def result_events(reactions: pd.DataFrame) -> pd.DataFrame:
    """RESULTS-UP / -DOWN: in the best or worst tenth of the reactions known in the year before."""
    r = reactions.sort_values("ready", kind="stable")
    days = pd.DatetimeIndex(np.sort(r["ready"].unique()))
    values, ready = r["value"].to_numpy(), r["ready"].to_numpy()
    out = []
    for d in days:
        a, b, e = ready.searchsorted(np.datetime64(d - pd.Timedelta(days=365))), ready.searchsorted(np.datetime64(d)), ready.searchsorted(np.datetime64(d), "right")
        if b - a < 500:
            continue
        low, high = np.quantile(values[a:b], [0.1, 0.9])
        now = r.iloc[b:e]
        out += [now.loc[now["value"] >= high, ["root"]].assign(d=d, kind="RESULTS-UP"), now.loc[now["value"] <= low, ["root"]].assign(d=d, kind="RESULTS-DOWN")]
    return pd.concat(out, ignore_index=True)


def fading(events: pd.DataFrame, opens: np.ndarray, closes: np.ndarray, eligible: np.ndarray, days: pd.DatetimeIndex, roots: np.ndarray) -> pd.DataFrame:
    """Average return after an event less the eligible average, bought at the next open. Session x company matrices.

    t-values treat each calendar month as one observation, since events of one month share the market."""
    filled = pd.DataFrame(closes).ffill(limit=10).to_numpy()
    e = events[events["root"].isin(roots)]
    i, j = days.get_indexer(e["d"]), np.searchsorted(roots, e["root"].to_numpy(str))
    ok = (i >= 0) & (i + 1 < len(days))
    e, i, j = e[ok], i[ok], j[ok]
    ok = eligible[i, j]
    e, i, j = e[ok], i[ok], j[ok]
    rows = []
    for span, (a, b) in SPANS.items():
        start = np.full_like(opens, np.nan)
        if a == 1:
            start[:-1] = opens[1:]
        else:
            start[:-(a - 1)] = filled[a - 1:]
        end = np.full_like(opens, np.nan)
        end[:-b] = filled[b:]
        with np.errstate(invalid="ignore", divide="ignore"):
            r = np.clip(end / start - 1, -0.95, 3.0)
        usual = np.nanmean(np.where(eligible, r, np.nan), axis=1)
        x = pd.DataFrame({"kind": e["kind"].to_numpy(), "month": days[i].to_period("M"), "x": r[i, j] - usual[i]}).dropna()
        for kind, g in x.groupby("kind"):
            by = g.groupby("month")["x"].mean()
            rows.append({"event": kind, "span": span, "events": len(g), "lead": g["x"].mean(), "t": by.mean() / by.std() * len(by) ** 0.5})
    return pd.DataFrame(rows)


def overlay(slow: dict, ends: pd.DatetimeIndex, events: pd.DataFrame, roots: np.ndarray, out: bool, into: bool,
            goods=GOOD, bads=BAD) -> dict[pd.Timestamp, np.ndarray]:
    """Weekly lists from the month's list plus the events known by each week-end."""
    e = events[events["root"].isin(roots)]
    col, week = np.searchsorted(roots, e["root"].to_numpy(str)), ends.searchsorted(e["d"])
    good, bad = e["kind"].isin(goods).to_numpy(), e["kind"].isin(bads).to_numpy()
    lists, base, dropped = {}, None, set()
    ups = [np.unique(col[(week == w) & good]) for w in range(len(ends))]  # two events in a week are one company
    downs = [col[(week == w) & bad] for w in range(len(ends))]
    for w, m in enumerate(ends):
        if m in slow:
            base, dropped = slow[m], set()
        if base is None:
            continue
        x = base
        if into:
            near, front = set(base[:NEAR].tolist()), []
            for back in range(LASTS):
                if w - back < 0:
                    break
                front += [r for r in ups[w - back].tolist() if r in near and r not in front]
            front = front[:FRONT]
            lifted = set(front)
            x = np.array(front + [r for r in x.tolist() if r not in lifted], dtype=base.dtype)
        if out:
            dropped |= set(downs[w].tolist())
            gone = np.isin(x, list(dropped))
            x = np.r_[x[~gone], x[gone]]
        lists[m] = x
    return lists


RULES = {"FASTOUT": (True, False), "FASTIN": (False, True), "OWNPACE": (True, True)}


def run_tests(grid: cadence.Grid, events: pd.DataFrame, goods=GOOD, bads=BAD) -> pd.DataFrame:
    rows = []
    for base in ("COMBO", "MOMVOL"):
        slow = grid.ranks(base, grid.month_last)
        spans = {"cagr": {}, "early": {"end": study.SPLIT}, "late": {"start": study.SPLIT}}
        ref = {k: grid.run(slow, **w) for k, w in spans.items()}
        rows.append({"base": base, "rule": "monthly", **cadence.describe(ref["cagr"], grid.rf), "early": ref["early"].cagr, "late": ref["late"].cagr})
        for rule, (out, into) in RULES.items():
            lists = overlay(slow, grid.ends[grid.ends >= pd.Timestamp(study.START)], events, grid.market.roots, out, into, goods, bads)
            runs: dict[str, portfolio.Run] = {k: grid.run(lists, **w) for k, w in spans.items()}
            rows.append({"base": base, "rule": rule, **cadence.describe(runs["cagr"], grid.rf), "early": runs["early"].cagr, "late": runs["late"].cagr,
                         "p": cadence.lead_p(runs["cagr"].nav, ref["cagr"].nav), "ahead": all(runs[k].cagr > ref[k].cagr for k in spans)})
    t = pd.DataFrame(rows)
    tested = t["p"].notna()
    t.loc[tested, "q"] = bh_adjust(t.loc[tested, "p"].astype(float))
    return t.assign(passes=tested & t["ahead"].eq(True) & (t["q"] < 0.10))
