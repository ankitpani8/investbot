"""
Buying gold with the trend, and how much gold (docs/research/PREREG_cadence.md, part B). And borrowing (part C). Pure.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investbot.slow.mix import describe

TREND, YEARS, WAIT_TAX, SPLIT = 10, 10, 0.30, "2000-01"
RULES = ("FLAT", "TREND", "DIP")
MARGIN_RATE, TRADE_COST = 0.1495, 0.001
LEVERS = (1.0, 1.25, 1.5, 2.0)


def above_average(price: np.ndarray, window: int = TREND) -> np.ndarray:
    """At or above the average of the last ``window`` months, this one included. True until known."""
    mean = pd.Series(price).rolling(window).mean().to_numpy()
    return (price >= mean) | np.isnan(mean)


def buy_plan(price: np.ndarray, on: np.ndarray, bills: np.ndarray, rule: str) -> float:
    """Final value of Rs 100 a month. ``on[t]`` was known before month ``t``'s purchase; ``bills[t]`` is earned from t-1 to t."""
    waiting = units = 0.0
    for t, p in enumerate(price):
        waiting = waiting * (1 + bills[t]) + 100.0
        if rule == "FLAT" or on[t] == (rule == "TREND"):
            units, waiting = units + waiting / p, 0.0
    return units * price[-1] + waiting


def timing(months: list[str], price: np.ndarray, rf: np.ndarray, first: str = "1980-01") -> pd.DataFrame:
    """One row per 10-year window: the final value of each rule over FLAT's."""
    on = np.r_[True, above_average(price)[:-1]]
    bills, n, rows = rf * (1 - WAIT_TAX), 12 * YEARS, []
    for i in range(months.index(first), len(months) - n + 1):
        s = slice(i, i + n)
        v = {r: buy_plan(price[s], on[s], bills[s], r) for r in RULES}
        rows.append({"start": months[i], **{r: v[r] / v["FLAT"] - 1 for r in RULES[1:]}})
    return pd.DataFrame(rows)


def judge(windows: pd.DataFrame) -> pd.DataFrame:
    old, rows = windows["start"] < SPLIT, []
    for r in RULES[1:]:
        parts = {"early": windows.loc[old, r], "late": windows.loc[~old, r]}
        row = {"rule": r, **{f"{k} {n}": f(x) for k, x in parts.items() for n, f in (("wins", lambda x: (x > 0).mean()), ("median", np.median))}}
        row.update(worst=windows[r].min(), best=windows[r].max())
        row["passes"] = all(row[f"{k} wins"] >= 0.6 and row[f"{k} median"] > 0.01 for k in parts)
        rows.append(row)
    return pd.DataFrame(rows)


def blend(months: list[str], returns: np.ndarray, weights: np.ndarray, tax: np.ndarray, cost: float = TRADE_COST) -> np.ndarray:
    """Monthly returns of a mix (asset x month) put back on its weights each January, gains taxed at ``tax`` per asset."""
    pot, basis, worth, out = weights.copy(), weights.copy(), 1.0, np.empty(len(months))
    for t, m in enumerate(months):
        if t and m.endswith("-01"):
            over = np.maximum(pot - weights * pot.sum(), 0)
            part = over / np.where(pot > 0, pot, 1)
            lost = over.sum() * cost * 2 + (np.maximum(over - part * basis, 0) * tax).sum()
            short = np.maximum(weights * pot.sum() - pot, 0)
            add = (over.sum() - lost) * short / short.sum() if short.sum() > 0 else 0.0
            pot, basis = pot - over + add, basis * (1 - part) + add
        pot = pot * (1 + returns[:, t])
        out[t], worth = pot.sum() / worth - 1, pot.sum()
    return out


def amounts(months: list[str], index, debt, gold, cash, intl, rf) -> pd.DataFrame:
    """Balanced mix (50/30/10/5/5) with 10, 15 and 20% gold."""
    tax, rows = np.array([0.125, 0.0, 0.125, 0.0, 0.125]), []
    for more, source in [(0, "–"), *((x, s) for x in (5, 10) for s in ("shares", "debt", "half each"))]:
        a = {"shares": 1.0, "debt": 0.0, "half each": 0.5}.get(source, 0.0)
        w = np.array([50 - more * a, 30 - more * (1 - a), 10 + more, 5, 5]) / 100
        row = {"gold": f"{10 + more}%", "taken from": source}
        for part, label in ((1.0, "gold's whole lead"), (0.5, "half"), (0.0, "none")):
            g = gold - (1 - part) * (gold - rf).mean()
            row[label] = describe(blend(months, np.array([index, debt, g, cash, intl]), w, tax), months, rf)
        rows.append(row)
    return pd.DataFrame(rows)


def borrow(r: np.ndarray, lever: float, on: np.ndarray, rate: float = MARGIN_RATE) -> np.ndarray:
    """Monthly returns with ``lever`` times the money in the book while ``on``, put back to ``lever`` every month."""
    extra = (lever - 1) * on
    moved = np.abs(np.diff(np.r_[0.0, extra])) + extra * np.abs(r) * lever  # opened or closed, and trued up after the month's move
    return np.maximum(r + extra * (r - rate / 12) - TRADE_COST * moved, -1.0)


def margin(months: list[str], books: dict[str, tuple[np.ndarray, np.ndarray]], index: np.ndarray, rf: np.ndarray) -> pd.DataFrame:
    rows = []
    for b, (r, on) in books.items():
        for part in (1.0, 0.5):
            if b == "INDEX" and part != 1.0:
                continue
            x = index + part * (r - index)
            for k in LEVERS:
                rows.append({"book": b, "lead": part, "lever": k, **describe(borrow(x, k, on), months, rf)})
    return pd.DataFrame(rows)
