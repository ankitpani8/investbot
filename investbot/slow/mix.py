"""
Gold and T-bills beside a stock book, and the placebo for the move to cash (docs/research/PREREG_mix.md).

Pure: monthly return arrays in, monthly after-tax returns out. Weights for a year use returns up to the December before.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investbot.evaluation.stats import bh_adjust
from investbot.slow import metrics

MIXES = {"80/20/0": (0.8, 0.2, 0.0), "60/20/20": (0.6, 0.2, 0.2), "RISK": None}  # stocks, gold, T-bills
BAND, GAINS_TAX, GOLD_COST, LOOKBACK = 0.05, 0.125, 0.001, 36
HALVES = {"all": (None, None), "2005–15": (None, "2015-12"), "2016–26": ("2016-01", None)}


def risk_weights(stocks: np.ndarray, gold: np.ndarray, t: int) -> tuple[float, float, float]:
    """Weights at the start of month ``t`` from the ``LOOKBACK`` months before it."""
    if t < LOOKBACK:
        return 0.5, 0.5, 0.0
    a, b = (1 / x[t - LOOKBACK:t].std(ddof=1) for x in (stocks, gold))
    return a / (a + b), b / (a + b), 0.0


def blend(months: list[str], stocks: np.ndarray, gold: np.ndarray, bills: np.ndarray, mix: str, keep: float | None,
          start: int = 0) -> np.ndarray:
    """Monthly returns of the mix after tax and costs. ``keep``: what a rupee of the book leaves when sold (its own exit
    cost and tax); None for an index fund, taxed on its gain here. ``bills`` are after tax. Money goes in at month ``start``;
    the months before it only set the first weights."""
    fixed = MIXES[mix]
    pot = np.array(fixed or risk_weights(stocks, gold, start), float)
    basis = pot.copy()
    pot[1] *= 1 - GOLD_COST
    worth, out = 1.0, np.empty(len(months))
    for t, month in enumerate(months):
        if t < start:
            continue
        if t > start and month.endswith("-01"):
            want = np.array(fixed or risk_weights(stocks, gold, t))
            if fixed is None or (np.abs(pot / pot.sum() - want) > BAND).any():
                pot, basis = rebalance(pot, basis, want, keep)
        pot = pot * (1 + np.array([stocks[t], gold[t], bills[t]]))
        out[t], worth = pot.sum() / worth - 1, pot.sum()
    return out[start:]


def rebalance(pot: np.ndarray, basis: np.ndarray, want: np.ndarray, keep: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Sell what is over, pay tax and costs, buy what is short with what is left."""
    safe = np.where(pot > 0, pot, 1)
    sell = np.maximum(pot - want * pot.sum(), 0)
    gain = np.maximum(1 - basis / safe, 0)
    lost = np.array([sell[0] * (GAINS_TAX * gain[0] if keep is None else 1 - keep), sell[1] * (GAINS_TAX * gain[1] + GOLD_COST), 0.0])
    short = np.maximum(want * pot.sum() - pot, 0)
    buy = (sell.sum() - lost.sum()) * short / short.sum() if short.sum() > 0 else np.zeros(3)
    return pot - sell + buy * np.array([1, 1 - GOLD_COST, 1]), basis * (1 - sell / safe) + buy


def halve_lead(book: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return reference + 0.5 * (book - reference)


def describe(r: np.ndarray, months: list[str], rf: np.ndarray) -> dict:
    s = pd.Series(np.asarray(r) - rf, index=months)
    level = np.concatenate([[1.0], np.cumprod(1 + np.asarray(r))])
    return {"cagr": level[-1] ** (12 / len(r)) - 1, "vol": float(np.std(r, ddof=1) * 12**0.5),
            "worst_fall": float((level / np.maximum.accumulate(level) - 1).min()),
            **{f"sharpe {h}": float(metrics.sharpe(s.loc[a:b].to_numpy())) for h, (a, b) in HALVES.items()}}


def run_tests(months: list[str], index: np.ndarray, books: dict[str, np.ndarray], gold: np.ndarray, rf: np.ndarray, bills: np.ndarray,
              keep: dict[str, float]) -> pd.DataFrame:
    """The registered tests, with the book alone and the index-fund mixes as reference rows."""
    dull_gold = gold - 0.5 * (gold - rf).mean()
    by_index = {m: describe(blend(months, index, gold, bills, m, None), months, rf) for m in MIXES}
    rows = [{"book": "INDEX", "mix": "alone", **describe(index, months, rf)}, *({"book": "INDEX", "mix": m, **d} for m, d in by_index.items())]
    for b, r in books.items():
        alone, weak = describe(r, months, rf), halve_lead(r, index)
        weak_alone = describe(weak, months, rf)
        rows.append({"book": b, "mix": "alone", **alone, "stressed": weak_alone["sharpe all"]})
        for m in MIXES:
            x = blend(months, r, gold, bills, m, keep[b])
            d, s = describe(x, months, rf), describe(blend(months, weak, dull_gold, bills, m, keep[b]), months, rf)
            rows.append({
                "book": b, "mix": m, **d, "stressed": s["sharpe all"],
                "p": metrics.sharpe_difference_p(pd.Series(x - rf, months), pd.Series(r - rf, months)),
                "halves": all(d[f"sharpe {h}"] > alone[f"sharpe {h}"] for h in HALVES),
                "beats_index_mix": d["cagr"] >= by_index[m]["cagr"], "holds_stress": s["sharpe all"] > weak_alone["sharpe all"]})
    t = pd.DataFrame(rows)
    tested = t["p"].notna()
    t.loc[tested, "q"] = bh_adjust(t.loc[tested, "p"].astype(float))
    t["passes"] = tested & (t["q"] < 0.10) & np.logical_and.reduce([t[c].eq(True) for c in ("halves", "beats_index_mix", "holds_stress")])
    return t


def shifts(on: pd.Series) -> list[pd.Series]:
    """Every circular shift of an on/off series except none at all."""
    v = on.to_numpy()
    return [pd.Series(np.roll(v, k), on.index) for k in range(1, len(v))]


def gold_share(months: list[str], books: dict[str, np.ndarray], gold: np.ndarray, rf: np.ndarray, bills: np.ndarray, keep: dict[str, float | None]) -> pd.DataFrame:
    """The RISK mix again with gold's lead over the T-bill whole, halved and gone. Descriptive."""
    rows = []
    for b, r in books.items():
        share = [risk_weights(r, gold, t)[1] for t, m in enumerate(months) if t == 0 or m.endswith("-01")]
        row = {"stocks in": b, "average gold share": float(np.mean(share)), "gold share now": risk_weights(r, gold, len(months))[1]}
        for part, label in ((1.0, "gold's whole lead"), (0.5, "half"), (0.0, "none")):
            d = describe(blend(months, r, gold - (1 - part) * (gold - rf).mean(), bills, "RISK", keep[b]), months, rf)
            row[label] = f"{100 * d['cagr']:.1f}% / {d['sharpe all']:.2f} / {100 * d['worst_fall']:.0f}%"
        rows.append(row)
    return pd.DataFrame(rows)
