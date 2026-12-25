"""
The pre-registered slow-factor study (docs/research/PREREG_slow_factors.md) -> tables.

Pure: takes the month-end frame, the session calendar and benchmark levels; no file or network access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investbot.evaluation.performance import stationary_bootstrap_indices
from investbot.evaluation.stats import bh_adjust
from investbot.slow import portfolio, signals

START, SPLIT = "2004-12-31", "2015-12-31"
SEED, DRAWS, BLOCK, N_RANDOM = 20261225, 5000, 6, 200
RANDOM_PERSISTENCE = 0.9  # month-to-month autocorrelation of the random scores: turnover near the momentum rules


def bootstrap_p(excess: np.ndarray, seed: int = SEED) -> float:
    """One-sided p-value of mean(excess) <= 0 under a centred stationary block bootstrap."""
    x = np.asarray(excess, float)
    x = x[np.isfinite(x)]
    idx = stationary_bootstrap_indices(len(x), BLOCK, DRAWS, np.random.default_rng(seed))
    boot = (x - x.mean())[idx].mean(axis=1)
    return float((1 + (boot >= x.mean()).sum()) / (1 + DRAWS))


def drawdown(nav: pd.Series) -> float:
    return float((nav / nav.cummax() - 1).min())


def monthly(level: pd.Series) -> pd.Series:
    """Simple monthly returns keyed by calendar month, so series with different month-end days line up."""
    r = level.pct_change()
    r.index = r.index.to_period("M")
    return r.iloc[1:]


def random_ranks(universe: pd.DataFrame, roots: np.ndarray, seed: int) -> dict:
    """Persistent random scores (AR(1) per company) through the same universe filter."""
    rng = np.random.default_rng(seed)
    out, score = {}, rng.standard_normal(len(roots))
    for m, g in universe.groupby("m"):
        score = RANDOM_PERSISTENCE * score + np.sqrt(1 - RANDOM_PERSISTENCE**2) * rng.standard_normal(len(roots))
        col = np.searchsorted(roots, g["root"].to_numpy(str))
        out[m] = col[np.argsort(-score[col])]
    return out


def evaluate(name: str, market: portfolio.Market, ranks: dict, benchmark: pd.Series) -> dict:
    """One strategy: after-tax CAGR (full and halves), the pre-tax monthly excess and its bootstrap p."""
    full = portfolio.simulate(market, ranks, START)
    early = portfolio.simulate(market, ranks, START, SPLIT)
    late = portfolio.simulate(market, ranks, SPLIT)
    pre = portfolio.simulate(market, ranks, START, tax=False)
    r, b = monthly(pre.nav).align(monthly(benchmark), join="inner")
    ex = r - b
    return {
        "strategy": name, "cagr_after_tax": full.cagr, "cagr_2005_15": early.cagr, "cagr_2016_26": late.cagr,
        "cagr_before_tax": pre.cagr, "max_drawdown": drawdown(pre.nav), "turnover": pre.turnover,
        "vol": float(r.std() * 12**0.5), "excess_per_year": float(ex.mean() * 12),
        "info_ratio": float(ex.mean() / ex.std() * 12**0.5), "p": bootstrap_p(ex.to_numpy()), "months": len(ex),
        "final": full.final, "tax_paid": full.tax, "costs": full.costs,
    }


def benchmark_row(name: str, level: pd.Series) -> dict:
    level = level.dropna()
    cut = pd.Timestamp(SPLIT) + pd.Timedelta(days=3)
    halves = [level[level.index <= cut], level[level.index >= pd.Timestamp(SPLIT) - pd.Timedelta(days=3)]]
    early, late = (portfolio.index_buy_and_hold(x)[1] if len(x) > 24 else np.nan for x in halves)
    return {
        "strategy": name, "cagr_after_tax": portfolio.index_buy_and_hold(level)[1], "cagr_2005_15": early,
        "cagr_2016_26": late, "cagr_before_tax": portfolio.index_buy_and_hold(level, tax=False)[1],
        "max_drawdown": drawdown(level), "vol": float(monthly(level).std() * 12**0.5),
        "from": level.index[0].date().isoformat(),
    }


def run_study(months: pd.DataFrame, sessions: pd.DatetimeIndex, benchmark: pd.Series, n_random: int = N_RANDOM) -> dict:
    """{'tests', 'random', 'universe'}; ``benchmark``: month-end level of the full-window index."""
    market = portfolio.Market.from_months(months, sessions)
    months = months[months["m"] >= pd.Timestamp(START)]
    base = benchmark_row("index", benchmark)
    rows, randoms, sizes = [], {}, {}
    for uni, floor in signals.FLOORS.items():
        u = signals.add_signals(months[signals.in_universe(months, floor)])
        sizes[uni] = u.groupby(u["m"].dt.year)["root"].nunique()
        runs = [portfolio.simulate(market, random_ranks(u, market.roots, SEED + i), START) for i in range(n_random)]
        randoms[uni] = pd.DataFrame({"cagr": [r.cagr for r in runs], "turnover": [r.turnover for r in runs]})
        for s in signals.SIGNALS:
            row = evaluate(s, market, signals.rank_lists(u, s, market.roots), benchmark)
            row["beats_random"] = float((randoms[uni]["cagr"] < row["cagr_after_tax"]).mean())
            rows.append({"universe": uni, **row})
    t = pd.DataFrame(rows)
    t["q"] = bh_adjust(t["p"])
    t["passes"] = (
        (t["cagr_after_tax"] > base["cagr_after_tax"]) & (t["cagr_2005_15"] > base["cagr_2005_15"])
        & (t["cagr_2016_26"] > base["cagr_2016_26"]) & (t["q"] < 0.10) & (t["beats_random"] >= 0.95)
    )
    return {"tests": t, "random": randoms, "universe": pd.DataFrame(sizes), "index": base}


def stress(market: portfolio.Market, ranks: dict, start: str = START) -> pd.Series:
    """After-tax CAGR of one rule under harsher assumptions (descriptive, not part of the tests)."""
    late = {market.ends[i + 1]: ranks[market.ends[i]] for i in range(len(market.ends) - 1) if market.ends[i] in ranks}
    run = lambda r=ranks, **kw: portfolio.simulate(market, r, start, **kw).cagr  # noqa: E731
    gains = portfolio.simulate(market, ranks, start, tax=False).realised
    best = {x.asset_id for x in sorted(gains, key=lambda x: -(x.sale_value / x.cost_basis))[:20]}
    without = {m: np.array([c for c in v if c not in best], dtype=int) for m, v in ranks.items()}
    return pd.Series({
        "as registered": run(), "no fills at circuit limits": run(respect_circuits=True),
        "slippage doubled": run(slip_multiple=2.0, respect_circuits=True), "delisted collapses worth zero": run(haircut=1.0),
        "signal one month late": run(late), "rebalanced quarterly": run(every=3), "capital Rs 1 lakh": run(capital=1e5),
        "capital Rs 1 crore": run(capital=1e7), "15 names": run(n_names=15, keep_rank=30),
        "50 names": run(n_names=50, keep_rank=100), "without the 20 best trades' companies": run(without),
    })


def external_check(months: pd.DataFrame, iima: pd.DataFrame, start: str = START) -> pd.DataFrame:
    """Our winner-minus-loser and market series against the IIMA library (percent a month): correlations and means.

    Same recipe as theirs as far as prices allow: 12-1 momentum, top against bottom 30%, averaged over a large and a
    small half. We have no share counts, so traded value stands in for market capitalisation, and the means differ.
    """
    ends = np.sort(months["m"].unique())
    d = months[["root", "m", "c", "mom_12_1", "tv_126", "traded", "age", "raw"]]
    later = d[["root", "m", "c"]].rename(columns={"m": "m2", "c": "c2"})
    d = d.assign(m2=d["m"].map(dict(zip(ends[:-1], ends[1:])))).merge(later, on=["root", "m2"])
    d["r"] = d["c2"] / d["c"] - 1
    ok = (d["age"] >= 253) & (d["traded"] > 0.6) & (d["raw"] >= 1) & (d["tv_126"] > 0) & (d["m"] >= pd.Timestamp(start))
    rows = {}
    for m, g in d[ok].groupby("m2"):
        large, (lo, hi) = g["tv_126"] >= g["tv_126"].quantile(0.9), g["mom_12_1"].quantile([0.3, 0.7])
        wml = 0.0
        for half in (g[large], g[~large]):
            win, lose = half[half["mom_12_1"] >= hi], half[half["mom_12_1"] <= lo]
            wml += 0.5 * (np.average(win["r"], weights=win["tv_126"] ** 0.5) - np.average(lose["r"], weights=lose["tv_126"] ** 0.5))
        rows[f"{m:%Y-%m}"] = {"wml": 100 * wml, "market": 100 * np.average(g["r"], weights=g["tv_126"])}
    j = pd.DataFrame(rows).T.join(iima, how="inner")
    theirs = {"wml": j["WML"], "market": j["MF"] + j["RF"]}
    year = lambda x: ((1 + x / 100).prod() ** (12 / len(x)) - 1)  # noqa: E731
    return pd.DataFrame([
        {"series": k, "months": len(j), "correlation": j[k].corr(v), "ours": year(j[k]), "IIMA": year(v)} for k, v in theirs.items()])
