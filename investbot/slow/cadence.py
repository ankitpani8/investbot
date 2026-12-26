"""
Weekly against monthly decisions, and what a paper run of a given length can show (docs/research/PREREG_cadence.md, parts A and D).

Pure: the week-end frame, sessions and T-bill in, tables out. Both sides of a comparison run on the same weekly grid.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investbot.evaluation.performance import stationary_bootstrap_indices
from investbot.evaluation.stats import bh_adjust
from investbot.slow import mix, overlays, portfolio, signals, study
from investbot.slow.settings import S

FIRST = "2003-06-01"  # week-ends before the start only feed the averages
WEEKS, TREND_WEEKS, BLOCK, DRAWS = 52, 43, 26, 5000
WINDOWS = (3, 6, 12, 24, 36, 60)
DAYS = tuple(range(-2, 20, 2))  # sessions after the month-end


class Grid:
    """One market sampled at every week-end, with the monthly decisions as a subset of the same dates."""

    def __init__(self, weeks: pd.DataFrame, sessions: pd.DatetimeIndex, iima: pd.DataFrame, fmv: pd.Series):
        self.market = portfolio.Market.from_months(weeks, sessions)
        self.market.fmv = fmv.reindex(self.market.roots).to_numpy(float)
        self.ends = self.market.ends
        self.universe = signals.add_signals(weeks[signals.in_universe(weeks, signals.FLOORS["LIQ"])])
        month = self.ends.to_period("M")
        self.month_last = self.ends[np.r_[month[1:] != month[:-1], True]]
        rf = pd.Series([(iima["RF"] / 100).get(f"{m:%Y-%m}", np.nan) for m in self.ends], self.ends).ffill().bfill()
        self.rf = (1 + rf) ** (12 / WEEKS) - 1
        self.cash = (self.rf * (1 - S["assumptions"]["cash_tax"])).to_dict()
        self.weekly_trend = self._trend(weeks, self.universe, self.ends, TREND_WEEKS)
        on = weeks["m"].isin(self.month_last)
        self.monthly_trend = self._trend(weeks[on], self.universe[self.universe["m"].isin(self.month_last)], self.month_last, overlays.TREND_MONTHS)

    @staticmethod
    def _trend(frame: pd.DataFrame, universe: pd.DataFrame, ends: pd.DatetimeIndex, window: int) -> dict:
        on = overlays.trend_on(overlays.market_monthly(frame, overlays.month_weights(universe, ends)), window)
        return {m: float(on.get(m, True)) for m in ends}

    def ranks(self, signal: str, when: pd.DatetimeIndex | None = None) -> dict:
        u = self.universe[self.universe["m"] >= pd.Timestamp(study.START)]
        return signals.rank_lists(u if when is None else u[u["m"].isin(when)], signal, self.market.roots)

    def run(self, ranks: dict, start: str = study.START, end: str | None = None, **rules) -> portfolio.Run:
        return portfolio.simulate(self.market, ranks, start, end, cash_rate=self.cash, **rules)


def carry(ranks: dict, ends: pd.DatetimeIndex) -> dict:
    """The latest list known at every date (a date before the first list gets none)."""
    out, last = {}, None
    for m in ends:
        last = ranks.get(m, last)
        if last is not None:
            out[m] = last
    return out


def plans(grid: Grid) -> dict[str, tuple[tuple[dict, dict], tuple[dict, dict]]]:
    """Per test: (ranks, rules) decided weekly, and of the monthly reference."""
    monthly = {s: grid.ranks(s, grid.month_last) for s in ("COMBO", "MOMVOL")}
    slow, fast = {"exposure": grid.monthly_trend}, {"exposure": grid.weekly_trend}
    every = grid.ranks("MOMVOL")
    return {
        "COMBO": ((grid.ranks("COMBO"), {}), (monthly["COMBO"], {})),
        "MOMVOL": ((every, {}), (monthly["MOMVOL"], {})),
        "MOMTREND": ((every, fast), (monthly["MOMVOL"], slow)),
        "MOMTREND-X": ((carry(monthly["MOMVOL"], grid.ends), fast), (monthly["MOMVOL"], slow)),
    }


def describe(run: portfolio.Run, rf: pd.Series) -> dict:
    r = run.nav.pct_change().dropna()
    x = r - rf.reindex(r.index)
    return {"cagr": run.cagr, "sharpe": float(x.mean() / x.std() * WEEKS**0.5), "worst_fall": study.drawdown(run.nav),
            "turnover": run.turnover, "costs": run.costs / run.nav.mean() / (len(r) / WEEKS), "tax": run.tax / run.nav.mean() / (len(r) / WEEKS)}


def lead_p(a: pd.Series, b: pd.Series, seed: int = study.SEED) -> float:
    """One-sided p of "a does not earn more a week than b"."""
    d = (a.pct_change() - b.pct_change()).dropna().to_numpy()
    idx = stationary_bootstrap_indices(len(d), BLOCK, DRAWS, np.random.default_rng(seed))
    boot = np.array([(d - d.mean())[i].mean() for i in idx])
    return float((1 + (boot >= d.mean()).sum()) / (1 + DRAWS))


def run_tests(grid: Grid) -> pd.DataFrame:
    rows = []
    for name, sides in plans(grid).items():
        runs = {}
        for side, (ranks, rules) in zip(("weekly", "monthly"), sides):
            full = grid.run(ranks, **rules)
            early, late = grid.run(ranks, end=study.SPLIT, **rules), grid.run(ranks, study.SPLIT, **rules)
            runs[side] = full
            rows.append({"book": name, "decides": side, **describe(full, grid.rf), "early": early.cagr, "late": late.cagr})
        rows[-2]["p"] = lead_p(runs["weekly"].nav, runs["monthly"].nav)
        rows[-2]["ahead"] = all(rows[-2][k] > rows[-1][k] for k in ("cagr", "early", "late"))
    t = pd.DataFrame(rows)
    tested = t["p"].notna()
    t.loc[tested, "q"] = bh_adjust(t.loc[tested, "p"].astype(float))
    t["passes"] = tested & t["ahead"].eq(True) & (t["q"] < 0.10)
    return t


def timing_luck(grid: Grid) -> pd.DataFrame:
    """The same rule every 4th week, from four different starting weeks."""
    ends, rows = grid.ends[grid.ends >= pd.Timestamp(study.START)], []
    for signal in ("COMBO", "MOMVOL"):
        for k in range(4):
            rows.append({"book": signal, "start week": k, **describe(grid.run(grid.ranks(signal, ends[k::4])), grid.rf)})
    return pd.DataFrame(rows)


def day_dates(sessions: pd.DatetimeIndex, month_ends: pd.DatetimeIndex, shift: int) -> pd.DatetimeIndex:
    """The session ``shift`` sessions after each month-end (negative: before it)."""
    at = sessions.get_indexer(month_ends) + shift
    return sessions[at[(at >= 0) & (at < len(sessions))]]


def one_day(frame: pd.DataFrame, decide: pd.DatetimeIndex, month_ends: pd.DatetimeIndex, sessions: pd.DatetimeIndex, rates: pd.Series,
            fmv: pd.Series) -> dict[str, portfolio.Run]:
    """The three books when they decide on ``decide`` only. ``frame`` holds those dates and the month-ends, where the books are valued."""
    market = portfolio.Market.from_months(frame, sessions)
    market.fmv = fmv.reindex(market.roots).to_numpy(float)
    on_day = frame[frame["m"].isin(decide)]
    universe = signals.add_signals(on_day[signals.in_universe(on_day, signals.FLOORS["LIQ"])])
    trend = overlays.trend_on(overlays.market_monthly(on_day, overlays.month_weights(universe, decide)))
    exposure = {m: float(trend.get(m, True)) for m in decide}
    gap = np.r_[0, np.diff(market.ends).astype("timedelta64[D]").astype(float)] * 12 / 365.25
    cash = dict(zip(market.ends, rates.reindex(market.ends, method="bfill").ffill().to_numpy() * gap * (1 - S["assumptions"]["cash_tax"])))
    late = universe[universe["m"] >= pd.Timestamp(study.START)]
    ranks = {b: signals.rank_lists(late, b, market.roots) for b in ("COMBO", "MOMVOL")}
    run = lambda b, **rules: portfolio.simulate(market, ranks[b], study.START, cash_rate=cash, **rules)  # noqa: E731
    out = {"COMBO": run("COMBO"), "MOMVOL": run("MOMVOL"), "MOMTREND": run("MOMVOL", exposure=exposure)}
    for r in out.values():
        r.nav = r.nav[r.nav.index.isin(month_ends)]
    return out


def decision_days(runs: dict[int, dict[str, portfolio.Run]], months: list[str], gold: np.ndarray, rf: np.ndarray, bills: np.ndarray) -> pd.DataFrame:
    """Each book per decision day, the momentum book with gold by volatility, and the money split evenly over the days."""
    rows = []
    for b in ("COMBO", "MOMVOL", "MOMTREND"):
        navs = pd.DataFrame({k: r[b].nav / r[b].nav.iloc[0] for k, r in runs.items()})
        for k in navs:
            r = study.monthly(navs[k]).to_numpy()
            rows.append({"book": b, "day": k, **mix.describe(r, months, rf)})
            if b == "MOMTREND":
                keep = runs[k][b].final / runs[k][b].nav.iloc[-1]
                rows.append({"book": "MOMTREND + gold by volatility", "day": k, **mix.describe(mix.blend(months, r, gold, bills, "RISK", keep), months, rf)})
        rows.append({"book": b, "day": "spread", **mix.describe(study.monthly(navs.mean(axis=1)).to_numpy(), months, rf)})
    return pd.DataFrame(rows)


def paper_length(book: np.ndarray, index: np.ndarray, windows=WINDOWS) -> pd.DataFrame:
    """Monthly returns in. How often the book trailed, and how often it would have looked ahead with its mean lead removed."""
    none = book - (book - index).mean()
    rows = []
    for n in windows:
        grow = lambda r: np.array([np.prod(1 + r[i:i + n]) for i in range(len(r) - n + 1)])  # noqa: E731
        base = grow(index)
        rows.append({"months": n, "good book trailed": float((grow(book) < base).mean()), "useless book looked ahead": float((grow(none) > base).mean())})
    return pd.DataFrame(rows)
