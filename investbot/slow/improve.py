"""
Leaks, number of companies and improvement rules (docs/research/PREREG_improve.md). Pure: frames in, monthly returns out.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from investbot.evaluation.stats import bh_adjust
from investbot.slow import extra, metrics, mix, overlays, portfolio, signals, study
from investbot.slow.settings import S

DAYS = (0, 4, 8, 12, 16)
SIZES = (10, 15, 20, 25, 30, 45, 60, 100)
BASES = ("COMBO", "MOMVOL")
RULES = ("PATIENT", "TAXDATE", "TOP5PCT", "SMALLER", "PAYERS", "RESULTS", "DELIVERY")
SPLIT, SMALL_FLOOR = "2015-12", 1e7
WINDOW = {"PAYERS": ("2010-01", "2018-06"), "RESULTS": ("2018-09", "2022-10"), "DELIVERY": ("2020-11", "2023-11")}  # first month, last of the early half
WEIGHT = 1 / 3
AVOID_DAYS = 183
LITE = ("REVERSAL", "YIELD", "SEASON")  # PREREG_value_lite.md
WINDOW["YIELD"] = WINDOW["PAYERS"]


@dataclass
class Extra:
    dividends: pd.DataFrame  # root, d, amount per adjusted share
    results: pd.DataFrame  # root, filed, ready, value
    delivery: pd.DataFrame  # root, m, x at every decision day
    deals: pd.DataFrame | None = None  # root, m, x likewise (PREREG_big_money.md)
    unknown: pd.DataFrame | None = None  # root, d: big one-way trades by parties that aren't known investors (PREREG_avoid_unknown.md)


@dataclass
class Day:
    """One decision day of the month: everything its runs share."""

    decide: pd.DatetimeIndex
    month_ends: pd.DatetimeIndex
    market: portfolio.Market
    frame: pd.DataFrame
    trend: dict
    cash: dict
    extra: Extra
    universes: dict = field(default_factory=dict)

    @classmethod
    def build(cls, frame, decide, month_ends, sessions, rates, fmv, more: Extra) -> Day:
        market = portfolio.Market.from_months(frame, sessions)
        market.fmv = fmv.reindex(market.roots).to_numpy(float)
        on_day = frame[frame["m"].isin(decide)]
        liquid = on_day[signals.in_universe(on_day, signals.FLOORS["LIQ"])]
        on = overlays.trend_on(overlays.market_monthly(on_day, overlays.month_weights(liquid, decide)))
        gap = np.r_[0, np.diff(market.ends).astype("timedelta64[D]").astype(float)] * 12 / 365.25
        cash = rates.reindex(market.ends, method="bfill").ffill().to_numpy() * gap * (1 - S["assumptions"]["cash_tax"])
        return cls(decide, month_ends, market, on_day, {m: float(on.get(m, True)) for m in decide}, dict(zip(market.ends, cash)), more)

    def universe(self, floor: float, payers: bool = False) -> pd.DataFrame:
        if (floor, payers) not in self.universes:
            u = self.frame[signals.in_universe(self.frame, floor)]
            if payers:
                paid = extra.as_of(self.extra.dividends, self.decide, "d", None, extra.PAYER_DAYS)
                u = u.merge(paid[["root", "m"]], on=["root", "m"])
            self.universes[floor, payers] = signals.add_signals(u)
        return self.universes[floor, payers]

    def ranks(self, base: str, rules: tuple = ()) -> dict:
        u = self.universe(SMALL_FLOOR if "SMALLER" in rules else signals.FLOORS["LIQ"], "PAYERS" in rules)
        if "AVOID" in rules:
            seen = extra.as_of(self.extra.unknown, self.decide, "d", None, AVOID_DAYS)[["root", "m"]]
            u = u.merge(seen, on=["root", "m"], how="left", indicator="_seen")
            u = u[u["_seen"] == "left_only"].drop(columns="_seen")
        for name in ("RESULTS", "DELIVERY", "DEALS", *LITE):
            if name in rules:
                x = self.score(name)
                u = u.drop(columns="x", errors="ignore").merge(x, on=["root", "m"], how="left")
                by = u.groupby("m")
                u = u.assign(**{base: (1 - WEIGHT) * by[base].rank(pct=True) + WEIGHT * by["x"].rank(pct=True).fillna(0.5)})
        return signals.rank_lists(u[u["m"] >= pd.Timestamp(study.START)], base, self.market.roots)

    def score(self, name: str) -> pd.DataFrame:
        """(root, m, x): higher is better, known by the decision day."""
        if name == "DELIVERY":
            return self.extra.delivery
        if name == "DEALS":
            return self.extra.deals
        if name == "RESULTS":
            return extra.as_of(self.extra.results, self.decide, "ready", "value", extra.FRESH, "filed")
        if name == "YIELD":
            return extra.yearly_yield(self.extra.dividends, self.frame[["root", "m", "c"]])
        close = self.frame.pivot(index="m", columns="root", values="c")
        x = extra.long_reversal(close) if name == "REVERSAL" else extra.same_month(close)
        return x.stack().rename("x").reset_index()[["root", "m", "x"]]

    def run(self, base: str, rules: tuple = (), start: str = study.START, names: int = portfolio.N_NAMES, move_to_cash: bool = False,
            dividends: bool = False, **options) -> portfolio.Run:
        ranks = self.ranks(base, rules)
        if "PATIENT" in rules:
            options["keep_rank"] = 90
        if "TAXDATE" in rules:
            options["tax_aware"] = True
        if "TOP5PCT" in rules:
            options["count_keep"] = 3 if "PATIENT" in rules else 2
            options["count"] = {m: int(np.clip(round(0.05 * len(r)), 15, 60)) for m, r in ranks.items()}
        if move_to_cash:
            options["exposure"] = self.trend
        if dividends:
            options["income"] = extra.income_grid(self.extra.dividends, self.market.ends, self.market.roots, options.get("tax", True))
        options.setdefault("keep_rank", 2 * names)
        start = self.month_ends[self.month_ends <= pd.Timestamp(start)][-1]
        run = portfolio.simulate(self.market, ranks, start, cash_rate=self.cash, n_names=names, **options)
        run.nav = run.nav[run.nav.index.isin(self.month_ends)]
        return run


def first_day(rule: str) -> str:
    """The month-end before the rule's first month: both sides of a comparison start with cash there."""
    if rule not in WINDOW:
        return study.START
    return str((pd.Period(WINDOW[rule][0]) - 1).to_timestamp(how="end").date())


def jobs() -> list[tuple[str, dict]]:
    """Every run as (key, options). One key per decision day later becomes one averaged monthly series."""
    out = []
    for b in BASES:
        out += [(f"{b}|base", dict(base=b)), (f"{b}|cash", dict(base=b, move_to_cash=True))]
        out += [(f"{b}|leak {k}", dict(base=b, **o)) for k, o in {
            "no slippage": dict(slip_multiple=0.0), "no charges": dict(charges=False), "no tax": dict(tax=False),
            "none of them": dict(slip_multiple=0.0, charges=False, tax=False), "dividends": dict(dividends=True),
            "no tax, dividends": dict(tax=False, dividends=True)}.items()]
        out += [(f"{b}|{n} names", dict(base=b, names=n)) for n in SIZES if n != portfolio.N_NAMES]
        for r in RULES:
            out.append((f"{b}|{r}", dict(base=b, rules=(r,), start=first_day(r))))
            if r in WINDOW:
                out.append((f"{b}|base for {r}", dict(base=b, start=first_day(r))))
    out += [("MOMVOL|cash no tax", dict(base="MOMVOL", move_to_cash=True, tax=False)),
            ("MOMVOL|cash no tax, dividends", dict(base="MOMVOL", move_to_cash=True, tax=False, dividends=True))]
    return out


def lite_jobs() -> list[tuple[str, dict]]:
    out = []
    for b in BASES:
        out += [(f"{b}|base", dict(base=b)), (f"{b}|base for YIELD", dict(base=b, start=first_day("YIELD"))),
                (f"{b}|base for YIELD, dividends", dict(base=b, start=first_day("YIELD"), dividends=True)),
                (f"{b}|YIELD, dividends", dict(base=b, rules=("YIELD",), start=first_day("YIELD"), dividends=True))]
        out += [(f"{b}|{r}", dict(base=b, rules=(r,), start=first_day(r))) for r in LITE]
    return out


def lite_tests(returns: dict[str, pd.Series], rf: pd.Series) -> pd.DataFrame:
    t = pd.DataFrame([{"base": b, "rule": r, **compare(r, returns[f"{b}|{r}"], returns[f"{b}|base for {r}" if r in WINDOW else f"{b}|base"], rf)}
                      for b in BASES for r in LITE])
    t["q"] = bh_adjust(t["p"].astype(float))
    return t.assign(passes=t["better"] & (t["q"] < 0.10))


def summary(run: portfolio.Run) -> dict:
    return {"cagr": run.cagr, "worst_fall": study.drawdown(run.nav), "turnover": run.turnover, "names": float(np.mean([len(x) for x in run.holdings.values()]))}


def average(series: dict[int, pd.Series]) -> pd.Series:
    """Mean of the decision days' monthly returns."""
    return pd.DataFrame(series).mean(axis=1)


def part(x: pd.Series, rf: pd.Series, first: str | None = None, last: str | None = None) -> dict:
    x = x.loc[first:last]
    return {"cagr": float(np.prod(1 + x) ** (12 / len(x)) - 1), "sharpe": float(metrics.sharpe((x - rf.reindex(x.index)).to_numpy()))}


def compare(rule: str, new: pd.Series, base: pd.Series, rf: pd.Series) -> dict:
    """The registered test on two averaged monthly series (after costs and yearly tax)."""
    split = WINDOW.get(rule, (None, SPLIT))[1]
    after = str(pd.Period(split) + 1)
    spans = {"whole": (None, None), "early": (None, split), "late": (after, None)}
    out = {}
    for k, (a, b) in spans.items():
        n, o = part(new, rf, a, b), part(base, rf, a, b)
        out.update({f"return {k}": n["cagr"], f"base return {k}": o["cagr"], f"sharpe {k}": n["sharpe"], f"base sharpe {k}": o["sharpe"]})
    out["p"] = metrics.sharpe_difference_p(new - rf.reindex(new.index), base - rf.reindex(base.index))
    out["better"] = all(out[f"{m} {k}"] > out[f"base {m} {k}"] for m in ("return", "sharpe") for k in spans)
    return out


def tests(returns: dict[str, pd.Series], rf: pd.Series) -> pd.DataFrame:
    rows = [{"base": b, "rule": r, **compare(r, returns[f"{b}|{r}"], returns[f"{b}|base for {r}" if r in WINDOW else f"{b}|base"], rf)}
            for b in BASES for r in RULES]
    a, b = returns["COMBO|base"], returns["MOMVOL|cash"]
    level = 0.5 * (1 + a).cumprod() + 0.5 * (1 + b).cumprod()
    returns["COMBO|BLEND"] = level / level.shift(fill_value=1.0) - 1
    rows.append({"base": "COMBO", "rule": "BLEND", **compare("BLEND", returns["COMBO|BLEND"], a, rf)})
    t = pd.DataFrame(rows)
    t["q"] = bh_adjust(t["p"].astype(float))
    t["passes"] = t["better"] & (t["q"] < 0.10)
    return t


def qualified(t: pd.DataFrame) -> tuple:
    """Rules for the one combination: better on COMBO in the early half, whole-window rules and PAYERS only."""
    x = t[(t["base"] == "COMBO") & t["rule"].isin([r for r in RULES if r not in ("RESULTS", "DELIVERY")])]
    return tuple(x.loc[(x["return early"] > x["base return early"]) & (x["sharpe early"] > x["base sharpe early"]), "rule"])


def fall(x: pd.Series) -> float:
    return mix.describe(x.to_numpy(), [str(m) for m in x.index], np.zeros(len(x)))["worst_fall"]
