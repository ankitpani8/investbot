"""
The risk-rule study (docs/research/PREREG_risk_rules.md), the descriptive settings grid and ``slow try``.

Takes prepared frames and series; no file or network access.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investbot.evaluation.stats import bh_adjust
from investbot.slow import metrics, overlays, portfolio, signals, study
from investbot.slow.settings import S

BASES = ("MOMVOL", "COMBO")
IDEAS = ("TREND", "BUYSTOP", "VOLTGT", "ABSMOM", "INVVOL", "RESMOM")
WINDOWS = {"all": (study.START, None), "2005–15": (study.START, study.SPLIT), "2016–26": (study.SPLIT, None)}


class Context:
    """Everything the runs share: the market matrices, the investable universe and the T-bill."""

    def __init__(self, months: pd.DataFrame, sessions: pd.DatetimeIndex, iima: pd.DataFrame):
        self.months, self.sessions = months, sessions
        self.market = portfolio.Market.from_months(months, sessions)
        self.universe = signals.add_signals(months[signals.in_universe(months, signals.FLOORS["LIQ"])])
        self.rates = metrics.monthly_rates(iima, self.market.ends)
        keep = 1 - S["assumptions"]["cash_tax"]
        self.cash_rate = {m: float(r) * keep for m, r in self.rates.items()}

    def ranks(self, signal: str, u: pd.DataFrame | None = None) -> dict:
        u = self.universe if u is None else u
        return signals.rank_lists(u[u["m"] >= pd.Timestamp(study.START)], signal, self.market.roots)

    def run(self, ranks: dict, window: str = "all", **rules) -> tuple[portfolio.Run, dict]:
        start, end = WINDOWS[window]
        run = portfolio.simulate(self.market, ranks, start, end, cash_rate=self.cash_rate, **rules)
        return run, metrics.measures(run, self.rates, S["assumptions"]["inflation"])


def variants(ctx: Context, daily: pd.Series, weights: pd.DataFrame) -> dict:
    """(base, idea) -> (ranks, extra rules for the simulator)."""
    market = overlays.market_monthly(ctx.months, weights)
    on = overlays.trend_on(market)
    u = ctx.universe.assign(RESMOM=overlays.residual_momentum(ctx.months, market).reindex(ctx.universe.index))
    by, w = u.groupby("m"), S["signals"]["combo_momvol_weight"]
    u["RESCOMBO"] = w * by["RESMOM"].rank(pct=True) + (1 - w) * by["LOWVOL"].rank(pct=True)
    ends, names = ctx.market.ends, portfolio.N_NAMES
    trend = {m: 1.0 if on.get(m, True) else 0.0 for m in ends}
    stop = {m for m in ends if not on.get(m, True)}
    scaled = overlays.volatility_exposure(daily, ends, names)
    inverse = {}
    for m, g in ctx.universe.groupby("m"):
        row = np.zeros(len(ctx.market.roots))
        row[np.searchsorted(ctx.market.roots, g["root"].to_numpy(str))] = 1 / g["vol_252"].to_numpy()
        inverse[m] = row
    out = {}
    for base in BASES:
        plain = ctx.ranks(base)
        out[base, "TREND"] = plain, {"exposure": trend}
        out[base, "BUYSTOP"] = plain, {"no_buy": stop}
        out[base, "VOLTGT"] = plain, {"exposure": scaled}
        out[base, "ABSMOM"] = ctx.ranks(base, ctx.universe[ctx.universe["mom_12_1"] > 0]), {"fill_slots": True}
        out[base, "INVVOL"] = plain, {"weights": inverse}
        out[base, "RESMOM"] = ctx.ranks("RESMOM" if base == "MOMVOL" else "RESCOMBO", u), {}
    return out


def run_tests(ctx: Context, daily: pd.Series, weights: pd.DataFrame, benchmark: pd.Series) -> pd.DataFrame:
    index_cagr = portfolio.index_buy_and_hold(benchmark)[1]
    base = {b: {w: ctx.run(ctx.ranks(b), w) for w in WINDOWS} for b in BASES}
    rows = [{"base": b, "idea": "(base)", **base[b]["all"][1], **{f"sharpe {w}": base[b][w][1]["sharpe"] for w in WINDOWS}}
            for b in BASES]
    for (b, idea), (ranks, rules) in variants(ctx, daily, weights).items():
        runs = {w: ctx.run(ranks, w, **rules) for w in WINDOWS}
        p = metrics.sharpe_difference_p(metrics.excess(runs["all"][0].nav, ctx.rates),
                                        metrics.excess(base[b]["all"][0].nav, ctx.rates))
        rows.append({"base": b, "idea": idea, **runs["all"][1], **{f"sharpe {w}": runs[w][1]["sharpe"] for w in WINDOWS},
                     "turnover": runs["all"][0].turnover, "p": p})
    t = pd.DataFrame(rows)
    tested = t["idea"] != "(base)"
    t.loc[tested, "q"] = bh_adjust(t.loc[tested, "p"].astype(float))
    of_base = {w: t.loc[~tested].set_index("base")[f"sharpe {w}"] for w in WINDOWS}
    higher = np.logical_and.reduce([t[f"sharpe {w}"] > t["base"].map(of_base[w]) for w in WINDOWS])
    t["passes"] = tested & higher & (t["q"] < 0.10) & (t["cagr"] >= index_cagr)
    t["base_cagr"] = t["base"].map(t.loc[~tested].set_index("base")["cagr"])
    t.attrs["index_cagr"] = index_cagr
    return t


def sensitivity(ctx: Context, alternatives: pd.DataFrame) -> pd.DataFrame:
    """One setting changed at a time. Descriptive: nothing is chosen from it."""
    n = portfolio.N_NAMES
    ym = ctx.universe["m"].dt.strftime("%Y-%m")
    wide = ctx.universe.assign(ym=ym).merge(alternatives, on=["root", "ym"], how="left")
    w = S["signals"]["combo_momvol_weight"]

    def rescored(mom: str, vol: str) -> pd.DataFrame:
        u = wide.assign(MOMVOL=wide[mom] / wide[vol].where(wide[vol] > 0), LOWVOL=-wide[vol])
        by = u.groupby("m")
        return u.assign(COMBO=w * by["MOMVOL"].rank(pct=True) + (1 - w) * by["LOWVOL"].rank(pct=True))

    def floor(value: float) -> pd.DataFrame:
        return signals.add_signals(ctx.months[signals.in_universe(ctx.months, value)])

    cases = [("as registered", None, {})]
    cases += [(f"{k} names", None, {"n_names": k, "keep_rank": 2 * k}) for k in (15, 20, 50)]
    cases += [(f"kept to rank {int(x * n)}", None, {"keep_rank": int(x * n)}) for x in (1.5, 3)]
    cases += [("momentum over 6 months", rescored("mom_6_1", "vol_252"), {}),
              ("momentum over 9 months", rescored("mom_9_1", "vol_252"), {}),
              ("newest month not skipped", rescored("mom_12_0", "vol_252"), {}),
              ("volatility over 126 days", rescored("mom_12_1", "vol_126"), {}),
              ("floor Rs 1 crore", floor(1e7), {}), ("floor Rs 25 crore", floor(25e7), {}),
              ("every 2 months", None, {"every": 2}), ("every 3 months", None, {"every": 3})]
    rows = []
    for label, u, rules in cases:
        row = {"setting": label}
        for b in BASES:
            m = ctx.run(ctx.ranks(b, u), **rules)[1]
            row |= {f"{b} return": m["cagr"], f"{b} Sharpe": m["sharpe"], f"{b} worst fall": m["worst_fall"]}
        rows.append(row)
    return pd.DataFrame(rows)
