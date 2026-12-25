"""``python main.py universe`` and ``python main.py slow study|decide|paper|kosh``."""

from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from investbot.nse.store import Store
from investbot.slow import contract, ml, paper, portfolio, report, signals, study

MARKET_PREMIUM = 4.8  # geometric mean of Rm - Rf since January 1994, percent a year (IIMA library, Sep 2026)
FUNDS = ("nifty 500", "nifty200 momentum 30", "nifty midcap150 momentum 50")


def cmd_universe(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="main.py universe", description="Build the all-NSE panel (about 3 GB of git data)")
    p.add_argument("--no-fetch", action="store_true", help="rebuild from what is already downloaded")
    Store().build(fetch=not p.parse_args(argv).no_fetch)


def _ranks(months, market, uni, signal, start=study.START):
    m = months[months["m"] >= pd.Timestamp(start)]
    u = signals.add_signals(m[signals.in_universe(m, signals.FLOORS[uni])])
    return signals.rank_lists(u, signal, market.roots)


def _lag(nav: pd.Series, benchmark: pd.Series) -> dict:
    r, b = study.monthly(nav).align(study.monthly(benchmark), join="inner")
    d = np.log1p(r) - np.log1p(b)
    under = (nav < nav.cummax()).astype(int)
    longest = int(under.groupby((under == 0).cumsum()).sum().max())
    return {f"w{n}": float((d.rolling(n).sum().dropna() < 0).mean()) for n in (12, 36)} | {"under": longest}


def _ml_table(months, market) -> pd.DataFrame:
    labelled, rows = ml.add_label(months), []
    start = f"{ml.FIRST_YEAR}-01-31"
    for uni, floor in signals.FLOORS.items():
        u = signals.add_signals(labelled[signals.in_universe(labelled, floor)].reset_index(drop=True))
        u["ML"], _ = ml.walk_forward(u)
        u = u[u["m"] >= start]
        navs = {}
        for s in ("ML", "COMBO", "MOMVOL"):
            r = signals.rank_lists(u, s, market.roots)
            after, before = portfolio.simulate(market, r, start), portfolio.simulate(market, r, start, tax=False)
            navs[s] = study.monthly(before.nav)
            ic = u[u["fwd"].notna()].groupby("m")[[s, "fwd"]].apply(lambda z: z[s].corr(z["fwd"], method="spearman"))
            rows.append({
                "universe": uni, "model": s, "after tax": report.pct(after.cagr), "before tax": report.pct(before.cagr),
                "turnover/yr": f"{before.turnover:.1f}×", "worst fall": report.pct(study.drawdown(before.nav), 0),
                "mean rank IC": f"{ic.mean():.3f}",
                "p (ML better)": "–" if s == "ML" else f"{study.bootstrap_p((navs['ML'] - navs[s]).to_numpy()):.2f}",
            })
    return pd.DataFrame(rows)


def cmd_study(args) -> None:
    store = Store()
    months, sessions = store.months(), store.sessions()
    market = portfolio.Market.from_months(months, sessions)
    ends = market.ends[market.ends >= pd.Timestamp("2004-12-01")]
    benchmark = store.market_level(ends)
    result = study.run_study(months, sessions, benchmark, args.random)
    ranks = {s: _ranks(months, market, "LIQ", s) for s in ("COMBO", "MOMVOL")}
    funds = []
    for name in FUNDS:
        level = store.index_level(name)
        level = level.reindex(ends[ends >= level.index[0]], method="ffill")
        start = f"{level.index[0]:%Y-%m-%d}"
        funds.append(study.benchmark_row(name.upper(), level) | {
            "combo": portfolio.simulate(market, ranks["COMBO"], start).cagr,
            "momvol": portfolio.simulate(market, ranks["MOMVOL"], start).cagr})
    stress = pd.DataFrame({f"{s} LIQ": study.stress(market, r) for s, r in ranks.items()})
    lag = {f"{s} LIQ": _lag(portfolio.simulate(market, r, study.START, tax=False).nav, benchmark) for s, r in ranks.items()}
    text = report.render(result, funds, stress, lag, None if args.no_ml else _ml_table(months, market),
                         study.external_check(months, store.iima()), {
        "date": date.today().isoformat(), "companies": len(market.roots),
        "first": f"{sessions[0]:%Y-%m}", "last": f"{sessions[-1]:%Y-%m-%d}"})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(f"written: {out}")


def cmd_decide(args) -> None:
    store, today = Store(), date.today()
    months = store.months()
    m = paper.last_complete_month(pd.DatetimeIndex(np.sort(months["m"].unique())), today)
    log = paper.read_log(store.decisions)
    if log and log[-1]["month_end"] == f"{m:%Y-%m-%d}":
        print(f"{m:%Y-%m-%d} is already logged; nothing to do.")
        return
    paper.append(store.decisions, paper.make_decision(months, m, today))
    hold, buy, sell = paper.target_names(paper.read_log(store.decisions))
    print(f"PAPER decision for {m:%Y-%m-%d} logged. No order is placed anywhere.")
    for title, names in (("BUY", buy), ("SELL", sell), ("HOLD AFTER", hold)):
        print(f"{title} ({len(names)}): {', '.join(names) or '-'}")


def cmd_paper(_args) -> None:
    store = Store()
    log = paper.read_log(store.decisions)
    if not log:
        print("No paper decision yet. Run `python main.py slow decide` in the first days of a month.")
        return
    market = portfolio.Market.from_months(store.months(), store.sessions())
    for s in (paper.STRATEGY, paper.SHADOW):
        run = paper.replay(log, market, s)
        print(f"{s}: {len(run.nav) - 1} month(s), Rs {run.nav.iloc[0]:,.0f} -> Rs {run.nav.iloc[-1]:,.0f} after costs")
    n = store.index_level("nifty 500").reindex(run.nav.index, method="ffill")
    print(f"NIFTY 500 (price) over the same months: {100 * (n.iloc[-1] / n.iloc[0] - 1):+.1f}%")


def cmd_kosh(args) -> None:
    store = Store()
    log = paper.read_log(store.decisions)
    status = "paper" if log else "research"
    iima = store.iima()
    total = (iima["MF"] + iima["RF"]).loc["2005-01":]
    risk_free = 100 * ((1 + iima["RF"].tail(12) / 100).prod() - 1)
    row = contract.build(
        status=status, as_of=date.today(), holdings=paper.target_names(log)[0] if log else [],
        paper_months=max(len(log) - 1, 0),
        equity=contract.equity_assumption(risk_free, MARKET_PREMIUM, total.std() * 12**0.5),
        evidence={"report": "docs/research/slow_factors_2026-12.md", "backtest_from": study.START})
    print(json.dumps(row, indent=2) if args.json else contract.to_sql(row))


def cmd_slow(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="main.py slow", description="Monthly slow-factor sleeve. Paper only.")
    sub = p.add_subparsers(dest="what", required=True)
    s = sub.add_parser("study", help="run the pre-registered study and write the report")
    s.add_argument("--out", default="docs/research/slow_factors_2026-12.md")
    s.add_argument("--random", type=int, default=study.N_RANDOM, help="number of random portfolios")
    s.add_argument("--no-ml", action="store_true")
    s.set_defaults(run=cmd_study)
    sub.add_parser("decide", help="log this month's paper decision").set_defaults(run=cmd_decide)
    sub.add_parser("paper", help="paper results so far").set_defaults(run=cmd_paper)
    k = sub.add_parser("kosh", help="print the row for Kosh's signals table")
    k.add_argument("--json", action="store_true")
    k.set_defaults(run=cmd_kosh)
    args = p.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"slow {args.what}: {exc}") from None
