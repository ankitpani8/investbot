"""``python main.py universe`` and ``python main.py slow study|decide|paper|risk|try|dynora``."""

from __future__ import annotations

import argparse
import json
import re
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from investbot.nse import audit
from investbot.nse.store import DECISIONS, Store
from investbot.slow import contract, metrics, ml, overlays, paper, portfolio, report, risk, settings, signals, study, twins

# geometric mean of Rm - Rf since January 1994 is 4.8% a year (IIMA library, Sep 2026)
MARKET_PREMIUM = settings.S["assumptions"]["market_premium"]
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


def _context(store: Store) -> risk.Context:
    return risk.Context(store.months(), store.sessions(), store.iima())


def cmd_risk(args) -> None:
    store = Store()
    ctx = _context(store)
    weights = overlays.month_weights(ctx.universe, ctx.market.ends)
    benchmark = store.market_level(ctx.market.ends[ctx.market.ends >= pd.Timestamp("2004-12-01")])
    tests = risk.run_tests(ctx, store.market_daily(weights), weights, benchmark)
    r = study.monthly(benchmark)
    index = {"cagr": tests.attrs["index_cagr"], "vol": float(r.std() * 12**0.5), "worst_fall": study.drawdown(benchmark),
             "sharpe": float(metrics.sharpe(metrics.excess(benchmark, ctx.rates).to_numpy()))}
    text = report.risk(tests, risk.sensitivity(ctx, store.alternative_signals()), index, {
        "date": date.today().isoformat(), "last": f"{ctx.sessions[-1]:%Y-%m-%d}",
        "changed": settings.differences(settings.S), "inflation": settings.S["assumptions"]["inflation"]})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


GOLD_INTL = Path(__file__).resolve().parents[1] / "config" / "asset_history" / "gold_intl_monthly.csv"
FUND_FEE = 0.003  # a year, taken from the index


def _twin_returns(store: Store, ctx: risk.Context) -> twins.Returns:
    """Monthly returns since January 2005: index, debt, gold, cash, international, and every book at every size."""
    ends = ctx.market.ends[ctx.market.ends >= pd.Timestamp("2004-12-01")]
    level = store.market_level(ends)
    weights = overlays.month_weights(ctx.universe, ctx.market.ends)
    on = overlays.trend_on(overlays.market_monthly(ctx.months, weights))
    trend = {m: 1.0 if on.get(m, True) else 0.0 for m in ctx.market.ends}
    navs, kept = [], []
    for book in twins.BOOKS:
        rules = {"exposure": trend} if book == "MOMTREND" else {}
        ranks = ctx.ranks("MOMVOL" if book == "MOMTREND" else book)
        runs = [ctx.run(ranks, capital=size, **rules)[0] for size in twins.BANDS]
        navs.append([study.monthly(r.nav).to_numpy() for r in runs])
        kept.append(np.mean([r.final / r.nav.iloc[-1] for r in runs]))
    months = [f"{m:%Y-%m}" for m in ends[1:]]
    other = pd.read_csv(GOLD_INTL, index_col="m").reindex(months)
    for name, etf in (("gold", "GOLDBEES"), ("intl", "MON100")):  # months after the shipped history
        if other[name].isna().any():
            c = store.etf_months(etf)
            r = c / c.shift() - 1
            other[name] = other[name].fillna(r.where(r.abs() < 0.3)).fillna(0.0)
    rate = ctx.rates.reindex(ends[1:]).to_numpy()
    return twins.Returns(months, study.monthly(level).to_numpy() - FUND_FEE / 12, rate, other["gold"].to_numpy(),
                         rate * (1 - settings.S["assumptions"]["cash_tax"]), other["intl"].to_numpy(), np.array(navs), np.array(kept))


def cmd_twins(args) -> None:
    store = Store()
    ret = _twin_returns(store, _context(store))
    homes, table = twins.households(args.households), twins.settings()
    half = ret.months.index("2016-01")
    spans = {"early": (0, half), "late": (half, len(ret.months))}
    scores, whole = {}, {k: twins.lump_sum(ret.with_edge(k)) for k in (0.0, 0.5, 1.0)}
    for k in (0.5, 1.0, 0.0):
        for span, (a, b) in spans.items():
            runs = [twins.live(homes, table, ret.with_edge(k), twins.paths(homes, a, b, again)) for again in (False, True)]
            scores[k, span] = twins.score(runs, table)
    text = report.twins(scores, {r: twins.choose(scores[0.5, "early"], scores[0.5, "late"], r) for r in twins.TARGETS}, whole, {
        "date": date.today().isoformat(), "last": ret.months[-1], "households": args.households, "settings": len(table)})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    pd.concat({f"{k}|{s}": t for (k, s), t in scores.items()}, names=["run"]).to_csv(store.folder / "twins.csv")
    print(text)


def cmd_try(_args) -> None:
    """Backtest the current settings and remember the result, so that tries can be compared and counted."""
    store = Store()
    ctx, changed = _context(store), settings.differences(settings.S)
    log_file = store.folder / "tries.jsonl"
    past = paper.read_log(log_file)
    now = {"settings": settings.fingerprint(settings.S, ("portfolio", "universe", "signals", "model", "costs", "assumptions")),
           "changed": changed, "data_to": f"{ctx.sessions[-1]:%Y-%m-%d}",
           "books": {s: ctx.run(ctx.ranks(s))[1] for s in risk.BASES}}
    past = [x for x in past if x["settings"] != now["settings"]] + [now]
    log_file.write_text("".join(json.dumps(x) + "\n" for x in past))
    rows = [{"settings": ", ".join(f"{k}={v}" for k, v in x["changed"].items()) or "registered", "book": s,
             "after tax": report.pct(m["cagr"]), "real": report.pct(m["real_cagr"]), "volatility": report.pct(m["vol"]),
             "Sharpe": f"{m['sharpe']:.2f}", "worst fall": report.pct(m["worst_fall"], 0), "data to": x["data_to"]}
            for x in past for s, m in x["books"].items()]
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"\n{len(past)} different settings tried. The best of many tries flatters itself: "
          "a change earns trust only on months it has not seen (the paper log).")


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _checks(store: Store, months: pd.DataFrame, log: list[dict]) -> list[str]:
    breadth = store.breadth()
    external = study.external_check(months, store.iima()) if (store.folder / "iima_market.csv").exists() else None
    held = paper.target_names(log)[0] if log else []
    priced = set(months.loc[months["m"] == months["m"].max(), "symbol"])
    return audit.hard_checks(pd.DatetimeIndex(breadth.index), breadth, external, _now().astimezone(paper.IST).date(), [x for x in held if x not in priced])


def cmd_decide(args) -> None:
    store, now = Store(), _now()
    months, log = store.months(), paper.read_log(store.decisions)
    if args.dry_run:
        m = pd.Timestamp(np.sort(months["m"].unique())[-1])
        top, eligible, gain = paper.rankings(months, m)
        print(f"DRY RUN on {m:%Y-%m-%d}: {eligible} eligible companies. Nothing is logged.")
        for s in paper.STRATEGIES:
            print(f"{s}: {', '.join(x for _, x in top[s][:portfolio.N_NAMES])}")
        print("Model leans on:", ", ".join(f"{k} {100 * v:.0f}%" for k, v in gain.nlargest(8).items()))
        for f in _checks(store, months, log):
            print("CHECK FAILED:", f)
        return
    m = paper.last_complete_month(pd.DatetimeIndex(np.sort(months["m"].unique())), now)
    if paper.is_logged(log, m):
        print(f"{m:%Y-%m} is already logged; nothing to do.")
        return
    if (now.astimezone(paper.IST).date() - m.date()).days > paper.MAX_AGE_DAYS:
        print(f"{m:%Y-%m} was not logged in time and never will be: a late decision would be hindsight. The book holds.")
        return
    failures = _checks(store, months, log)
    if failures:
        raise ValueError("not logged, the data checks failed: " + "; ".join(failures))
    paper.append(store.decisions, paper.make_decision(months, m, now))
    _, buy, sell = paper.target_names(paper.read_log(store.decisions))
    print(f"PAPER decision for {m:%Y-%m-%d} logged. No order is placed anywhere.")
    print(f"BUY ({len(buy)}): {', '.join(buy) or '-'}\nSELL ({len(sell)}): {', '.join(sell) or '-'}")


def _paper_twins(store: Store, navs: dict[str, pd.Series], index: pd.Series, rates: pd.Series) -> pd.DataFrame | None:
    """The registered households, all starting at the first paper decision, on the paper books' own results."""
    ends = index.index
    if len(ends) < 2:
        return None
    etf = {}
    for name, symbol in (("gold", "GOLDBEES"), ("intl", "MON100")):
        c = store.etf_months(symbol)
        r = (c / c.shift() - 1).reindex([f"{m:%Y-%m}" for m in ends[1:]])
        etf[name] = r.where(r.abs() < 0.3).fillna(0.0).to_numpy()  # a bigger jump is a unit split, not a return
    rate = rates.reindex(ends[1:]).to_numpy()
    books = np.array([[study.monthly(navs[b]).to_numpy()] * len(twins.BANDS) for b in twins.BOOKS])
    ret = twins.Returns([f"{m:%Y-%m}" for m in ends[1:]], study.monthly(index).to_numpy() - FUND_FEE / 12, rate, etf["gold"],
                        rate * (1 - settings.S["assumptions"]["cash_tax"]), etf["intl"], books, np.ones(len(twins.BOOKS)))
    longest = max(len(ends), 132)
    return twins.score([twins.since(twins.households(longest=longest), twins.settings(), ret)], twins.settings())


def cmd_paper(_args) -> None:
    store = Store()
    months, sessions, log = store.months(), store.sessions(), paper.read_log(store.decisions)
    rows, orders, hold, lives = [], pd.DataFrame(), [], None
    if log:
        market = portfolio.Market.from_months(months, sessions)
        rates = metrics.monthly_rates(store.iima(), market.ends)
        cash = {m: float(r) * (1 - settings.S["assumptions"]["cash_tax"]) for m, r in rates.items()}
        navs = {}
        for s in paper.BOOKS:
            run = paper.replay(log, market, sessions, store.opens_on, s, cash)
            navs[s] = run.nav
            rows.append({"book": paper.NAMES[s], "value": f"Rs {run.nav.iloc[-1]:,.0f}",
                         "return": report.pct(run.nav.iloc[-1] / portfolio.CAPITAL - 1), "worst fall": report.pct(study.drawdown(run.nav)),
                         "costs": f"Rs {sum(o[5] for o in run.orders):,.0f}"})
            if s == paper.CHAMPION and run.orders:
                symbol = months.sort_values("m").groupby("root")["symbol"].last()
                day = max(o[0] for o in run.orders)
                orders = pd.DataFrame([
                    {"date": o[0], "side": o[1], "company": symbol[market.roots[o[2]]], "shares": f"{o[3]:.0f}", "price": f"{o[4]:,.2f}",
                     "value": f"Rs {o[3] * o[4]:,.0f}"} for o in run.orders if o[0] == day])
        n = store.index_level("nifty 500").reindex(run.nav.index, method="ffill")
        rows.append({"book": "NIFTY 500 (price index)", "value": f"Rs {portfolio.CAPITAL * n.iloc[-1] / n.iloc[0]:,.0f}",
                     "return": report.pct(n.iloc[-1] / n.iloc[0] - 1), "worst fall": report.pct(study.drawdown(n)), "costs": "–"})
        hold = paper.target_names(log)[0]
        lives = _paper_twins(store, navs, n, rates)
    r = paper.feature_relevance(months)
    r = r.reindex(r["recent"].abs().sort_values(ascending=False).index).head(10)
    table = pd.DataFrame({"feature": r.index, "last 36 months": r["recent"].map("{:+.3f}".format), "before": r["before"].map("{:+.3f}".format),
                          "t (36 months)": r["t_recent"].map("{:+.1f}".format)})
    text = report.paper(date=_now().astimezone(paper.IST).date().isoformat(), last=f"{sessions[-1]:%Y-%m-%d}", failures=_checks(store, months, log), log=log,
                        results=pd.DataFrame(rows), orders=orders, hold=hold, relevance=table,
                        capacity=paper.capacity(months, hold) if hold else 0.0, lives=lives)
    out = store.decisions.with_name("REPORT.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


def cmd_due(_args) -> None:
    """Exit 0 when the paper clerk has something to do: a month to log (days 1 to 10) or a report over a week old."""
    log, report_file, today = paper.read_log(DECISIONS), DECISIONS.with_name("REPORT.md"), _now().astimezone(paper.IST).date()
    month = pd.Timestamp(today) - pd.offsets.MonthEnd(1)
    unlogged = today.day <= paper.MAX_AGE_DAYS and not paper.is_logged(log, month)
    written = re.search(r"Written (\d{4}-\d\d-\d\d)", report_file.read_text()) if report_file.exists() else None
    stale = written is None or (today - date.fromisoformat(written[1])).days >= 7
    print("due" if unlogged or stale else "nothing due")
    raise SystemExit(0 if unlogged or stale else 1)


def cmd_dynora(args) -> None:
    store = Store()
    log = paper.read_log(store.decisions)
    status = "paper" if log else "research"
    iima = store.iima()
    total = (iima["MF"] + iima["RF"]).loc["2005-01":]
    risk_free = 100 * ((1 + iima["RF"].tail(12) / 100).prod() - 1)
    held = paper.target_names(log)[0] if log else []
    row = contract.build(
        status=status, as_of=date.today(), holdings=held, capacity=paper.capacity(store.months(), held) if held else 0.0,
        paper_months=max(len(log) - 1, 0), names=portfolio.N_NAMES,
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
    d = sub.add_parser("decide", help="check the data and log this month's paper decision")
    d.add_argument("--dry-run", action="store_true", help="rank on the newest prices and run the checks; log nothing")
    d.set_defaults(run=cmd_decide)
    sub.add_parser("paper", help="write docs/paper/REPORT.md: results, orders, features").set_defaults(run=cmd_paper)
    sub.add_parser("due", help="exit 0 when the paper clerk has work").set_defaults(run=cmd_due)
    r = sub.add_parser("risk", help="run the risk-rule tests and the settings grid; write the report")
    r.add_argument("--out", default="docs/research/risk_rules_2026-12.md")
    r.set_defaults(run=cmd_risk)
    t = sub.add_parser("twins", help="invented households through 2005-2026 under every setting; write the report (about 6 minutes)")
    t.add_argument("--households", type=int, default=twins.HOUSEHOLDS)
    t.add_argument("--out", default="docs/research/twins_2026-12.md")
    t.set_defaults(run=cmd_twins)
    sub.add_parser("try", help="backtest the current settings and compare with earlier tries").set_defaults(run=cmd_try)
    k = sub.add_parser("dynora", help="print the row for Dynora's signals table")
    k.add_argument("--json", action="store_true")
    k.set_defaults(run=cmd_dynora)
    args = p.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"slow {args.what}: {exc}") from None
