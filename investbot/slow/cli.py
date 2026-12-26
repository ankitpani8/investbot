"""``python main.py universe`` and ``python main.py slow study|decide|paper|risk|try|dynora``."""

from __future__ import annotations

import argparse
import json
import os
import pickle
import re
import warnings
from concurrent.futures import ProcessPoolExecutor
from datetime import date, datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from investbot.nse import audit, deals, filings
from investbot.nse.store import DECISIONS, Store
from investbot.slow import (
    cadence, contract, extra, features, gold, improve, metrics, mix, ml, overlays, paper, portfolio, report, review, risk, settings, signals, study, twins,
)

# geometric mean of Rm - Rf since January 1994 is 4.8% a year (IIMA library, Sep 2026)
MARKET_PREMIUM = settings.S["assumptions"]["market_premium"]
NOT_DUE = 3  # exit code
FUNDS = ("nifty 500", "nifty200 momentum 30", "nifty midcap150 momentum 50")


def cmd_deals(_args) -> None:
    print(deals.collect())


def cmd_filings(args) -> None:
    """Read NSE's results filings of every company that was ever large enough to buy since 2018."""
    if os.environ.get("INVESTBOT_AGENT"):
        raise ValueError("agents don't download")
    store = Store()
    folder, months = store.folder / "extra", store.months()
    if not (folder / "results_filings.csv").exists():
        filings.fetch_list(folder)
    late = months[months["m"] >= "2018-01-01"]
    roots = set(late.loc[signals.in_universe(late, signals.FLOORS["LIQ"]), "root"])
    names = store.symbols()
    wanted = set(names[names.isin(roots)].index)
    if args.status:
        print(filings.progress(folder, wanted))
        return
    if not args.figures:
        try:
            print(filings.collect(folder, 60 * args.hours, wanted, log=lambda x: print(f"{datetime.now():%H:%M}  {x}", flush=True)))
        except KeyboardInterrupt:
            print("\nstopped. Everything downloaded is saved; the same command goes on from here.")
            return
    print("reading the figures into results.csv (no network)", flush=True)
    print(filings.figures(folder))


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


def _trend(ctx: risk.Context) -> pd.Series:
    """Per month-end: is the market at or above its 10-month average?"""
    weights = overlays.month_weights(ctx.universe, ctx.market.ends)
    on = overlays.trend_on(overlays.market_monthly(ctx.months, weights))
    return pd.Series([bool(on.get(m, True)) for m in ctx.market.ends], ctx.market.ends)


def _gold_and_intl(store: Store, months: list[str]) -> pd.DataFrame:
    """Monthly returns: the shipped history, then the two funds from NSE's own files. A jump above 30% is a unit split, not a return."""
    out = pd.read_csv(GOLD_INTL, index_col="m").reindex(months)
    for name, etf in (("gold", "GOLDBEES"), ("intl", "MON100")):
        if out[name].isna().any():
            c = store.etf_months(etf)
            r = c / c.shift() - 1
            out[name] = out[name].fillna(r.where(r.abs() < 0.3)).fillna(0.0)
    return out


def _twin_returns(store: Store, ctx: risk.Context) -> twins.Returns:
    """Monthly returns since January 2005: index, debt, gold, cash, international, and every book at every size."""
    ends = ctx.market.ends[ctx.market.ends >= pd.Timestamp("2004-12-01")]
    level = store.market_level(ends)
    trend = _trend(ctx).astype(float).to_dict()
    navs, kept = [], []
    for book in twins.BOOKS:
        rules = {"exposure": trend} if book == "MOMTREND" else {}
        ranks = ctx.ranks("MOMVOL" if book == "MOMTREND" else book)
        runs = [ctx.run(ranks, capital=size, **rules)[0] for size in twins.BANDS]
        navs.append([study.monthly(r.nav).to_numpy() for r in runs])
        kept.append(np.mean([r.final / r.nav.iloc[-1] for r in runs]))
    months = [f"{m:%Y-%m}" for m in ends[1:]]
    other = _gold_and_intl(store, months)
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


def _placebo(ctx: risk.Context, ret: twins.Returns, size: float) -> pd.DataFrame:
    """The momentum book with the real move to cash (first row) and with every circular shift of it."""
    on = _trend(ctx)
    window = on[on.index >= pd.Timestamp(study.START)]
    ranks, rows = ctx.ranks("MOMVOL"), []
    for series in [window, *mix.shifts(window)]:
        run = ctx.run(ranks, capital=size, exposure=series.astype(float).to_dict())[0]
        rows.append(mix.describe(study.monthly(run.nav).to_numpy(), ret.months, ret.debt))
    return pd.DataFrame(rows)


def cmd_mix(args) -> None:
    store = Store()
    ctx = _context(store)
    ret = _twin_returns(store, ctx)
    band = twins.BANDS.index(1_000_000.0)
    gold = ret.gold - np.where(np.array(ret.months) < "2007-04", 0.005 / 12, 0.0)
    books, keep = {b: ret.books[i, band] for i, b in enumerate(twins.BOOKS)}, dict(zip(twins.BOOKS, ret.exit))
    tests = mix.run_tests(ret.months, ret.index, books, gold, ret.debt, ret.cash, keep)
    share = mix.gold_share(ret.months, {"INDEX": ret.index, **books}, gold, ret.debt, ret.cash, {"INDEX": None, **keep})
    text = report.mix(tests, share, _placebo(ctx, ret, twins.BANDS[band]), {
        "date": date.today().isoformat(), "last": ret.months[-1], "gold_lead": 12 * float((gold - ret.debt).mean())})
    Path(args.out).write_text(text)
    print(text)


GOLD_INR = GOLD_INTL.with_name("gold_inr_monthly_average.csv")


def cmd_cadence(args) -> None:
    store = Store()
    ctx, iima = _context(store), store.iima()
    grid = cadence.Grid(store.weeks(cadence.FIRST), store.sessions(), iima, pd.Series(ctx.market.fmv, ctx.market.roots))
    tests, luck = cadence.run_tests(grid), cadence.timing_luck(grid)
    ret, band = _twin_returns(store, ctx), twins.BANDS.index(1_000_000.0)
    books = {b: ret.books[i, band] for i, b in enumerate(twins.BOOKS)}
    invested = _trend(ctx).reindex(ctx.market.ends[ctx.market.ends >= pd.Timestamp(study.START)][:-1]).to_numpy(float)
    always = np.ones(len(ret.months))
    old = pd.read_csv(GOLD_INR)
    bills = np.array([(iima["RF"] / 100).get(m, 1.08 ** (1 / 12) - 1) for m in old["m"]])
    windows = gold.timing(old["m"].tolist(), old["inr_oz"].to_numpy(float), bills)
    bars = ret.gold - np.where(np.array(ret.months) < "2007-04", 0.005 / 12, 0.0)
    ends = features.month_ends(ctx.sessions)
    ends, runs = ends[ends >= pd.Timestamp(cadence.FIRST)], {}
    for k in cadence.DAYS:
        decide = cadence.day_dates(ctx.sessions, ends, k)
        frame = store.sample(decide.union(ends))
        runs[k] = cadence.one_day(frame, decide, ends, ctx.sessions, ctx.rates, pd.Series(ctx.market.fmv, ctx.market.roots))
    text = report.cadence(
        tests, luck, {b: cadence.paper_length(books[b], ret.index) for b in ("COMBO", "MOMTREND")}, gold.judge(windows),
        gold.amounts(ret.months, ret.index, ret.debt, bars, ret.cash, ret.intl, ret.debt),
        gold.margin(ret.months, {"INDEX": (ret.index, always), "MOMVOL": (books["MOMVOL"], always), "MOMTREND": (books["MOMTREND"], invested)}, ret.index, ret.debt),
        {"date": date.today().isoformat(), "last": ret.months[-1], "windows": len(windows)},
        cadence.decision_days(runs, ret.months, bars, ret.debt, ret.cash))
    Path(args.out).write_text(text)
    print(text)


def _day_runs(k: int) -> tuple[int, dict[str, pd.Series], dict[str, dict]]:
    """All registered runs of one decision day, in its own process."""
    warnings.filterwarnings("ignore")
    store = Store()
    ctx, more = _context(store), pickle.loads((store.folder / "extra" / "extra.pkl").read_bytes())
    ends = features.month_ends(ctx.sessions)
    ends = ends[ends >= pd.Timestamp(cadence.FIRST)]
    decide = cadence.day_dates(ctx.sessions, ends, k)
    day = improve.Day.build(store.sample(decide.union(ends)), decide, ends, ctx.sessions, ctx.rates, pd.Series(ctx.market.fmv, ctx.market.roots), more)
    runs = {key: day.run(**options) for key, options in improve.jobs()}
    return k, {key: study.monthly(r.nav) for key, r in runs.items()}, {key: improve.summary(r) for key, r in runs.items()}


def _extra(store: Store) -> None:
    """Dividends, results reactions and delivery changes, put where the day processes find them."""
    sessions, d = store.sessions(), store.deliveries()
    d["x"] = np.concatenate([extra.delivery_change(g).to_numpy() for _, g in d.groupby("root", sort=False)])
    ends = features.month_ends(sessions)
    days = pd.DatetimeIndex(sorted(set().union(*[cadence.day_dates(sessions, ends, k) for k in improve.DAYS])))
    data = improve.Extra(store.dividends(), extra.reactions(store.filings(), store.closes("2018-01-01")),
                         extra.as_of(d.dropna(subset=["x"]), days[days >= pd.Timestamp("2020-10-01")], "d", "x", 10))
    (store.folder / "extra" / "extra.pkl").write_bytes(pickle.dumps(data))


def cmd_improve(args) -> None:
    store = Store()
    saved = store.folder / "extra" / "improve_runs.pkl"
    if not args.reuse:
        _extra(store)
        with ProcessPoolExecutor(2) as pool:
            saved.write_bytes(pickle.dumps(list(pool.map(_day_runs, improve.DAYS))))
    days = pickle.loads(saved.read_bytes())
    returns = {key: improve.average({k: r[key] for k, r, _ in days}) for key in days[0][1]}
    facts = {key: pd.DataFrame([f[key] for _, _, f in days]).mean() for key in days[0][2]}
    ctx = _context(store)
    rf = pd.Series(ctx.rates.to_numpy(), ctx.rates.index.to_period("M"))
    tests = improve.tests(returns, rf)
    text = report.improve(returns, facts, tests, rf, {"date": date.today().isoformat()})
    Path(args.out).write_text(text)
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


MOMENTUM_FUND = "MOMOMENTUM"  # rung 2 of docs/BENCHMARK.md: if the sleeve can't beat it, buy it and stop


def _fund(store: Store, symbol: str, ends: pd.DatetimeIndex) -> pd.Series:
    """Value of 1 rupee in a listed fund at the month-ends. A jump above 30% is a unit split, not a return."""
    c = store.etf_months(symbol)
    r = (c / c.shift() - 1).reindex([f"{m:%Y-%m}" for m in ends[1:]])
    r = r.where(r.abs() < 0.3, 0.0)
    return pd.Series(np.concatenate([[1.0], np.cumprod(1 + r.to_numpy())]), ends)


def _paper_mix(store: Store, nav: pd.Series, rates: pd.Series) -> pd.Series:
    """MOMTREND and gold by volatility (the RISK mix of PREREG_mix.md), started with the first paper decision."""
    ctx = _context(store)
    past = ctx.run(ctx.ranks("MOMVOL"), capital=1_000_000.0, exposure=_trend(ctx).astype(float).to_dict())[0]
    before = study.monthly(past.nav)
    before = before[before.index <= nav.index[0].to_period("M")]
    now = study.monthly(nav)
    months = [str(m) for m in [*before.index, *now.index]]
    stocks = np.concatenate([before.to_numpy(), now.to_numpy()])
    keep = past.final / past.nav.iloc[-1]
    r = mix.blend(months, stocks, _gold_and_intl(store, months)["gold"].to_numpy(), np.zeros(len(months)), "RISK", keep, start=len(before))
    return pd.Series(portfolio.CAPITAL * np.concatenate([[1.0], np.cumprod(1 + r)]), nav.index)


def _paper_runs(store: Store, months: pd.DataFrame, sessions: pd.DatetimeIndex, log: list[dict]):
    """(market, book -> run, T-bill by month-end): every paper book replayed from the log."""
    market = portfolio.Market.from_months(months, sessions)
    rates = metrics.monthly_rates(store.iima(), market.ends)
    cash = {m: float(r) * (1 - settings.S["assumptions"]["cash_tax"]) for m, r in rates.items()}
    return market, {s: paper.replay(log, market, sessions, store.opens_on, s, cash) for s in paper.BOOKS}, rates


def _pnl_packet(store: Store, now: date) -> dict:
    """Every fact the reviewer gets, for the month between the last two decisions."""
    months, sessions, log = store.months(), store.sessions(), paper.read_log(store.decisions)
    market, runs, _ = _paper_runs(store, months, sessions, log)
    label = {f"{m:%Y-%m}": m for m in market.ends}
    first, last = (label[x["month_end"][:7]] for x in log[-2:])
    names = months.sort_values("m").groupby("root")["symbol"].last().to_dict()
    index = store.index_level("nifty 500").reindex(market.ends, method="ffill")
    month = lambda s: float(s[last] / s[first] - 1)  # noqa: E731
    start = label[log[0]["month_end"][:7]]
    champion = runs[paper.CHAMPION]
    c = review.contributions(champion, market, names, first, last)
    ctx = _context(store)
    old = ctx.run(ctx.ranks(paper.CHAMPION))[0].nav
    level = store.market_level(old.index)
    past = (study.monthly(old) - study.monthly(level)).to_numpy()
    n = len(log) - 1
    longer = (old / old.shift(n) - level / level.shift(n)).dropna().to_numpy()
    lead, lead_all = month(champion.nav) - month(index), float(champion.nav[last] / champion.nav[start] - index[last] / index[start])
    mine = {k: v for k, v in names.items() if v in set(c["company"])}
    days = sessions[(sessions >= first) & (sessions <= last)]
    daily = store.daily(list(mine), days[0], days[-1])
    folder = store.decisions.parent
    earlier = sorted((folder / "reviews").glob("*.md"))
    pct1 = lambda x: round(100 * x, 1)  # noqa: E731
    side = lambda d: [{"company": x.company, "rupees": round(x.rupees), "price_change_pct": pct1(x.price_change), "still_held": bool(x.still_held)}  # noqa: E731
                      for x in d.itertuples()]
    docs = store.decisions.parents[1] / "research"
    return {
        "month": f"{last:%Y-%m}", "from": f"{first:%Y-%m-%d}", "to": f"{last:%Y-%m-%d}", "months_of_record": n, "starting_capital": portfolio.CAPITAL,
        "books": [{"book": paper.NAMES[s], "month_pct": pct1(month(r.nav)), "since_start_pct": pct1(r.nav[last] / r.nav[start] - 1),
                   "worst_fall_pct": pct1(study.drawdown(r.nav[:last])), "value": round(r.nav[last])} for s, r in runs.items()],
        "nifty_500_price_index": {"month_pct": pct1(month(index)), "since_start_pct": pct1(index[last] / index[start] - 1)},
        "champion": {
            "best": side(c.head(5)), "worst": side(c.tail(5).iloc[::-1]), "companies_up": int((c["rupees"] > 0).sum()), "companies_down": int((c["rupees"] < 0).sum()),
            "sum_of_all_companies_rupees": round(c["rupees"].sum()), "value_change_rupees": round(champion.nav[last] - champion.nav[first]),
            "costs_in_month_rupees": round(sum(o[5] for o in champion.orders if first < pd.Timestamp(o[0]) <= last)),
            "orders_in_month": sum(first < pd.Timestamp(o[0]) <= last for o in champion.orders)},
        "champion_against_index": {
            "lead_this_month_points": pct1(lead), "share_of_past_months_at_least_this_bad_pct": round(100 * review.place_in_history(lead, past)),
            "past_months_compared": len(past), "lead_since_start_points": pct1(lead_all),
            "share_of_past_stretches_of_this_length_at_least_this_bad_pct": round(100 * review.place_in_history(lead_all, longer)),
            "note": "history is the backtest of the same rule; its index includes dividends, about 0.1 point a month"},
        "market_above_10_month_average": log[-1]["market_above_10m_average"], "settings_changed": log[-1]["changed_from_registered"],
        "data_checks_failed": _checks(store, months, log), "price_flags": review.data_flags(daily.assign(company=daily["root"].map(mine)), len(days)),
        "already_tested": sorted(f.stem for f in docs.glob("PREREG_*.md")),
        "last_months_watch_list": earlier[-1].read_text().split("**To check next month**")[-1].split("**Test plan.**")[0].strip() if earlier else "",
        "test_plan_allowed": n >= 3 and not list((folder / "proposals").glob(f"{review.quarter(now)}*.md")),
    }


def cmd_review(args) -> None:
    """--due: is a month waiting for its review? --packet F: write the facts. --packet F --answer G: check Claude's answer and save it."""
    log, today = paper.read_log(DECISIONS), _now().astimezone(paper.IST).date()
    waiting = len(log) >= 2 and not (DECISIONS.parent / "reviews" / f"{log[-1]['month_end'][:7]}.md").exists()
    if args.due:
        print("review due" if waiting else "no review due")
        raise SystemExit(0 if waiting else NOT_DUE)
    if os.environ.get("INVESTBOT_AGENT"):
        raise ValueError("agents never write a review")
    if args.answer is None:
        args.packet.write_text(json.dumps(_pnl_packet(Store(), today), indent=1, ensure_ascii=False))
        return
    packet = args.packet.read_text()
    facts = json.loads(packet)
    answer = review.parse(args.answer.read_text())
    if answer.get("test_plan") and not facts["test_plan_allowed"]:
        answer["test_plan"] = None
    for f in review.save(answer, packet, facts["month"], today, DECISIONS.parent):
        print("wrote", f)


def cmd_paper(_args) -> None:
    store = Store()
    months, sessions, log = store.months(), store.sessions(), paper.read_log(store.decisions)
    rows, orders, hold = [], pd.DataFrame(), []
    if log:
        market, runs, rates = _paper_runs(store, months, sessions, log)
        navs = {}
        for s, run in runs.items():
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
        both = _paper_mix(store, navs["MOMTREND"], rates)
        rows.append({"book": "Watched: momentum with the move to cash, and gold, by volatility", "value": f"Rs {both.iloc[-1]:,.0f}",
                     "return": report.pct(both.iloc[-1] / both.iloc[0] - 1), "worst fall": report.pct(study.drawdown(both)), "costs": "–"})
        fund = _fund(store, MOMENTUM_FUND, run.nav.index)
        rows.append({"book": f"Momentum fund anyone can buy ({MOMENTUM_FUND}, NIFTY200 Momentum 30)", "value": f"Rs {portfolio.CAPITAL * fund.iloc[-1]:,.0f}",
                     "return": report.pct(fund.iloc[-1] - 1), "worst fall": report.pct(study.drawdown(fund)), "costs": "in the price"})
        n = store.index_level("nifty 500").reindex(run.nav.index, method="ffill")
        rows.append({"book": "NIFTY 500 (price index)", "value": f"Rs {portfolio.CAPITAL * n.iloc[-1] / n.iloc[0]:,.0f}",
                     "return": report.pct(n.iloc[-1] / n.iloc[0] - 1), "worst fall": report.pct(study.drawdown(n)), "costs": "–"})
        hold = paper.target_names(log)[0]
    r = paper.feature_relevance(months)
    r = r.reindex(r["recent"].abs().sort_values(ascending=False).index).head(10)
    table = pd.DataFrame({"feature": r.index, "last 36 months": r["recent"].map("{:+.3f}".format), "before": r["before"].map("{:+.3f}".format),
                          "t (36 months)": r["t_recent"].map("{:+.1f}".format)})
    text = report.paper(date=_now().astimezone(paper.IST).date().isoformat(), last=f"{sessions[-1]:%Y-%m-%d}", failures=_checks(store, months, log), log=log,
                        results=pd.DataFrame(rows), orders=orders, hold=hold, relevance=table,
                        capacity=paper.capacity(months, hold) if hold else 0.0)
    out = store.decisions.with_name("REPORT.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    print(text)


def cmd_due(_args) -> None:
    """Exit 0 when the paper clerk has something to do, 3 when not (a crash exits 1, so it is never taken for "nothing to do"): a month to log (days 1 to 10) or a report over a week old."""
    log, report_file, today = paper.read_log(DECISIONS), DECISIONS.with_name("REPORT.md"), _now().astimezone(paper.IST).date()
    month = pd.Timestamp(today) - pd.offsets.MonthEnd(1)
    unlogged = today.day <= paper.MAX_AGE_DAYS and not paper.is_logged(log, month)
    written = re.search(r"Written (\d{4}-\d\d-\d\d)", report_file.read_text()) if report_file.exists() else None
    stale = written is None or (today - date.fromisoformat(written[1])).days >= 7
    print("due" if unlogged or stale else "nothing due")
    raise SystemExit(0 if unlogged or stale else NOT_DUE)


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
    v = sub.add_parser("review", help="the monthly Claude review: facts out, checked answer in (used by tools/paper/monthly.sh)")
    v.add_argument("--due", action="store_true")
    v.add_argument("--packet", type=Path)
    v.add_argument("--answer", type=Path)
    v.set_defaults(run=cmd_review)
    x = sub.add_parser("mix", help="gold and T-bills beside the books, and the placebo for the move to cash; write the report")
    x.add_argument("--out", default="docs/research/mix_2026-12.md")
    x.set_defaults(run=cmd_mix)
    c = sub.add_parser("cadence", help="weekly against monthly, gold purchases, borrowing, length of the paper run; write the report (about 10 minutes)")
    c.add_argument("--out", default="docs/research/cadence_2026-12.md")
    c.set_defaults(run=cmd_cadence)
    i = sub.add_parser("improve", help="leaks, number of companies, improvement tests (about 25 minutes; needs extra/ files, see the PREREG)")
    i.add_argument("--out", default="docs/research/improve_2026-12.md")
    i.add_argument("--reuse", action="store_true", help="tabulate the saved runs again")
    i.set_defaults(run=cmd_improve)
    f = sub.add_parser("filings", help="collect NSE's quarterly results for value and profit growth; stop and restart as you like")
    f.add_argument("--hours", type=float, default=12.0, help="stop after this long; it stops by itself when everything is here")
    f.add_argument("--status", action="store_true", help="how much is here, without downloading")
    f.add_argument("--figures", action="store_true", help="only read the saved originals into results.csv again")
    f.set_defaults(run=cmd_filings)
    sub.add_parser("deals", help="save NSE's bulk and block deals of the latest session").set_defaults(run=cmd_deals)
    sub.add_parser("try", help="backtest the current settings and compare with earlier tries").set_defaults(run=cmd_try)
    k = sub.add_parser("dynora", help="print the row for Dynora's signals table")
    k.add_argument("--json", action="store_true")
    k.set_defaults(run=cmd_dynora)
    args = p.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"slow {args.what}: {exc}") from None
