"""
Bulk and block deals: PREREG_big_money.md and PREREG_avoid_unknown.md, start to end (about 5 minutes; needs deals_history/).

    python -m scripts.study_big_money
"""

from __future__ import annotations

import pickle
import tempfile
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from investbot.evaluation.stats import bh_adjust
from investbot.nse import deals
from investbot.nse.store import Store
from investbot.slow import bigmoney, cadence, cli, features, improve, pace, portfolio, signals, study

FIRST = pd.Timestamp(cadence.FIRST)
KEPT = Path(tempfile.gettempdir()) / "investbot_big_money.pkl"
PERIODS = {"2005-26": ("2005", "2027"), "2005-15": ("2005", "2016"), "2016-26": ("2016", "2027")}


def one_day(k: int) -> tuple[int, dict]:
    warnings.filterwarnings("ignore")
    store = Store()
    ctx, (bought, unknown) = cli._context(store), pickle.loads(KEPT.read_bytes())
    ends = features.month_ends(ctx.sessions)
    ends = ends[ends >= FIRST]
    decide = cadence.day_dates(ctx.sessions, ends, k)
    day = improve.Day.build(store.sample(decide.union(ends)), decide, ends, ctx.sessions, ctx.rates, pd.Series(ctx.market.fmv, ctx.market.roots),
                            improve.Extra(None, None, None, bought, unknown))
    return k, {f"{b}|{n}": study.monthly(day.run(b, r).nav) for b in improve.BASES for n, r in (("base", ()), ("DEALS", ("DEALS",)), ("AVOID", ("AVOID",)))}


def fading(store: Store, events: pd.DataFrame, days: pd.DatetimeIndex) -> None:
    d = store._connect().execute(f"select root, d, o, c, tv, raw from '{store.panel}' where d >= ?", [FIRST]).df()
    d = d[d["d"].isin(days)]
    roots = np.sort(d["root"].unique())
    grid = lambda c: d.pivot(index="d", columns="root", values=c).reindex(index=days, columns=roots).to_numpy("float32")  # noqa: E731
    usual = pd.DataFrame(grid("tv")).rolling(126, min_periods=100).median().to_numpy()
    real = (1 + portfolio.DEFLATOR) ** (portfolio.BASE_YEAR - days.year.to_numpy())
    eligible = (usual * real[:, None] >= signals.FLOORS["LIQ"]) & (grid("raw") >= signals.MIN_PRICE)
    eligible[days < "2005-01-01"] = False
    opens, closes = grid("o"), grid("c")
    for name, (a, b) in PERIODS.items():
        x = pace.fading(events[(events["d"] >= a) & (events["d"] < b)], opens, closes, eligible, days, roots)
        lead, t = (x.pivot(index="event", columns="span", values=v)[list(pace.SPANS)] for v in ("lead", "t"))
        print(f"\n{name}: lead in % (t)\n" + ((100 * lead).round(1).astype(str) + " (" + t.round(1).astype(str) + ")").assign(events=x.groupby("event")["events"].first()).to_string())


def main() -> None:
    warnings.filterwarnings("ignore")
    store = Store()
    x = deals.history(store.folder)
    x = x.assign(root=x["symbol"].map(store.symbols())).dropna(subset=["root"])
    clients = bigmoney.one_way(x)
    con = store._connect()
    con.register("w", clients[["root"]].drop_duplicates())
    daily = con.execute(f"select p.root, p.d, p.tv / nullif(p.raw, 0) as qty, p.raw as price, p.tv from '{store.panel}' p join w using (root) where p.d >= ? order by 1, 2", [FIRST]).df()
    flow = bigmoney.flows(clients, daily[["root", "d", "qty"]])
    events, sessions = bigmoney.events(flow), store.sessions()
    days = sessions[sessions >= FIRST]
    print(f"{len(x):,} rows, {len(clients):,} one-way client-days, events: {events['kind'].value_counts().to_dict()}")
    fading(store, events, days)
    ctx = cli._context(store)
    grid = cadence.Grid(store.weeks(cadence.FIRST), sessions, store.iima(), pd.Series(ctx.market.fmv, ctx.market.roots))
    weekly = pace.run_tests(grid, events, ("INVESTOR-BUY",), ("INVESTOR-SELL",))
    ends = features.month_ends(sessions)
    decide = pd.DatetimeIndex(sorted(set().union(*[cadence.day_dates(sessions, ends[ends >= FIRST], k) for k in improve.DAYS])))
    KEPT.write_bytes(pickle.dumps((bigmoney.net_bought(flow, daily, decide), events.loc[events["kind"].str.startswith("OTHER"), ["root", "d"]])))
    del grid, daily
    with ProcessPoolExecutor(2) as pool:
        out = list(pool.map(one_day, improve.DAYS))
    KEPT.unlink()
    r = {key: improve.average({k: v[key] for k, v in out}) for key in out[0][1]}
    rf = pd.Series(ctx.rates.to_numpy(), ctx.rates.index.to_period("M"))
    monthly = {n: pd.DataFrame([{"base": b, "rule": n, **improve.compare(n, r[f"{b}|{n}"], r[f"{b}|base"], rf)} for b in improve.BASES]) for n in ("DEALS", "AVOID")}
    p = np.r_[weekly["p"].dropna().to_numpy(float), monthly["DEALS"]["p"].to_numpy(float)]
    print("\nWeekly events\n" + weekly.drop(columns=["q", "passes"]).round(3).to_string())
    print("\nq over the 8 tests: " + ", ".join(f"{q:.2f}" for q in bh_adjust(p)))
    for n, t in monthly.items():
        print(f"\n{n}\n" + t.round(3).T.to_string())


if __name__ == "__main__":
    main()
