"""
Decisions and results of the world paper book: one append-only log for all countries, replayed at prices that came later.

Same features, signals, 30 names and keep-rank 60 as India's registered rule. No tax (it depends on who holds it) and one cost per order
from ``config/world.yaml``. What is measured is the lead over the same market's eligible companies, equally weighted.
"""

from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from investbot.slow import features, overlays, portfolio, settings, signals
from investbot.world import prices
from investbot.world.markets import ROOT, Country, countries

LOG = ROOT / "docs" / "paper" / "world" / "decisions.jsonl"
BOOKS = ("COMBO", "MOMVOL", "MOMTREND")
FLOOR_USD, LEAST_ELIGIBLE = 550_000.0, 100  # India's Rs 5 crore a day; fewer companies than this is no market for 30 names
MAX_DAYS_LATE, CAPITAL = 10, 10_000_000.0


def read_log(path: Path = LOG) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def frame(country: Country, bars: pd.DataFrame, dates: pd.DatetimeIndex, sessions: pd.DatetimeIndex) -> pd.DataFrame:
    """India's month frame for another market. ``tv_126`` in dollars."""
    b = bars[(bars["symbol"] != country.fund) & bars["d"].isin(sessions) & (bars["c"] > 0)].sort_values(["symbol", "d"])
    o = b["o"].where(b["o"] > 0, b["c"])
    b = b.assign(root=b["symbol"], ser="EQ", raw=b["c"], o=o, h=b["h"].fillna(b["c"]), l=b["l"].fillna(b["c"]), v=b["v"].fillna(0.0),
                 tv=b["c"] * b["v"].fillna(0.0) * country.unit * country.usd)
    parts = [features.company_months(g, sessions, dates) for _, g in b.groupby("root", sort=False) if len(g) > 1]
    return pd.concat([p for p in parts if len(p)], ignore_index=True)


def eligible(months: pd.DataFrame) -> pd.Series:
    return ((months["age"] >= features.MIN_HISTORY) & (months["traded"] >= signals.MIN_TRADED) & (months["tv_126"] >= FLOOR_USD)
            & months["mom_12_1"].notna() & (months["vol_252"] > 0))


def decide(country: Country, bars: pd.DataFrame, now: datetime) -> dict:
    """The line to log for the last complete month. Uses nothing after that month-end."""
    today = now.astimezone(timezone.utc)
    last_month = pd.Period(today.strftime("%Y-%m"), "M") - 1
    if today.day > MAX_DAYS_LATE:
        raise ValueError(f"day {today.day}: decisions are logged on days 1 to {MAX_DAYS_LATE} only")
    days = prices.sessions(bars)
    days = days[days.to_period("M") <= last_month]
    if not len(days) or days[-1] < last_month.end_time.normalize() - pd.Timedelta(days=6):
        raise ValueError(f"prices end on {days[-1]:%Y-%m-%d}" if len(days) else "no prices")
    bars = bars[bars["d"] <= days[-1]]
    ends = features.month_ends(days)
    months = frame(country, bars, ends, days)
    u = months[eligible(months)]
    odd = prices.suspicious(bars, days[-1] - pd.DateOffset(months=14))
    now_ = signals.add_signals(u[(u["m"] == ends[-1]) & ~u["root"].isin(odd)])
    if len(now_) < LEAST_ELIGIBLE:
        raise ValueError(f"only {len(now_)} eligible companies")
    trend = overlays.trend_on(overlays.market_monthly(months, overlays.month_weights(u, ends)))
    top = {s: now_.sort_values([s, "root"], ascending=[False, True])["root"].head(portfolio.KEEP_RANK).tolist() for s in ("COMBO", "MOMVOL")}
    return {"market": country.code, "month_end": f"{ends[-1]:%Y-%m-%d}", "logged_at": today.isoformat(timespec="seconds"),
            "settings": settings.fingerprint(settings.S, ("portfolio", "universe", "signals")), **top,
            "market_above_10m_average": bool(trend.iloc[-1]), "left_out_as_suspicious": sorted(odd), "eligible": sorted(now_["root"])}


def append(line: dict, path: Path = LOG) -> None:
    if os.environ.get("INVESTBOT_AGENT"):
        raise ValueError("agents never write the paper log")
    if any(x["market"] == line["market"] and x["month_end"][:7] == line["month_end"][:7] for x in read_log(path)):
        raise ValueError(f"{line['market']} {line['month_end'][:7]} is already logged")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(line) + "\n")


def due(now: datetime, path: Path = LOG) -> list[str]:
    """Markets without a line for the last complete month, while there is still time to log one."""
    if now.astimezone(timezone.utc).day > MAX_DAYS_LATE:
        return []
    month = str(pd.Period(now.astimezone(timezone.utc).strftime("%Y-%m"), "M") - 1)
    done = {x["market"] for x in read_log(path) if x["month_end"][:7] == month}
    return [k for k in countries() if k not in done]


def replay(country: Country, bars: pd.DataFrame, log: list[dict]) -> pd.DataFrame | None:
    """Value of every book, the market's eligible companies and the fund, at the logging days, month-ends and the newest day.

    Orders fill at the open of the first session dated after the day of the log entry (UTC): always later than the decision."""
    lines = [x for x in log if x["market"] == country.code]
    days = prices.sessions(bars)
    at = [days[days <= pd.Timestamp(x["logged_at"][:10])][-1] for x in lines] if lines else []
    if not at or days[-1] <= at[0]:
        return None
    ends = features.month_ends(days)
    dates = pd.DatetimeIndex(sorted({*at, *ends[ends > at[0]], days[-1]}))
    m = portfolio.Market.from_months(frame(country, bars, dates, days), days)
    m.slip = np.full_like(m.close, country.cost)
    col = {r: i for i, r in enumerate(m.roots)}
    lists = lambda key: {d: np.array([col[r] for r in x[key] if r in col], dtype=int) for d, x in zip(at, lines)}  # noqa: E731
    run = lambda ranks, **k: portfolio.simulate(m, ranks, f"{at[0]:%Y-%m-%d}", tax=False, charges=False, capital=CAPITAL, **k).nav  # noqa: E731
    out = {"COMBO": run(lists("COMBO")), "MOMVOL": run(lists("MOMVOL")),
           "MOMTREND": run(lists("MOMVOL"), exposure={d: float(x["market_above_10m_average"]) for d, x in zip(at, lines)})}
    everyone = lists("eligible")
    size = max(len(x) for x in everyone.values())
    out["all eligible"] = run(everyone, n_names=size, keep_rank=size, slip_multiple=0.0)
    fund = bars[bars["symbol"] == country.fund].set_index("d")["c"].sort_index()
    if len(fund):
        out["fund"] = fund.reindex(dates, method="ffill")
    t = pd.DataFrame(out)
    return t / t.iloc[0]


def monthly_lead(value: pd.DataFrame, book: str) -> pd.Series:
    """Lead over the market's eligible companies per complete calendar month (the first and an unfinished last one are left out)."""
    newest = value.index[-1]
    if newest + pd.offsets.BDay(1) <= newest.to_period("M").end_time:
        value = value[value.index.to_period("M") < newest.to_period("M")]
    if value.empty:
        return pd.Series(dtype=float)
    v = value.groupby(value.index.to_period("M")).last()
    r = v / v.shift() - 1
    return (r[book] - r["all eligible"]).iloc[1:]


def pooled(leads: pd.DataFrame) -> dict:
    """All markets together: average lead, its t-value over months, and how many separate markets they are worth."""
    x = leads.mean(axis=1)
    n, k = len(x), leads.shape[1]
    out = {"months": n, "markets": k, "a year": 12 * float(x.mean()), "t": np.nan, "worth": np.nan}
    if n >= 6:
        out["t"] = float(x.mean() / x.std(ddof=1) * n**0.5)
        c = leads.corr().to_numpy()
        r = (np.nansum(c) - k) / (k * (k - 1)) if k > 1 else 0.0
        out["worth"] = k / (1 + (k - 1) * max(r, 0.0))
    return out


def report(values: dict[str, pd.DataFrame], log: list[dict], today: str) -> str:
    """docs/paper/world/REPORT.md"""
    from investbot.slow.report import _table, pct

    head = ["# World paper report", f"Written {today}. Paper only: no order is placed anywhere. Not investment advice.",
            "India's registered rule, untouched, in other countries (`docs/WORLD.md`). Local currency, after costs, before tax and dividends."]
    if not values:
        return "\n\n".join([*head, f"{len(log)} decisions logged; none has a price after it yet." if log else "No decision logged yet."]) + "\n"
    c, rows = countries(), []
    for k, v in values.items():
        last = v.iloc[-1] - 1
        rows.append({"market": c[k].name, "since": f"{v.index[0]:%Y-%m-%d}", **{b: pct(last[b]) for b in BOOKS}, "all eligible companies": pct(last["all eligible"]),
                     "fund": pct(last["fund"]) if "fund" in last and np.isfinite(last["fund"]) else "–"})
    parts = [*head, "## Since the first decision", _table(pd.DataFrame(rows))]
    rows = []
    for b in BOOKS:
        leads = pd.DataFrame({k: monthly_lead(v, b) for k, v in values.items()}).dropna(how="all")
        if len(leads):
            p = pooled(leads)
            rows.append({"book": b, "complete months": p["months"], "markets": p["markets"], "lead a year": pct(p["a year"]),
                         "t": "–" if np.isnan(p["t"]) else f"{p['t']:.1f}", "worth this many separate markets": "–" if np.isnan(p["worth"]) else f"{p['worth']:.1f}"})
    if rows:
        parts += ["## All markets together, against each market's own companies", _table(pd.DataFrame(rows)),
                  "t above 2 would be good evidence, above 3 strong. Before 6 complete months no t is shown: it would only invite conclusions."]
    return "\n\n".join(parts) + "\n"


