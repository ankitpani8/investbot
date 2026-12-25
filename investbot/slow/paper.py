"""
The paper book of the slow-factor sleeve: an append-only decision log, replayed at prices that came later.

A month's rankings are logged once, within ``MAX_AGE_DAYS`` of the month-end, and never rewritten or back-filled.
Orders fill at the open of the first session that starts **after** the log entry was made. So the paper record
holds only what could have been done, whatever happens to the data, the code or our opinions later.

``CHAMPION`` decides the sleeve. The challengers are logged beside it (docs/research/PREREG_ml_v2.md, part 2).
"""

from __future__ import annotations

import json
import os
from dataclasses import replace
from datetime import datetime, time, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from investbot.slow import features, ml, overlays, portfolio, settings, signals

CHAMPION, UNIVERSE = settings.S["paper"]["champion"], settings.S["paper"]["universe"]
STRATEGIES = ("COMBO", "MOMVOL", "MODEL")  # each has its own ranking in the log
BOOKS = (*STRATEGIES, "MOMTREND")  # MOMTREND: MOMVOL's ranking, all in cash after a month-end below the market's 10-month average
_LABELS = {"COMBO": "momentum + low volatility", "MOMVOL": "momentum / volatility", "MODEL": "the model, refitted monthly",
           "MOMTREND": "momentum / volatility, in cash below the 10-month average (watched only)"}
NAMES = {s: f"{'Champion' if s == CHAMPION else 'Challenger'}: {_LABELS[s]}" for s in BOOKS}
MAX_AGE_DAYS = settings.S["paper"]["max_days_late"]
IST, OPENS = timezone(timedelta(hours=5, minutes=30)), time(9, 15)


def last_complete_month(ends: pd.DatetimeIndex, now: datetime) -> pd.Timestamp:
    """Latest month-end of a calendar month that is over in India."""
    today = now.astimezone(IST).date()
    done = [m for m in ends if (m.year, m.month) < (today.year, today.month)]
    if not done:
        raise ValueError("no complete month in the data")
    return done[-1]


def rankings(months: pd.DataFrame, m: pd.Timestamp) -> tuple[dict[str, list], int, pd.Series]:
    """(top ``KEEP_RANK`` per strategy, number of eligible companies, the refitted model's gain shares) at ``m``."""
    known = months[months["m"] <= m]
    labelled = ml.add_label(known, ml.V2["horizon"])
    u = signals.add_signals(labelled[signals.in_universe(labelled, signals.FLOORS[UNIVERSE])].reset_index(drop=True))
    score, gain = ml.fit_latest(u)
    now = u[u["m"] == m].assign(MODEL=score)
    if len(now) < portfolio.KEEP_RANK:
        raise ValueError(f"only {len(now)} companies pass the universe filter on {m:%Y-%m-%d}: check the data")
    top = {}
    for s in STRATEGIES:
        best = now.sort_values([s, "root"], ascending=[False, True]).head(portfolio.KEEP_RANK)
        top[s] = [[r, x] for r, x in zip(best["root"], best["symbol"])]
    return top, len(now), gain


def market_trend(months: pd.DataFrame, m: pd.Timestamp) -> bool:
    """TREND of PREREG_risk_rules.md at ``m``. Logged for a later test on unseen months; it changes no order."""
    known = months[months["m"] <= m]
    ends = pd.DatetimeIndex(np.sort(known["m"].unique()))
    weights = overlays.month_weights(known[signals.in_universe(known, signals.FLOORS["LIQ"])], ends)
    return bool(overlays.trend_on(overlays.market_monthly(known, weights)).iloc[-1])


def make_decision(months: pd.DataFrame, m: pd.Timestamp, now: datetime) -> dict:
    age = (now.astimezone(IST).date() - m.date()).days
    if age > MAX_AGE_DAYS:
        raise ValueError(f"{m:%Y-%m-%d} is {age} days old, more than {MAX_AGE_DAYS}: a late decision would be hindsight")
    top, eligible, gain = rankings(months, m)
    return {
        "month_end": f"{m:%Y-%m-%d}", "logged_at": now.astimezone(timezone.utc).isoformat(timespec="seconds"),
        "universe": UNIVERSE, "eligible": eligible, **top,
        "settings": settings.fingerprint(settings.S), "changed_from_registered": settings.differences(settings.S),
        "market_above_10m_average": market_trend(months, m),
        "model_leans_on": {k: round(float(v), 3) for k, v in gain.nlargest(8).items()},
    }


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def is_logged(log: list[dict], m: pd.Timestamp) -> bool:
    return any(x["month_end"][:7] == f"{m:%Y-%m}" for x in log)


def append(path: Path, record: dict) -> None:
    if os.environ.get("INVESTBOT_AGENT"):
        raise ValueError("agents never write the paper log")
    log = read_log(path)
    if log and record["month_end"][:7] <= log[-1]["month_end"][:7]:
        raise ValueError(f"{record['month_end'][:7]} is already logged (or older than the last entry): the log is append-only")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def fill_day(logged_at: str, sessions: pd.DatetimeIndex) -> pd.Timestamp | None:
    """First session whose opening bell came after the entry was logged; None while it is still to come."""
    at = datetime.fromisoformat(logged_at).astimezone(IST)
    first = at.date() if at.time() < OPENS else at.date() + timedelta(days=1)
    i = sessions.searchsorted(pd.Timestamp(first))
    return sessions[i] if i < len(sessions) else None


def replay(log: list[dict], market: portfolio.Market, sessions: pd.DatetimeIndex, opens_on, strategy: str = CHAMPION,
           cash_rate: dict | None = None) -> portfolio.Run:
    """Paper results from the first logged month to the newest price, whole shares, costs and tax included.

    ``opens_on(day)``: adjusted opens of that session as a Series by company.
    """
    col = {r: i for i, r in enumerate(market.roots)}
    place = {f"{m:%Y-%m}": i for i, m in enumerate(market.ends)}
    ranking = "MOMVOL" if strategy == "MOMTREND" else strategy
    fill, exec_day, ranks = market.fill.copy(), list(market.exec_day), {}
    for x in log:
        t = place[x["month_end"][:7]]
        ranks[market.ends[t]] = np.array([col[r] for r, _ in x[ranking] if r in col], dtype=int)
        day = fill_day(x["logged_at"], sessions)
        fill[t] = np.nan if day is None else opens_on(day).reindex(market.roots).to_numpy(float)
        if day is not None:
            exec_day[t] = day.date()
    m = replace(market, fill=fill, exec_day=exec_day)
    exposure = None if strategy != "MOMTREND" else {
        market.ends[place[x["month_end"][:7]]]: float(x["market_above_10m_average"]) for x in log}
    return portfolio.simulate(m, ranks, f"{min(ranks):%Y-%m-%d}", whole_shares=True, exposure=exposure, cash_rate=cash_rate)


def target_names(log: list[dict], strategy: str = CHAMPION) -> tuple[list[str], list[str], list[str]]:
    """(hold, buy, sell) symbols after the last decision, by replaying the buffer rule over the log.

    Assumes every order fills. The dated, costed version is ``replay``.
    """
    held: list[str] = []
    symbols: dict[str, str] = {}
    before: list[str] = []
    for x in log:
        symbols.update({r: s for r, s in x[strategy]})
        order = [r for r, _ in x[strategy]]
        before = held
        keep = [r for r in held if r in order[:portfolio.KEEP_RANK]]
        held = keep + [r for r in order if r not in keep][:portfolio.N_NAMES - len(keep)]
    name = lambda rs: [symbols[r] for r in rs]  # noqa: E731
    return name(held), name([r for r in held if r not in before]), name([r for r in before if r not in held])


def capacity(months: pd.DataFrame, held: list[str], share: float = 0.10) -> float:
    """Rupees that can follow the book: above this, filling a position in one session takes more than ``share`` of a
    normal day's trading in a quarter of the names. Everyone who follows the sleeve buys the same names the same morning.
    """
    now = months[(months["m"] == months["m"].max()) & months["symbol"].isin(held)]
    return float(portfolio.N_NAMES * share * now["tv_126"].quantile(0.25)) if len(now) else 0.0


def feature_relevance(months: pd.DataFrame, window: int = 36) -> pd.DataFrame:
    """Mean monthly rank IC of each feature with the next month's return on LIQ: last ``window`` months and before."""
    d = ml.add_label(months)
    d = d[signals.in_universe(d, signals.FLOORS[UNIVERSE]) & d["fwd"].notna()]
    ic = d.groupby("m")[[*features.ML, "fwd"]].apply(lambda g: g[features.ML].corrwith(g["fwd"], method="spearman"))
    return pd.DataFrame({"recent": ic.iloc[-window:].mean(), "before": ic.iloc[:-window].mean(),
                         "t_recent": ic.iloc[-window:].mean() / ic.iloc[-window:].std() * window**0.5})
