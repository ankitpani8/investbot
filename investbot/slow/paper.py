"""
The paper book of the slow-factor sleeve: an append-only decision log, replayed through the simulator.

A month's ranking is logged once, within ``MAX_AGE_DAYS`` of the month-end, and never rewritten or back-filled.
That is the whole point: the paper record can contain only what was knowable, whatever happens to the data,
the code or our opinions later.
"""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from investbot.slow import portfolio, signals

STRATEGY, UNIVERSE, SHADOW = "COMBO", "LIQ", "MOMVOL"  # the sleeve, and a second rule logged for comparison
MAX_AGE_DAYS = 10
MIN_PAPER_MONTHS = 12


def last_complete_month(ends: pd.DatetimeIndex, today: date) -> pd.Timestamp:
    """Latest month-end of a calendar month that is over."""
    done = [m for m in ends if (m.year, m.month) < (today.year, today.month)]
    if not done:
        raise ValueError("no complete month in the data")
    return done[-1]


def make_decision(months: pd.DataFrame, m: pd.Timestamp, today: date) -> dict:
    """The ranking (top ``KEEP_RANK``) for month-end ``m``."""
    if (today - m.date()).days > MAX_AGE_DAYS:
        raise ValueError(f"{m:%Y-%m-%d} is more than {MAX_AGE_DAYS} days old: a late decision would be hindsight")
    now = months[months["m"] == m]
    u = signals.add_signals(now[signals.in_universe(now, signals.FLOORS[UNIVERSE])])
    if len(u) < portfolio.KEEP_RANK:
        raise ValueError(f"only {len(u)} companies pass the universe filter on {m:%Y-%m-%d}: check the data")
    record = {"month_end": f"{m:%Y-%m-%d}", "logged_on": today.isoformat(), "universe": UNIVERSE, "eligible": len(u)}
    for s in (STRATEGY, SHADOW):
        top = u.sort_values([s, "root"], ascending=[False, True]).head(portfolio.KEEP_RANK)
        record[s] = [[r, x] for r, x in zip(top["root"], top["symbol"])]
    return record


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def append(path: Path, record: dict) -> None:
    log = read_log(path)
    if log and record["month_end"] <= log[-1]["month_end"]:
        raise ValueError(f"{record['month_end']} is already logged (or older than the last entry): the log is append-only")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(record) + "\n")


def replay(log: list[dict], market: portfolio.Market, strategy: str = STRATEGY) -> portfolio.Run:
    """Paper results since the first logged month, on the simulator's costs and tax."""
    col = {r: i for i, r in enumerate(market.roots)}
    by_month = {f"{m:%Y-%m}": m for m in market.ends}
    ranks = {
        by_month[x["month_end"][:7]]: np.array([col[r] for r, _ in x[strategy] if r in col], dtype=int) for x in log
    }
    return portfolio.simulate(market, ranks, f"{min(ranks):%Y-%m-%d}")


def target_names(log: list[dict], strategy: str = STRATEGY) -> tuple[list[str], list[str], list[str]]:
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
