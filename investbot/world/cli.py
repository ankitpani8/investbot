"""``python main.py world check|run|report``."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone

import pandas as pd

from investbot.world import book, prices
from investbot.world.markets import countries, symbols

NOTHING_DUE = 3


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _say(exc: Exception) -> str:
    return str(exc) if isinstance(exc, ValueError) else f"{type(exc).__name__}: {exc}"


def cmd_check(args) -> None:
    """Fetch and rank every market as of now, log nothing."""
    today = pd.Timestamp(_now().date())
    pretend = datetime(today.year, today.month, 5, tzinfo=timezone.utc)  # the last complete month, whatever today is
    bad = 0
    for k, c in countries().items():
        if args.market and k not in args.market:
            continue
        print(f"{c.name}: fetching {len(symbols(k))} companies", flush=True)
        try:
            x = book.decide(c, prices.renew(c, today), pretend)
            print(f"  {len(x['eligible'])} eligible at {x['month_end']}, {len(x['left_out_as_suspicious'])} left out. COMBO: {', '.join(x['COMBO'][:8])} ...")
        except Exception as exc:  # noqa: BLE001 (each market stands alone; the message says what happened)
            bad += 1
            print(f"  NOT READY: {_say(exc)}", flush=True)
    print("Nothing was logged.")
    if bad:
        raise SystemExit(1)


def cmd_run(_args) -> None:
    """The clerk's step: log what is due, then write the report. One market's trouble never stops the others."""
    now, todo, done = _now(), book.due(_now()), 0
    if not todo:
        raise SystemExit(NOTHING_DUE)
    for k in todo:
        c = countries()[k]
        try:
            book.append(book.decide(c, prices.renew(c, pd.Timestamp(now.date())), _now()))
            done += 1
        except Exception as exc:  # noqa: BLE001 (one market's trouble never stops the others)
            print(f"{c.name}: not logged: {_say(exc)}")
    cmd_report(None)
    print(f"World paper: {done} of {len(todo)} markets logged")
    if not done:
        raise SystemExit(1)


def cmd_report(_args) -> None:
    log, values = book.read_log(), {}
    for k, c in countries().items():
        bars = prices.load(c)
        value = None if bars is None else book.replay(c, bars, log)
        if value is not None:
            values[k] = value
    out = book.LOG.with_name("REPORT.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(book.report(values, log, _now().date().isoformat()))


def cmd_world(argv: list[str]) -> None:
    p = argparse.ArgumentParser(prog="main.py world", description="The same rule on paper in 13 countries. Paper only.")
    sub = p.add_subparsers(dest="what", required=True)
    c = sub.add_parser("check", help="fetch and rank every market, log nothing (a few thousand small requests)")
    c.add_argument("--market", action="append", help="only this one, e.g. JP; may be repeated")
    c.set_defaults(run=cmd_check)
    sub.add_parser("run", help="log the markets that are due (days 1 to 10) and write the report; exit 3 when nothing is due").set_defaults(run=cmd_run)
    sub.add_parser("report", help="write docs/paper/world/REPORT.md").set_defaults(run=cmd_report)
    args = p.parse_args(argv)
    args.run(args)
