"""
Quarterly results as the companies filed them with NSE (XBRL), dated by the minute they became public. The raw material for value and profit growth.

Three steps, so the slow one is done once:

1. ``results_filings.csv`` lists the filings (symbol, broadcast_ts, url).
2. ``collect`` downloads the originals into ``filings.db``, compressed. Whatever is in there stays there: stop it, close the window or lose the network at will,
   and the same command goes on from that point. Only whole files count; a block page or half a file is tried again, never written off at once.
3. ``figures`` reads the originals into ``results.csv``. No network, so a better reader costs minutes and not another night.

Nothing here decides anything; a study needs its own PREREG first.
"""

from __future__ import annotations

import csv
import fcntl
import os
import shutil
import sqlite3
import threading
import time
import xml.etree.ElementTree as ET
import zlib
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from pathlib import Path

import pandas as pd
import requests

LIST = "https://raw.githubusercontent.com/kreeshpatel/nifty-satvik/main/data/xbrl_raw/manifest.csv"  # someone else's list of NSE's links, 2018-05 to 2026-11
HOST = "https://nsearchives.nseindia.com/corporate/xbrl/"
FIELDS = {  # ours: NSE's names, the first one present counts
    "revenue": ("RevenueFromOperations", "InterestEarned", "Income"),
    "income": ("Income",),
    "finance_costs": ("FinanceCosts",),
    "depreciation": ("DepreciationDepletionAndAmortisationExpense",),
    "pbt": ("ProfitBeforeTax", "ProfitLossFromOrdinaryActivitiesBeforeTax"),
    "profit": ("ProfitOrLossAttributableToOwnersOfParent", "ProfitLossForPeriod", "ProfitLossForThePeriod"),
    "eps": ("BasicEarningsLossPerShareFromContinuingAndDiscontinuedOperations", "BasicEarningsPerShareAfterExtraordinaryItems", "BasicEarningsLossPerShareFromContinuingOperations"),
    "share_capital": ("PaidUpValueOfEquityShareCapital",),
    "face_value": ("FaceValueOfEquityShareCapital",),
    "equity": ("EquityAttributableToOwnersOfParent", "Equity"),
}
TEXT = {"start": "DateOfStartOfReportingPeriod", "end": "DateOfEndOfReportingPeriod", "nature": "NatureOfReportStandaloneConsolidated"}
COLUMNS = ["file", "symbol", "public_at", "status", *TEXT, *FIELDS]
LARGEST = 12_000_000
BATCH, WORKERS, EVERY = 30, 3, 0.4  # saved after every batch; at most three at a time and one new request per 0.4 seconds
SLOWEST, LONGEST_WAIT, GIVE_UP = 3.2, 900, 10  # seconds between requests, seconds of waiting, refusals in a row
TIMEOUT, IDLE = (10, 12), 5  # seconds to connect and to answer (0.4 is usual); a connection unused for longer than IDLE is not trusted
TRIES = 3  # for a file that is missing or broken


class Refused(OSError):
    """NSE answered, but not with the file: we are asking too much, or something changed. (Any other OSError is our own network.)"""


def parse(body: bytes) -> dict:
    """The figures of the reported quarter: the shortest period in the file, the latest one if two are equally short."""
    if b"<!DOCTYPE" in body[:2000] or b"<!ENTITY" in body[:5000]:
        raise ValueError("a document type inside")  # results never have one; it is how XML files do harm
    root = ET.fromstring(body)
    values: dict[str, dict[str, str]] = {}
    for x in root:
        ref = x.get("contextRef")
        if ref and x.text and x.text.strip():
            values.setdefault(ref, {}).setdefault(x.tag.rsplit("}", 1)[-1], x.text.strip())
    periods = []
    for ref, v in values.items():
        a, b = (pd.to_datetime(v.get(TEXT[k]), errors="coerce") for k in ("start", "end"))
        if pd.notna(a) and pd.notna(b) and b > a:
            periods.append(((b - a).days, -b.value, ref))
    if not periods:
        raise ValueError("no reporting period")
    v = values[min(periods)[2]]
    out = {k: v.get(name) for k, name in TEXT.items()}
    for k, names in FIELDS.items():
        out[k] = pd.to_numeric(next((v[n] for n in names if n in v), None), errors="coerce")
    if pd.isna(out["equity"]):  # balance-sheet items stand at a date, in a context of their own
        out["equity"] = next((pd.to_numeric(w[n], errors="coerce") for n in FIELDS["equity"] for w in values.values() if n in w and TEXT["start"] not in w), float("nan"))
    return out


def fetch_list(folder: Path) -> None:
    """The list of filings, once. Only NSE's own files are read afterwards."""
    folder.mkdir(parents=True, exist_ok=True)
    tmp = folder / "list.tmp"
    r = requests.get(LIST, timeout=120)
    r.raise_for_status()
    tmp.write_bytes(r.content)
    d = pd.read_csv(tmp, usecols=["symbol", "broadcast_ts", "listing", "url"], dtype=str).dropna().drop_duplicates()
    d.to_csv(tmp, index=False)
    tmp.replace(folder / "results_filings.csv")  # whole or not at all


def _listed(folder: Path, wanted: set[str] | None) -> pd.DataFrame:
    d = pd.read_csv(folder / "results_filings.csv", usecols=["symbol", "broadcast_ts", "url"], dtype=str).dropna()
    d = d.assign(file=d["url"].str.rsplit("/", n=1).str[-1]).drop_duplicates("file").sort_values("broadcast_ts", ascending=False)
    d = d[d["file"].str.fullmatch(r"[\w.\-]+")]  # it is someone else's list: plain file names only
    return d if wanted is None else d[d["symbol"].isin(wanted)]


_mine = threading.local()


def _session() -> requests.Session:
    s = requests.Session()
    s.headers.update({"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)", "Accept": "*/*"})
    return s


def fetch(name: str) -> bytes | None:
    """The file, or None if NSE says there is none. Each worker keeps one connection open.

    A connection left idle can die without a word, and the next request on it then hangs. So an idle one is replaced, and a hang gets one more go on a new one.
    """
    for last in (False, True):
        if last or time.monotonic() - getattr(_mine, "used", float("-inf")) > IDLE:
            if hasattr(_mine, "session"):
                _mine.session.close()
            _mine.session = _session()
        try:
            return _ask(name)
        except Refused:
            raise
        except OSError:
            if last:
                raise
        finally:
            _mine.used = time.monotonic()


def _ask(name: str) -> bytes | None:
    with _mine.session.get(HOST + name, timeout=TIMEOUT, stream=True) as r:
        if r.status_code == 404:
            return None
        if r.status_code != 200:
            raise Refused(f"NSE answered {r.status_code}")
        body = b""
        for part in r.iter_content(1 << 16):
            body += part
            if len(body) > LARGEST:
                break
    if any(x in body[:1000].lower() for x in (b"<html", b"<!doctype html")):
        raise Refused("NSE sent a web page instead of the file")
    return body


def _status(body: bytes | None) -> str:
    if body is None:
        return "missing"
    if len(body) > LARGEST:
        return "too large"
    if b"<!DOCTYPE" in body[:2000] or b"<!ENTITY" in body[:5000]:
        return "ok"  # whole, but ``parse`` will refuse it
    try:
        ET.fromstring(body)
    except ET.ParseError:
        return "broken"
    return "ok"


def _open(folder: Path) -> sqlite3.Connection:
    db = sqlite3.connect(folder / "filings.db", timeout=60)
    db.execute("pragma journal_mode=wal")
    db.execute("create table if not exists raw (file text primary key, symbol text, public_at text, status text, tries int, body blob)")
    return db


@contextmanager
def _alone(folder: Path):
    with open(folder / "filings.lock", "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)  # the system lets go of it by itself if we are killed
        except OSError:
            raise ValueError("another window is already collecting filings") from None
        yield


def _left(db: sqlite3.Connection, todo: pd.DataFrame) -> pd.DataFrame:
    settled = {x for (x,) in db.execute("select file from raw where status in ('ok', 'too large') or tries >= ?", (TRIES,))}
    return todo[~todo["file"].isin(settled)]


def progress(folder: Path, wanted: set[str] | None = None) -> dict:
    todo = _listed(folder, wanted)
    with closing(_open(folder)) as db:
        kinds = dict(db.execute("select status, count(*) from raw group by status"))
        return {"listed": len(todo), "left": len(_left(db, todo)), "saved": kinds.get("ok", 0), "missing": kinds.get("missing", 0),
                "broken": kinds.get("broken", 0), "too large": kinds.get("too large", 0)}


def collect(folder: Path, minutes: float, wanted: set[str] | None = None, get: Callable[[str], bytes | None] = fetch, every: float = EVERY,
            log=print, clock=time.monotonic, sleep=time.sleep) -> dict:
    """Download what is not here yet, newest first, for at most ``minutes``. ``wanted``: symbols; None takes all."""
    if shutil.disk_usage(folder).free < 2e9:
        raise ValueError("less than 2 GB free on the disk")
    todo = _listed(folder, wanted)

    def ask(name: str):
        try:
            return get(name)
        except OSError as exc:  # includes everything ``requests`` raises
            return exc

    with _alone(folder), closing(_open(folder)) as db, ThreadPoolExecutor(WORKERS) as pool:
        start = said = clock()
        end, usual, done, trouble, refusals, calm, before = start + 60 * minutes, every, 0, 0, 0, 0, 0
        queue: deque = deque()
        while clock() < end:
            if not queue:
                queue.extend(_left(db, todo).itertuples())  # again for those that were missing or broken, up to TRIES
                if not queue:
                    break
            batch = [queue.popleft() for _ in range(min(1 if trouble else BATCH, len(queue)))]  # after trouble: knock with one
            asked = []
            for x in batch:
                asked.append(pool.submit(ask, x.file))
                sleep(every)
            answers = [a.result() for a in asked]
            if all(a is None for a in answers) and (trouble or len(batch) == BATCH):  # not thirty missing files: the archive has moved
                answers = [Refused("NSE says that none of these files exists; the archive may have moved")] * len(batch)
            errors = [a for a in answers if isinstance(a, OSError)]
            good = [(x, a) for x, a in zip(batch, answers) if not isinstance(a, OSError)]
            with db:  # one transaction: all of the batch or none of it
                for x, body in good:
                    status = _status(body)
                    db.execute("insert into raw values (?, ?, ?, ?, 1, ?) on conflict (file) do update set status = excluded.status, tries = tries + 1, body = excluded.body",
                               (x.file, x.symbol, x.broadcast_ts, status, zlib.compress(body, 9) if status in ("ok", "broken") else None))
            done += len(good)
            queue.extend(x for x, a in zip(batch, answers) if isinstance(a, OSError))  # to the back: one bad file must not hold up the rest
            if errors and len(errors) <= len(batch) // 3 and not any(isinstance(e, Refused) for e in errors):
                every, calm = max(every, min(2 * every, 2 * usual)), 0  # a few slow answers: ease off a little, but don't stop
            elif errors:
                trouble, calm = trouble + 1, 0
                if any(isinstance(e, Refused) for e in errors):
                    refusals += 1
                    every = min(SLOWEST, 2 * every)  # faster again only after a long calm
                    if refusals >= GIVE_UP:
                        log(f"stopped: NSE refused {GIVE_UP} times in a row ({errors[-1]}). Everything so far is saved; try again tomorrow.")
                        break
                wait = min(LONGEST_WAIT, 30 * 2 ** (trouble - 1), max(0.0, end - clock()))
                log(f"no luck ({str(errors[-1])[:120]}); trying again in {wait:.0f} seconds")
                sleep(wait)
            else:
                trouble = refusals = 0
                calm += 1
                if calm % 20 == 0:
                    every = max(usual, every / 2)
            if clock() - said >= 120 or done == len(batch):
                now, left = clock(), len(_left(db, todo))
                pace = (done - before) / max(now - said, 1e-9)  # since the last line, so a slowdown shows
                said, before = now, done
                log(f"{len(todo) - left:,} of {len(todo):,} filings here, {60 * pace:.0f} a minute" + (f", about {left / pace / 3600:.1f} hours to go" if pace else ""))
    return {"downloaded now": done, **progress(folder, wanted)}


def figures(folder: Path) -> dict:
    """``filings.db`` to ``results.csv``, one filing in memory at a time."""
    tmp, n, bad = folder / "results.tmp", 0, 0
    with closing(_open(folder)) as db, open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, COLUMNS)
        w.writeheader()
        for file, symbol, public_at, status, body in db.execute("select file, symbol, public_at, status, body from raw order by public_at, file"):
            row = {"file": file, "symbol": symbol, "public_at": public_at, "status": status}
            if status == "ok":
                try:
                    row.update({k: "" if pd.isna(v) else v for k, v in parse(zlib.decompress(body)).items()})
                except (ValueError, ET.ParseError) as exc:
                    row["status"] = f"unreadable: {exc}"
            bad += row["status"] != "ok"
            n += 1
            w.writerow(row)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(folder / "results.csv")
    return {"filings": n, "without figures": bad}
