"""
Quarterly results as the companies filed them with NSE (XBRL), dated by the minute they became public. The raw material for value and profit growth.

``results_filings.csv`` lists the filings (symbol, broadcast_ts, url). ``collect`` reads them one by one, slowly, and keeps only the figures: it can be stopped
and started at will. Nothing here decides anything; a study needs its own PREREG first.
"""

from __future__ import annotations

import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections.abc import Callable
from pathlib import Path

import pandas as pd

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
LARGEST, SAVE_EVERY = 12_000_000, 200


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
    urllib.request.urlretrieve(LIST, tmp)  # noqa: S310 (https, fixed address)
    d = pd.read_csv(tmp, usecols=["symbol", "broadcast_ts", "listing", "url"], dtype=str).dropna().drop_duplicates()
    d.to_csv(folder / "results_filings.csv", index=False)
    tmp.unlink()


def fetch(name: str) -> bytes | None:
    request = urllib.request.Request(HOST + name, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)", "Accept": "*/*"})
    try:
        with urllib.request.urlopen(request, timeout=40) as r:
            return r.read(LARGEST + 1)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return None
        raise


def collect(folder: Path, minutes: float, wanted: set[str] | None = None, get: Callable[[str], bytes | None] = fetch, pause: float = 0.7,
            log=print, clock=time.monotonic, sleep=time.sleep) -> dict:
    """Work through the list, newest first, for at most ``minutes``. ``wanted``: symbols; None takes all."""
    todo = pd.read_csv(folder / "results_filings.csv", usecols=["symbol", "broadcast_ts", "url"], dtype=str).dropna()
    todo = todo.assign(file=todo["url"].str.rsplit("/", n=1).str[-1]).drop_duplicates("file").sort_values("broadcast_ts", ascending=False)
    if wanted is not None:
        todo = todo[todo["symbol"].isin(wanted)]
    out = folder / "results.csv"
    done = set(pd.read_csv(out, usecols=["file"], dtype=str)["file"]) if out.exists() else set()
    left = todo[~todo["file"].isin(done)]
    end, rows, failed, n = clock() + 60 * minutes, [], 0, 0

    def save() -> None:
        if rows:
            pd.DataFrame(rows, columns=COLUMNS).to_csv(out, mode="a", header=not out.exists(), index=False)
            rows.clear()

    for x in left.itertuples():
        if clock() >= end:
            break
        row = {"file": x.file, "symbol": x.symbol, "public_at": x.broadcast_ts, "status": "ok"}
        try:
            body = get(x.file)
            failed = 0
            if body is None or len(body) > LARGEST:
                row["status"] = "missing" if body is None else "too large"
            else:
                row.update(parse(body))
        except (ValueError, ET.ParseError) as exc:
            row["status"] = f"unreadable: {type(exc).__name__}"
        except OSError as exc:  # network or a refusal: not the file's fault, so it is tried again next time
            failed += 1
            if failed >= 5:
                log(f"stopped: NSE did not answer five times in a row ({exc})")
                break
            sleep(30 * failed)
            continue
        rows.append(row)
        n += 1
        if len(rows) >= SAVE_EVERY:
            save()
            log(f"{len(done) + n:,} of {len(todo):,} filings read")
        sleep(pause)
    save()
    return {"read now": n, "read in all": len(done) + n, "listed": len(todo)}
