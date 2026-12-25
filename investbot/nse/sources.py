"""
Public mirrors of NSE's own daily files, fetched with git (no scraping, no API key).

* ``eod2_data``: split/bonus-adjusted daily CSVs of listed names and NSE indices, updated each
  trading day. Drops a name about a year after it stops trading, so it is only the *recent* tail here.
* ``eod2_utils``: a SQLite list of corporate actions (subject and ex-date). Only the data file is read.
* ``bhav_1994_2022``: the raw daily bhavcopies. This is what makes the panel survivorship-free.
* ``bhav_2020_2025``: raw "sec_bhavdata_full" files.

The mirrors end on 2025-12-31 and ``eod2_data`` is updated by hand every week or two, too late for a month-end
decision. ``fetch_recent`` therefore reads NSE's own daily reports for the time since: the full bhavcopy, the
corporate-action list and the index closes. One request at a time with a pause; each file is asked for once.

Everything lands under ``~/investbot_data/nse`` (outside the repo). Downloading is a human step (or the monthly paper script's).
"""

from __future__ import annotations

import io
import re
import subprocess
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
from datetime import date, timedelta
from pathlib import Path

import pandas as pd

DATA_DIR = Path.home() / "investbot_data" / "nse"

SOURCES = {
    "eod2_data": "https://github.com/BennyThadikaran/eod2_data.git",
    "eod2_utils": "https://github.com/BennyThadikaran/eod2_utils.git",
    "bhav_1994_2022": "https://github.com/gadiyar/NSEBhavcopy.git",
    "bhav_2020_2025": "https://github.com/chartiny/nse-sec-bhavdata-full.git",
}
# Four-factor library of IIM Ahmedabad (Agarwalla, Jacob and Varma, 2013): the full-market return, monthly
IIMA = ("https://faculty.iima.ac.in/iffm/Indian-Fama-French-Momentum/DATA/"
        "{:%Y-%m}_FourFactors_and_Market_Returns_Monthly_SurvivorshipBiasAdjusted.csv")
NSE = "https://nsearchives.nseindia.com"
RECENT_FROM = date(2026, 1, 1)  # the day after the raw mirrors end
PAUSE_SECONDS, ACTION_DAYS, SETTLED_DAYS, TRIES = 1.5, 45, 4, 3
STATIC = ("bhav_1994_2022", "bhav_2020_2025")  # history: cloned once, never pulled


def fetch(data_dir: Path = DATA_DIR, skip_static: bool = False) -> None:
    """Clone what is missing (about 2 GB the first time), update the daily sources, unpack archives.

    ``skip_static``: the old raw files have already been turned into parquet, so they need not be cloned again.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if skip_static and name in STATIC:
            continue
        target = data_dir / name
        if not target.exists():
            subprocess.run(["git", "clone", "--depth", "1", url, str(target)], check=True)
        elif name not in STATIC:
            subprocess.run(["git", "-C", str(target), "fetch", "--depth", "1", "origin"], check=True)
            subprocess.run(["git", "-C", str(target), "reset", "--hard", "origin/HEAD"], check=True)
    if not skip_static:
        unpack(data_dir)


def _get(url: str) -> bytes | None:
    """The body, or None when the file does not exist. Any other failure raises: a block is not a holiday."""
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64)", "Accept": "*/*"})
    for attempt in range(TRIES):
        try:
            with urllib.request.urlopen(request, timeout=40) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            if exc.code < 500 or attempt == TRIES - 1:
                raise
        except OSError:
            if attempt == TRIES - 1:
                raise
        finally:
            time.sleep(PAUSE_SECONDS * (1 + 4 * attempt))
    return None


def _is_for(body: bytes | None, day: date) -> bool:
    """NSE answers some closed days with a copy of an earlier session's file, so the date inside is what counts."""
    lines = (body or b"").split(b"\n", 2)
    return len(lines) > 1 and b"SYMBOL" in lines[0] and f"{day:%d-%b-%Y}".lower().encode() in lines[1].lower()


def fetch_recent(data_dir: Path = DATA_DIR, today: date | None = None, get=None, log=print) -> int:
    """Download the daily reports still missing since ``RECENT_FROM``. Returns the number of new sessions.

    Saturdays and Sundays are asked for too (budget and Muhurat sessions). A day without a file is remembered as a
    holiday once it is ``SETTLED_DAYS`` old; before that it is asked for again next time.
    """
    get, today = get or _get, today or date.today()
    folder = data_dir / "bhav_recent"
    folder.mkdir(parents=True, exist_ok=True)
    known = folder / "holidays.txt"
    holidays = set(known.read_text().split()) if known.exists() else set()
    new, day = 0, RECENT_FROM
    while day <= today:
        iso, target = day.isoformat(), folder / f"sec_{day.isoformat()}.csv"
        if iso not in holidays and not target.exists():
            body = get(f"{NSE}/products/content/sec_bhavdata_full_{day:%d%m%Y}.csv")
            if _is_for(body, day):
                target.write_bytes(body)
                new += 1
                if new % 25 == 0:
                    log(f"  downloaded up to {iso}")
                index = get(f"{NSE}/content/indices/ind_close_all_{day:%d%m%Y}.csv")
                if index and b"Index Name" in index[:200]:
                    (folder / f"index_{iso}.csv").write_bytes(index)
            elif (today - day).days >= SETTLED_DAYS:
                holidays.add(iso)
        day += timedelta(days=1)
    known.write_text("\n".join(sorted(holidays)) + "\n")
    _fetch_actions(folder, today, get, log)
    if new:
        log(f"NSE daily reports: {new} new session(s)")
    return new


def _fetch_actions(folder: Path, today: date, get, log) -> None:
    """The corporate-action list ("Bc" file) inside the daily PR zip, for the sessions of the last ``ACTION_DAYS``."""
    missing = 0
    for path in sorted(folder.glob("sec_*.csv")):
        day = date.fromisoformat(path.stem[4:])
        target = folder / f"actions_{day.isoformat()}.csv"
        if target.exists() or (today - day).days > ACTION_DAYS:
            continue
        name = f"PR{day:%d%m%y}.zip"
        body = None
        for where in ("archives/equities/bhavcopy/pr", f"content/historical/EQUITIES/{day:%Y}/{day:%b}".upper().replace(
                "CONTENT/HISTORICAL", "content/historical")):
            body = get(f"{NSE}/{where}/{name}")
            if body:
                break
        try:
            with zipfile.ZipFile(io.BytesIO(body or b"")) as z:
                member = next(n for n in z.namelist() if re.match(r"bc\d+\.csv$", Path(n).name, re.I))
                target.write_bytes(z.read(member))
        except (zipfile.BadZipFile, StopIteration):
            missing += 1
    if missing:
        log(f"NSE corporate-action lists missing for {missing} session(s): splits then rest on the price test")


def recent_actions(folder: Path) -> pd.DataFrame:
    """name, subject, d (ex-date) from the "Bc" files; empty when there are none. Columns by header, else by position."""
    order = ["SERIES", "SYMBOL", "SECURITY", "RECORD_DT", "BC_STRT_DT", "BC_END_DT", "EX_DT", "ND_STRT_DT", "ND_END_DT", "PURPOSE"]
    out = []
    for path in sorted(folder.glob("actions_*.csv")):
        d = pd.read_csv(path, header=None, dtype=str, names=range(12), encoding="latin1", on_bad_lines="skip").iloc[:, :10]
        if d.empty:
            continue
        head = [str(x).strip().upper() for x in d.iloc[0]]
        if "SYMBOL" in head:
            d = d.iloc[1:].set_axis(head, axis=1)
        else:
            d = d.set_axis(order, axis=1)
        if {"SYMBOL", "EX_DT", "PURPOSE"} <= set(d.columns):
            out.append(d[["SYMBOL", "PURPOSE", "EX_DT"]])
    if not out:
        return pd.DataFrame(columns=["name", "subject", "d"])
    a = pd.concat(out).set_axis(["name", "subject", "d"], axis=1)
    a["name"], a["subject"] = a["name"].str.strip(), a["subject"].str.strip()
    a["d"] = pd.to_datetime(a["d"].str.strip(), dayfirst=True, errors="coerce", format="mixed")
    return a[a["d"].notna() & a["subject"].notna()].drop_duplicates().reset_index(drop=True)


def fetch_iima(data_dir: Path = DATA_DIR, today: date | None = None, months_back: int = 12) -> str:
    """Save the newest monthly file as ``iima_market.csv``; keeps the old copy when the site is unreachable.

    For a month not published yet the site answers with a web page and status 200, so the content decides, not the status.
    """
    month, target = pd.Period(today or date.today(), "M"), data_dir / "iima_market.csv"
    for back in range(months_back):
        url = IIMA.format((month - back).to_timestamp())
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                body = r.read()
        except OSError:  # HTTPError (not published yet) and URLError
            continue
        header = body.split(b"\n", 1)[0].decode("latin-1").replace('"', "")
        if not {"Date", "WML", "MF", "RF"} <= {c.strip() for c in header.split(",")}:
            continue
        d = pd.read_csv(io.BytesIO(body)).rename(columns={"Date": "m"})[["m", "WML", "MF", "RF"]].dropna()
        d.to_csv(target.with_suffix(".tmp"), index=False)
        target.with_suffix(".tmp").replace(target)
        return f"IIMA market returns to {d['m'].iloc[-1]}"
    if not target.exists():
        raise ValueError(f"no market history: none of the last {months_back} monthly files could be read from "
                         f"{IIMA.format(month.to_timestamp())}")
    return "IIMA market returns could not be downloaded: kept the old copy"


def unpack(data_dir: Path) -> None:
    """Extract the yearly archives of ``bhav_1994_2022`` once, refusing unsafe members."""
    out = data_dir / "bhav_1994_2022_csv"
    if out.exists():
        return
    tmp = out.with_suffix(".tmp")
    tmp.mkdir(exist_ok=True)
    for archive in sorted((data_dir / "bhav_1994_2022").rglob("*.tar.bz2")):
        with tarfile.open(archive) as tar:
            tar.extractall(tmp, filter="data")
    tmp.rename(out)


def raw_files(data_dir: Path = DATA_DIR) -> dict[str, list[Path]]:
    return {
        "nse": sorted((data_dir / "bhav_1994_2022_csv").rglob("*.[cC][sS][vV]")),
        "sec": sorted((data_dir / "bhav_2020_2025").rglob("*.[cC][sS][vV]")),
    }


def recent_files(data_dir: Path = DATA_DIR) -> list[Path]:
    return sorted((data_dir / "bhav_recent").glob("sec_*.csv"))
