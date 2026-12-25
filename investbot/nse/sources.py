"""
Public mirrors of NSE's own daily files, fetched with git (no scraping, no API key).

* ``eod2_data``: split/bonus-adjusted daily CSVs of listed names and NSE indices, updated each
  trading day. Drops a name about a year after it stops trading, so it is only the *recent* tail here.
* ``eod2_utils``: a SQLite list of corporate actions (subject and ex-date). Only the data file is read.
* ``bhav_1994_2022``: the raw daily bhavcopies. This is what makes the panel survivorship-free.
* ``bhav_2020_2025``: raw "sec_bhavdata_full" files.

Everything lands under ``~/investbot_data/nse`` (outside the repo). Downloading is a human step.
"""

from __future__ import annotations

import io
import subprocess
import tarfile
import urllib.request
from datetime import date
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
STATIC = ("bhav_1994_2022", "bhav_2020_2025")  # history: cloned once, never pulled


def fetch(data_dir: Path = DATA_DIR) -> None:
    """Clone what is missing (about 2 GB the first time), update the daily sources, unpack archives."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        target = data_dir / name
        if not target.exists():
            subprocess.run(["git", "clone", "--depth", "1", url, str(target)], check=True)
        elif name not in STATIC:
            subprocess.run(["git", "-C", str(target), "fetch", "--depth", "1", "origin"], check=True)
            subprocess.run(["git", "-C", str(target), "reset", "--hard", "origin/HEAD"], check=True)
    unpack(data_dir)


def fetch_iima(data_dir: Path = DATA_DIR, today: date | None = None, months_back: int = 12) -> str:
    """Save the newest monthly file as ``iima_market.csv``; keeps the old copy when the site is unreachable."""
    month = pd.Period(today or date.today(), "M")
    for back in range(months_back):
        url = IIMA.format((month - back).to_timestamp())
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                d = pd.read_csv(io.BytesIO(r.read()))
        except OSError:  # HTTPError (not published yet) and URLError
            continue
        if not {"Date", "WML", "MF", "RF"} <= set(d.columns):
            return f"IIMA file has unexpected columns {list(d.columns)}: kept the old copy"
        d.rename(columns={"Date": "m"})[["m", "WML", "MF", "RF"]].dropna().to_csv(data_dir / "iima_market.csv", index=False)
        return f"IIMA market returns to {d['Date'].iloc[-1]}"
    return "IIMA market returns could not be downloaded: kept the old copy, if any"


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
