"""
Daily bars of one market: a parquet file per market, renewed from Yahoo through yfinance. Runs once a month on one machine (about 3,900 small requests); agents never call it.

What Yahoo no longer returns stays: a company that is taken off the exchange disappears there, and forgetting it would flatter every result.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd

from investbot.world.markets import Country, symbols

BATCH, PAUSE, YEARS, LEAST_ANSWERED = 100, 3.0, 3, 0.6
COLUMNS = ["symbol", "d", "o", "h", "l", "c", "v"]


def folder() -> Path:
    from investbot.nse.sources import DATA_DIR

    return DATA_DIR.parent / "world"


def yahoo(batch: list[str], start: str) -> pd.DataFrame:
    """Bars adjusted for splits, not for dividends. Long format."""
    import yfinance as yf

    logging.getLogger("yfinance").setLevel(logging.CRITICAL)  # it prints every missing symbol; ``renew`` counts them instead
    d = yf.download(batch, start=start, auto_adjust=False, actions=False, progress=False, threads=4, group_by="ticker")
    if d is None or d.empty:
        return pd.DataFrame(columns=COLUMNS)
    d = d.stack(level=0, future_stack=True).rename_axis(["d", "symbol"]).reset_index()
    d = d.rename(columns={"Open": "o", "High": "h", "Low": "l", "Close": "c", "Volume": "v"})
    d["d"] = pd.to_datetime(d["d"]).dt.tz_localize(None).dt.normalize()
    return d[COLUMNS].dropna(subset=["c"])


def merge(old: pd.DataFrame | None, new: pd.DataFrame) -> pd.DataFrame:
    """The new answer replaces a company's bars; companies without an answer keep what they had."""
    if old is None or old.empty:
        return new.reset_index(drop=True)
    return pd.concat([old[~old["symbol"].isin(new["symbol"].unique())], new], ignore_index=True)


def renew(country: Country, today: pd.Timestamp, get: Callable[[list[str], str], pd.DataFrame] = yahoo, where: Path | None = None,
          pause: float = PAUSE, log=print) -> pd.DataFrame:
    """Fetch, check, save and return one market's bars. Raises when too few companies answered; the old file then stays."""
    names, start = [*symbols(country.code), country.fund], f"{today - pd.DateOffset(years=YEARS):%Y-%m-%d}"
    parts = []
    for i in range(0, len(names), BATCH):
        for attempt in (1, 2, 3):
            try:
                got = get(names[i:i + BATCH], start)
            except Exception as exc:  # network, throttling, or a change at Yahoo: all look alike from here
                log(f"{country.code}: {type(exc).__name__}, try {attempt}")
                got = pd.DataFrame(columns=COLUMNS)
            if len(got):
                break
            time.sleep(pause * 5 * attempt)
        parts.append(got)
        if not len(got) and i == 0:  # nothing for the first hundred: asking for the rest would only make it worse
            raise ValueError(f"{country.name}: Yahoo gave no prices at all")
        time.sleep(pause)
    new = pd.concat([p for p in parts if len(p)], ignore_index=True) if any(len(p) for p in parts) else pd.DataFrame(columns=COLUMNS)
    recent = new[new["d"] > today - pd.Timedelta(days=10)]["symbol"].nunique()
    if recent < LEAST_ANSWERED * len(names):
        raise ValueError(f"{country.name}: prices of the last 10 days for only {recent} of {len(names)} companies")
    file = (where or folder()) / f"{country.code}.parquet"
    file.parent.mkdir(parents=True, exist_ok=True)
    out = merge(pd.read_parquet(file) if file.exists() else None, new).astype({"o": "float64", "h": "float64", "l": "float64", "c": "float64", "v": "float64"})
    tmp = file.with_suffix(".tmp")
    out.to_parquet(tmp, index=False)
    tmp.replace(file)
    return out


def load(country: Country, where: Path | None = None) -> pd.DataFrame | None:
    file = (where or folder()) / f"{country.code}.parquet"
    return pd.read_parquet(file) if file.exists() else None


def sessions(bars: pd.DataFrame) -> pd.DatetimeIndex:
    """Days on which at least a third of the usual number of companies traded."""
    n = bars[bars["v"] > 0].groupby("d").size()
    return pd.DatetimeIndex(n.index[n >= n.rolling(60, min_periods=1).median() / 3])


def suspicious(bars: pd.DataFrame, since: pd.Timestamp) -> set[str]:
    """Companies with a daily close-to-close move above +150% or below -75%: nearly always a split or a unit Yahoo got wrong."""
    b = bars[bars["d"] >= since].sort_values(["symbol", "d"])
    r = b["c"] / b.groupby("symbol")["c"].shift() - 1
    return set(b.loc[(r > 1.5) | (r < -0.75) | ~np.isfinite(b["c"]) | (b["c"] <= 0), "symbol"])
