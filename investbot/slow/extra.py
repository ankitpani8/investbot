"""
Information the price panel leaves out: cash dividends, reactions to results filings, delivered volume (docs/research/PREREG_improve.md).

Pure: frames in, frames out. Each value carries the session from which it was known, and ``as_of`` never looks past the decision day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

CLOSE_HOUR = pd.Timedelta(hours=15, minutes=30)
QUARTER_GAP, FRESH, PAYER_DAYS = 20, 100, 400
DIVIDEND_TAXED_FROM, DIVIDEND_TAX = pd.Timestamp("2020-04-01"), 0.30  # before that the company paid the tax


def first_filings(filings: pd.DataFrame) -> pd.DataFrame:
    """``root``, ``at`` (timestamp). A filing within 20 days of the last kept one is the same quarter again (consolidated, revised)."""
    out = []
    for root, g in filings.sort_values("at").groupby("root", sort=False):
        last = None
        for at in g["at"]:
            if last is None or (at - last).days > QUARTER_GAP:
                out.append((root, at))
            last = at
    return pd.DataFrame(out, columns=["root", "at"])


def reactions(filings: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """Return from 2 sessions before to 1 session after each filing's first trading day, less the median company's.

    ``close``: session x company. ``ready``: the session at whose close the figure is known.
    """
    days, c = close.index, close.to_numpy(float)
    f = first_filings(filings[filings["root"].isin(close.columns)])
    day = f["at"].dt.normalize() + pd.to_timedelta((f["at"] - f["at"].dt.normalize() >= CLOSE_HOUR).astype(int), unit="D")
    j = days.searchsorted(day)
    ok = (j >= 2) & (j + 1 < len(days))
    f, j = f[ok], j[ok]
    col = close.columns.get_indexer(f["root"])
    with np.errstate(invalid="ignore", divide="ignore"):
        move = np.vstack([np.full((3, c.shape[1]), np.nan), c[3:] / c[:-3] - 1])  # move[t] = c[t] / c[t-3] - 1
    middle = pd.DataFrame(move).median(axis=1).to_numpy()
    r = move[j + 1, col] - middle[j + 1]
    return pd.DataFrame({"root": f["root"].to_numpy(), "filed": f["at"].to_numpy(), "ready": days[j + 1], "value": r}).dropna(subset=["value"])


def delivery_change(d: pd.DataFrame) -> pd.Series:
    """Delivered share of volume, last 21 sessions less last 252. One company's ``v`` and ``delivered``, in date order."""
    share = lambda n, least: d["delivered"].rolling(n, min_periods=least).sum() / d["v"].rolling(n, min_periods=least).sum()  # noqa: E731
    return share(21, 15) - share(252, 200)


def as_of(events: pd.DataFrame, days: pd.DatetimeIndex, known: str, value: str | None, oldest: int, dated: str | None = None) -> pd.DataFrame:
    """(root, m, x): each company's newest event known by each day, if its date is at most ``oldest`` days old. ``value`` None gives 1.0."""
    e = events.assign(k=pd.to_datetime(events[known]), dated=pd.to_datetime(events[dated or known]), x=1.0 if value is None else events[value])
    e = e[["root", "k", "dated", "x"]].sort_values("k")
    out = []
    for m in days:
        now = e[(e["k"] <= m) & (e["k"] >= m - pd.Timedelta(days=oldest + 40))].drop_duplicates("root", keep="last")
        now = now[(m - now["dated"].dt.normalize()).dt.days <= oldest]
        out.append(pd.DataFrame({"root": now["root"].to_numpy(), "m": m, "x": now["x"].to_numpy()}))
    return pd.concat(out, ignore_index=True)


def income_grid(dividends: pd.DataFrame, ends: pd.DatetimeIndex, roots: np.ndarray, taxed: bool) -> np.ndarray:
    """Dividend per adjusted share (``root``, ``d``, ``amount``) summed over (previous date, date]."""
    grid = np.zeros((len(ends), len(roots)))
    d = dividends[dividends["root"].isin(roots) & (dividends["d"] > ends[0]) & (dividends["d"] <= ends[-1])]
    net = np.where(taxed & (d["d"] >= DIVIDEND_TAXED_FROM), 1 - DIVIDEND_TAX, 1.0) * d["amount"].to_numpy(float)
    np.add.at(grid, (ends.searchsorted(d["d"]), np.searchsorted(roots, d["root"].to_numpy(str))), net)
    return grid


def long_reversal(close: pd.DataFrame) -> pd.DataFrame:
    """Minus the return from 60 to 12 decisions ago. ``close``: decision month x company."""
    return -(close.shift(12) / close.shift(60) - 1)


def same_month(close: pd.DataFrame, years=(2, 3, 4, 5), least: int = 3) -> pd.DataFrame:
    """Average return of the coming calendar month, 2 to 5 years back."""
    parts = np.stack([(close.shift(12 * y - 1) / close.shift(12 * y) - 1).to_numpy(float) for y in years])
    seen = np.isfinite(parts).sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.nansum(parts, axis=0) / seen
    return pd.DataFrame(np.where(seen >= least, mean, np.nan), close.index, close.columns)


def yearly_yield(dividends: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Dividends with an ex-date in the last 365 days over the price. ``prices``: root, m, c. 0 for those who paid none."""
    out = []
    for m, g in prices.groupby("m"):
        d = dividends[(dividends["d"] <= m) & (dividends["d"] > m - pd.Timedelta(days=365))].groupby("root")["amount"].sum()
        out.append(pd.DataFrame({"root": g["root"].to_numpy(), "m": m, "x": (g["root"].map(d).fillna(0.0) / g["c"]).to_numpy()}))
    return pd.concat(out, ignore_index=True)
