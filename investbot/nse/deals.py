"""
NSE's bulk and block deals of the day, kept from 2026-12 on. The exchange's file holds only the latest session, so a day not fetched is a day lost
here (NSE's website keeps the history behind a browser). Collected now, tested once there is enough of it: nothing reads this for a decision.
"""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from investbot.nse import sources

URL = "https://nsearchives.nseindia.com/content/equities/{kind}.csv"
KINDS = ("bulk", "block")
NAMES = {"Date": "d", "Symbol": "symbol", "Client Name": "client", "Buy/Sell": "side", "Quantity Traded": "quantity"}


def parse(body: bytes, kind: str) -> pd.DataFrame:
    """d, symbol, client, side, quantity, price, kind. Raises when it isn't the deals file."""
    d = pd.read_csv(io.BytesIO(body), dtype=str, skipinitialspace=True)
    d.columns = [str(c).strip().replace(" / ", "/", 1) if str(c).startswith("Buy") else str(c).strip() for c in d.columns]  # the archive writes "Buy / Sell "
    price = next((c for c in d.columns if c.startswith("Trade Price")), None)
    if price is None or not set(NAMES) <= set(d.columns):
        raise ValueError(f"{kind}.csv has other columns than expected")
    d = d.rename(columns={**NAMES, price: "price"})[[*NAMES.values(), "price"]].dropna(subset=["symbol", "side"])
    d["d"] = pd.to_datetime(d["d"].str.strip(), format="%d-%b-%Y")
    for c in ("quantity", "price"):
        d[c] = pd.to_numeric(d[c].str.replace(",", ""), errors="coerce")
    return d.assign(kind=kind, side=d["side"].str.strip().str.upper(), symbol=d["symbol"].str.strip()).dropna(subset=["d"])


def collect(folder: Path = sources.DATA_DIR, get: Callable[[str], bytes | None] = sources._get) -> str:
    """Save each kind under its own session's date (on a holiday that is the last session again, and nothing changes)."""
    out, said = folder / "deals", []
    out.mkdir(parents=True, exist_ok=True)
    for kind in KINDS:
        body = get(URL.format(kind=kind))
        if not body:
            said.append(f"{kind}: no answer")
            continue
        try:
            d = parse(body, kind)
        except (ValueError, KeyError) as exc:
            said.append(f"{kind}: {exc}")
            continue
        for day, g in d.groupby("d"):
            g.to_csv(out / f"{day:%Y-%m-%d}_{kind}.csv", index=False)
        said.append(f"{kind}: {len(d)} deals of {d['d'].max():%Y-%m-%d}" if len(d) else f"{kind}: none")
    return "; ".join(said)


def history(folder: Path = sources.DATA_DIR) -> pd.DataFrame:
    """The archive since 2004 (deals_history/nse_<kind>_deals_2004_2026.csv, saved from NSE's website) and the days collected since."""
    old = pd.concat([parse((folder / "deals_history" / f"nse_{k}_deals_2004_2026.csv").read_bytes(), k) for k in KINDS], ignore_index=True)
    new = [pd.read_csv(f, parse_dates=["d"]) for f in sorted((folder / "deals").glob("*.csv"))]
    new = [x[x["d"] > old["d"].max()] for x in new]
    return pd.concat([old, *[x for x in new if len(x)]], ignore_index=True)
