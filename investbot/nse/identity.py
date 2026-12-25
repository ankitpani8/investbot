"""
Which symbols are the same company, and which securities are company shares.

A symbol change leaves two half-histories. They are joined when
1. the new symbol's first PREVCLOSE equals the last close of exactly one symbol that stopped trading in the
   12 days before (NSE carries the previous close over to the new symbol), or
2. both carried the same ISIN and their date ranges do not overlap.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

MAX_GAP_DAYS = 12
_NOT_COMPANY = re.compile(
    r"-RE\d*$|BEES|ETF|IETF|NIFTY|SENSEX|LIQUID|GSEC|GILT|^(N100|M50|M100|QGOLD.*|.*GOLD(SHARE|ADD|1|360|CASE)?)$"
    r"|^UTI(US|SUN|MAST)|MIDCAP|SMALLCAP|DVR$|CASE$|MFGROW$|MFDIV$|^MASTERSH|^GOLDBND$"
)
_GOLD_COMPANIES = {"SKYGOLD", "SHANTIGOLD"}


def link_symbols(symbols: pd.DataFrame) -> dict[str, str]:
    """{symbol: root}. ``symbols``: symbol, first, last, prevclose0, close_last, isins (list)."""
    s = symbols.sort_values("last").reset_index(drop=True)
    last, first = s["last"].to_numpy("datetime64[D]"), s["first"].to_numpy("datetime64[D]")
    end, parent = last.max(), {}
    for i in range(len(s)):
        lo = np.searchsorted(last, first[i] - np.timedelta64(MAX_GAP_DAYS, "D"), "left")
        hi = np.searchsorted(last, min(first[i], end), "left")
        p0 = s["prevclose0"].iat[i]
        if hi <= lo or not p0 > 0:
            continue
        hit = np.flatnonzero(np.abs(s["close_last"].to_numpy(float)[lo:hi] - p0) < 0.011) + lo
        if len(hit) == 1:
            parent[s["symbol"].iat[i]] = s["symbol"].iat[hit[0]]
    by_isin: dict[str, list[int]] = {}
    for i, isins in enumerate(s["isins"]):
        for isin in isins if isins is not None else ():
            if isinstance(isin, str) and isin.startswith("IN"):
                by_isin.setdefault(isin, []).append(i)
    for rows in by_isin.values():
        rows = sorted(rows, key=lambda i: first[i])
        for a, b in zip(rows, rows[1:]):
            if last[a] < first[b]:
                parent.setdefault(s["symbol"].iat[b], s["symbol"].iat[a])

    def root(x: str) -> str:
        seen = set()
        while x in parent and x not in seen:
            seen.add(x)
            x = parent[x]
        return x

    return {x: root(x) for x in s["symbol"]}


def is_company_share(symbol: str, isin: str | None) -> bool:
    """Ordinary shares only. ISIN ``INE`` + issuer + ``01`` is an equity share; without one, by name."""
    if _NOT_COMPANY.search(symbol) and symbol not in _GOLD_COMPANIES:
        return False
    if isinstance(isin, str) and isin:
        return isin.startswith("INE") and isin[7:9] == "01"
    return True
