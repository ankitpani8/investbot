"""Paths and the build steps behind ``python main.py universe``. The only module here that knows the folder layout."""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from investbot.nse import panel, raw, sources
from investbot.slow import features

# In git on purpose: the commit date proves each paper decision was made before its outcome was known.
DECISIONS = Path(__file__).resolve().parents[2] / "docs" / "paper" / "decisions.jsonl"
MIN_NAMES = 100  # a session with fewer names is a stray file, not a trading day


class Store:
    def __init__(self, folder: Path = sources.DATA_DIR):
        self.folder = folder
        self.raw, self.reference = folder / "raw.parquet", folder / "reference.parquet"
        self.panel, self.months_file = folder / "panel.parquet", folder / "months.parquet"
        self.decisions = DECISIONS

    def _connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect()
        con.execute(f"set memory_limit='2GB'; set threads=2; set temp_directory='{self.folder / 'duckdb_tmp'}'")
        return con

    def build(self, fetch: bool = True, log=print) -> None:
        if fetch:
            sources.fetch(self.folder)
            log(sources.fetch_iima(self.folder))
        if not self.raw.exists():
            log(f"raw files skipped: {raw.build_raw(sources.raw_files(self.folder), self.raw)}")
        panel.build_reference(self.folder / "eod2_data", self.reference)
        log(panel.build_panel(
            self.raw, self.reference, self.folder / "eod2_utils/src/actions/db/main.db",
            self.folder / "eod2_data/isin_symbol_map.json", self.panel,
        ))
        months = self.build_months()
        log(f"{len(months):,} company-months to {months['m'].max():%Y-%m-%d}")

    def sessions(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self._connect().execute(
            f"select d from '{self.panel}' group by d having count(*) >= {MIN_NAMES} order by d").df()["d"])

    def build_months(self, chunk: int = 300) -> pd.DataFrame:
        con, sessions = self._connect(), self.sessions()
        ends = features.month_ends(sessions)
        roots = con.execute(f"select distinct root from '{self.panel}' order by 1").df()["root"].tolist()
        out = []
        for i in range(0, len(roots), chunk):
            con.register("r", pd.DataFrame({"root": roots[i:i + chunk]}))
            d = con.execute(f"select p.* from '{self.panel}' p join r using (root) order by root, d").df()
            d = d[d["d"].isin(sessions)]
            out += [features.company_months(g, sessions, ends) for _, g in d.groupby("root", sort=False)]
        months = pd.concat(out, ignore_index=True)
        months.to_parquet(self.months_file)
        return months

    def months(self) -> pd.DataFrame:
        return pd.read_parquet(self.months_file)

    def index_level(self, name: str) -> pd.Series:
        """Daily close of an NSE index file, e.g. ``nifty 500`` (price index, no dividends)."""
        d = pd.read_csv(self.folder / "eod2_data" / "daily" / f"{name}.csv", usecols=["Date", "Close"], parse_dates=["Date"])
        return d.set_index("Date")["Close"].sort_index()

    def iima(self) -> pd.DataFrame:
        return pd.read_csv(self.folder / "iima_market.csv", index_col="m")

    def market_level(self, ends: pd.DatetimeIndex) -> pd.Series:
        """Month-end level of the full market: IIMA's survivorship-adjusted return, then NIFTY 500 price returns.

        ``iima_market.csv`` has columns m = YYYY-MM, WML, MF, RF in percent (``sources.fetch_iima``).
        """
        iima = self.iima()
        total = (iima["MF"] + iima["RF"]) / 100
        n500 = self.index_level("nifty 500").reindex(ends, method="ffill")
        level = [100.0]
        for a, b in zip(ends[:-1], ends[1:]):
            r = total.get(f"{b:%Y-%m}", n500[b] / n500[a] - 1)
            level.append(level[-1] * (1 + r))
        return pd.Series(level, ends)
