"""Paths and the build steps behind ``python main.py universe``. The only module here that knows the folder layout."""

from __future__ import annotations

import os
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from investbot.nse import panel, raw, sources
from investbot.nse.adjust import SPECIAL_DIVIDEND
from investbot.slow import features, settings

# In git on purpose: the commit date proves each paper decision was made before its outcome was known.
DECISIONS = Path(__file__).resolve().parents[2] / "docs" / "paper" / "decisions.jsonl"
MIN_NAMES = 100  # a session with fewer names is a stray file, not a trading day

TRADING_COLUMNS = ["root", "m", "c", "raw", "ser", "traded", "exec_open", "ended", "locked", "age", "tv_126", *features.SLOW]


class Store:
    def __init__(self, folder: Path = sources.DATA_DIR):
        self.folder = folder
        self.history = folder / "raw_history.parquet"  # the mirrors, built once
        self.raw, self.reference = folder / "raw.parquet", folder / "reference.parquet"
        self.recent = folder / "bhav_recent"
        self.panel, self.months_file = folder / "panel.parquet", folder / "months.parquet"
        self.decisions = DECISIONS

    def _connect(self) -> duckdb.DuckDBPyConnection:
        con = duckdb.connect()
        con.execute(f"set memory_limit='2GB'; set threads=2; set temp_directory='{self.folder / 'duckdb_tmp'}'")
        return con

    def build(self, fetch: bool = True, log=print) -> None:
        if os.environ.get("INVESTBOT_AGENT") and self.folder == sources.DATA_DIR:
            raise ValueError("agents may read the shared panel but not rebuild it")
        if fetch:
            sources.fetch(self.folder, skip_static=self.history.exists())
            sources.fetch_recent(self.folder, log=log)
            log(sources.fetch_iima(self.folder))
        if not self.history.exists():
            log(f"raw files skipped: {raw.build_raw(sources.raw_files(self.folder), self.history)}")
        self._join_recent(log)
        panel.build_reference(self.folder / "eod2_data", self.reference)
        log(panel.build_panel(
            self.raw, self.reference, self.folder / "eod2_utils/src/actions/db/main.db",
            self.folder / "eod2_data/isin_symbol_map.json", self.panel, recent=sources.recent_actions(self.recent),
        ))
        months = self.build_months()
        log(f"{len(months):,} company-months to {months['m'].max():%Y-%m-%d}")

    def _join_recent(self, log) -> None:
        """``raw.parquet`` = history plus NSE's own reports since. History wins on a day both have."""
        files, new = sources.recent_files(self.folder), self.folder / "raw_recent.parquet"
        parts = [str(self.history)]
        if files:
            skipped = raw.build_raw({"sec": files}, new)
            if skipped:
                log(f"recent files skipped: {skipped}")
            parts.append(str(new))
        self._connect().execute(f"""
            copy (select * exclude (file_row_number, filename) from read_parquet({parts}, filename=true, file_row_number=true)
                  qualify row_number() over (partition by symbol, date order by filename = '{new}') = 1
                  order by symbol, date) to '{self.raw}'""")

    def opens_on(self, day: pd.Timestamp) -> pd.Series:
        """Adjusted open per company on one session."""
        d = self._connect().execute(f"select root, o from '{self.panel}' where d = ?", [day]).df()
        return d.set_index("root")["o"].astype(float)

    def sessions(self) -> pd.DatetimeIndex:
        return pd.DatetimeIndex(self._connect().execute(
            f"select d from '{self.panel}' group by d having count(*) >= {MIN_NAMES} order by d").df()["d"])

    def breadth(self) -> pd.Series:
        """Companies priced per session."""
        d = self._connect().execute(
            f"select d, count(*) n from '{self.panel}' group by d having count(*) >= {MIN_NAMES} order by d").df()
        return d.set_index("d")["n"]

    def _sample(self, ends: pd.DatetimeIndex, columns: list[str] | None = None, chunk: int = 300) -> pd.DataFrame:
        """Every company's features and next open at the given sessions."""
        con, sessions = self._connect(), self.sessions()
        roots = con.execute(f"select distinct root from '{self.panel}' order by 1").df()["root"].tolist()
        out = []
        for i in range(0, len(roots), chunk):
            con.register("r", pd.DataFrame({"root": roots[i:i + chunk]}))
            d = con.execute(f"select p.* from '{self.panel}' p join r using (root) order by root, d").df()
            d = d[d["d"].isin(sessions)]
            rows = [features.company_months(g, sessions, ends) for _, g in d.groupby("root", sort=False)]
            out += [x if columns is None else x[columns] for x in rows]
        return pd.concat(out, ignore_index=True)

    def build_months(self, chunk: int = 300) -> pd.DataFrame:
        months = self._sample(features.month_ends(self.sessions()), chunk=chunk)
        months.to_parquet(self.months_file)
        self._made_with().write_text(settings.fingerprint(settings.S, ("signals",)))
        return months

    def weeks(self, first: str) -> pd.DataFrame:
        """The month frame's trading columns and signal inputs at every week-end from ``first``. Built on each call."""
        ends = features.week_ends(self.sessions())
        return self.sample(ends[ends >= pd.Timestamp(first)])

    def sample(self, dates: pd.DatetimeIndex) -> pd.DataFrame:
        """The same columns at any sessions."""
        return self._sample(dates, TRADING_COLUMNS)

    def symbols(self) -> pd.Series:
        """symbol -> company (the latest one to use it)."""
        d = self._connect().execute(f"select symbol, arg_max(root, d) as root from '{self.panel}' group by 1").df()
        return d.set_index("symbol")["root"]

    def dividends(self) -> pd.DataFrame:
        """root, d (ex-date), amount per adjusted share, regular. Special ones above 8% are already in the prices: ``amount`` 0."""
        a = panel.load_actions(self.folder / "eod2_utils/src/actions/db/main.db", sources.recent_actions(self.recent))
        a = a[a["dividend"] > 0].assign(root=a["name"].map(self.symbols())).dropna(subset=["root"])
        a = a.groupby(["root", "d"], as_index=False)["dividend"].max()
        con = self._connect()
        con.register("a", a.astype({"d": "datetime64[us]"}))
        out = con.execute(f"select a.root, a.d, a.dividend, p.raw, p.c from a asof join '{self.panel}' p on a.root = p.root and a.d > p.d").df()
        share = out["dividend"] / out["raw"]
        out["amount"] = np.where(share <= SPECIAL_DIVIDEND, share * out["c"], 0.0)
        return out[["root", "d", "amount"]].sort_values(["d", "root"], ignore_index=True)

    def filings(self) -> pd.DataFrame:
        """root, at: when each results filing reached the exchange (extra/results_filings.csv: symbol, broadcast_ts, ...)."""
        f = pd.read_csv(self.folder / "extra" / "results_filings.csv", usecols=["symbol", "broadcast_ts"])
        f = pd.DataFrame({"root": f["symbol"].astype(str).map(self.symbols()), "at": pd.to_datetime(f["broadcast_ts"], errors="coerce")})
        return f.dropna().drop_duplicates(ignore_index=True)

    def closes(self, first: str) -> pd.DataFrame:
        """Session x company adjusted closes, NaN on days without a trade."""
        d = self._connect().execute(f"select root, d, c from '{self.panel}' where d >= ?", [pd.Timestamp(first)]).df()
        grid = d.pivot(index="d", columns="root", values="c")
        return grid[grid.index.isin(self.sessions())]

    def deliveries(self) -> pd.DataFrame:
        """root, d, v, delivered since October 2019, from the reference set's own files."""
        d = self._connect().execute(f"""
            select upper(regexp_extract(filename, '([^/]+)[.]csv$', 1)) as symbol, Date::timestamp as d, Volume::double as v, DLV_QTY::double as delivered
            from read_csv('{self.folder}/eod2_data/daily/*.csv', filename=true, union_by_name=true, all_varchar=true)
            where Date >= '2019-09-30' and nullif(DLV_QTY, '') is not null and Volume::double > 0
              and DLV_QTY::double <= Volume::double""").df()
        last = self._connect().execute(f"select root, arg_max(symbol, d) as symbol from '{self.panel}' group by 1").df().set_index("symbol")["root"]
        last = last[~last.index.duplicated()]
        return d.assign(root=d["symbol"].map(last)).dropna(subset=["root"]).sort_values(["root", "d"], ignore_index=True)[["root", "d", "v", "delivered"]]

    def _made_with(self) -> Path:
        return self.months_file.with_suffix(".settings")

    def months(self) -> pd.DataFrame:
        """The monthly table, rebuilt first when the signal settings are not the ones it was made with."""
        stamp, now = self._made_with(), settings.fingerprint(settings.S, ("signals",))
        made = stamp.read_text() if stamp.exists() else settings.fingerprint(settings.DEFAULTS, ("signals",))
        if made != now and self.months_file.exists():
            if os.environ.get("INVESTBOT_AGENT") and self.folder == sources.DATA_DIR:
                raise ValueError("agents may not rebuild the shared monthly table for other signal settings")
            print("Signal settings changed: rebuilding the monthly table (a few minutes)")
            return self.build_months()
        return pd.read_parquet(self.months_file)

    def index_level(self, name: str) -> pd.Series:
        """Daily close of an NSE index file, e.g. ``nifty 500`` (price index, no dividends)."""
        d = pd.read_csv(self.folder / "eod2_data" / "daily" / f"{name}.csv", usecols=["Date", "Close"], parse_dates=["Date"])
        level = d.set_index("Date")["Close"].sort_index()
        late = {}
        for path in sorted(self.recent.glob("index_*.csv")):
            day = pd.Timestamp(path.stem[6:])
            if day > level.index[-1]:
                x = pd.read_csv(path)
                x.columns = [str(c).strip() for c in x.columns]
                hit = x[x["Index Name"].str.strip().str.lower() == name]
                if len(hit):
                    late[day] = float(hit["Closing Index Value"].iloc[0])
        return pd.concat([level, pd.Series(late, dtype=float)]) if late else level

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

    def market_daily(self, weights: pd.DataFrame) -> pd.Series:
        """Daily return of the market series; ``weights`` from ``overlays.month_weights`` (root, m2, w)."""
        con = self._connect()
        con.register("w", weights.assign(ym=weights["m2"].dt.strftime("%Y-%m"))[["root", "ym", "w"]])
        d = con.execute(f"""
            with r as (select root, d, c / lag(c) over (partition by root order by d) - 1 as ret from '{self.panel}')
            select r.d, sum(w.w * greatest(least(r.ret, 0.5), -0.5)) / sum(w.w) as ret
            from r join w on r.root = w.root and strftime(r.d, '%Y-%m') = w.ym
            where r.ret is not null group by r.d order by r.d""").df()
        return d.set_index("d")["ret"].astype(float)

    def alternative_signals(self) -> pd.DataFrame:
        """Month-end momentum over other windows and 126-day volatility, for the sensitivity table (root, month)."""
        return self._connect().execute(f"""
            with r as (select root, d, c, c / lag(c) over (partition by root order by d) - 1 as ret from '{self.panel}'),
            f as (select root, d, lag(c, 21) over w / lag(c, 126) over w - 1 as mom_6_1,
                         lag(c, 21) over w / lag(c, 189) over w - 1 as mom_9_1, c / lag(c, 252) over w - 1 as mom_12_0,
                         stddev_samp(ret) over (partition by root order by d rows between 125 preceding and current row) as vol_126
                  from r window w as (partition by root order by d))
            select root, strftime(d, '%Y-%m') as ym, mom_6_1, mom_9_1, mom_12_0, vol_126 from f
            qualify row_number() over (partition by root, strftime(d, '%Y-%m') order by d desc) = 1""").df()

    def etf_months(self, symbol: str) -> pd.Series:
        """Month-end closes of an exchange-traded fund from NSE's own files, unadjusted."""
        return self._connect().execute(f"""
            select strftime(date, '%Y-%m') as ym, arg_max(close, date) as c from '{self.raw}' where symbol = ? group by 1 order by 1""",
            [symbol]).df().set_index("ym")["c"].astype(float)

    def daily(self, roots: list[str], first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
        """Adjusted and raw closes of some companies between two sessions, both included."""
        return self._connect().execute(f"""
            select root, d, c, raw from '{self.panel}' where d between ? and ? and root in (select unnest(?)) order by root, d""",
            [first, last, list(roots)]).df()
