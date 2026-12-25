"""Raw bhavcopy CSVs -> one deduplicated parquet: a row per (symbol, session), equity series only."""

from __future__ import annotations

import re
from collections.abc import Iterable
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import duckdb
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

SERIES = {"EQ", "BE", "BZ"}  # main board: rolling, trade-to-trade, non-compliant. SME boards are left out
COLUMNS = ["symbol", "series", "open", "high", "low", "close", "prevclose", "qty", "value", "isin", "date", "src"]
_NSE = {
    "SYMBOL": "symbol", "SERIES": "series", "OPEN": "open", "HIGH": "high", "LOW": "low", "CLOSE": "close",
    "PREVCLOSE": "prevclose", "TOTTRDQTY": "qty", "TOTTRDVAL": "value", "ISIN": "isin",
}
_SEC = {
    "SYMBOL": "symbol", "SERIES": "series", "OPEN_PRICE": "open", "HIGH_PRICE": "high", "LOW_PRICE": "low",
    "CLOSE_PRICE": "close", "PREV_CLOSE": "prevclose", "TTL_TRD_QNTY": "qty", "TURNOVER_LACS": "value",
}
_NUM = ["open", "high", "low", "close", "prevclose", "qty", "value"]


def _clean(d: pd.DataFrame, day: pd.Timestamp, src: str) -> pd.DataFrame:
    for c in ("symbol", "series"):
        d[c] = d[c].astype(str).str.strip()
    d = d[d["series"].isin(SERIES)].copy()
    for c in _NUM:
        d[c] = pd.to_numeric(d[c], errors="coerce").astype("float64")
    d["isin"] = d["isin"].astype("string").str.strip() if "isin" in d else pd.Series(pd.NA, d.index, "string")
    d["date"], d["src"] = day, src
    return d.loc[d["close"] > 0, COLUMNS]


def read_nse(path: Path) -> pd.DataFrame | str:
    """An original ``cmDDMMMYYYYbhav.csv``. The date is in the name. Returns a reason when unusable."""
    m = re.search(r"CM(\d\d)([A-Z]{3})(\d{4})", path.name.upper())
    if not m:
        return "file name"
    try:
        d = pd.read_csv(path, encoding="latin1", on_bad_lines="skip")
    except Exception as exc:  # a corrupt file is reported, not fatal
        return f"unreadable: {type(exc).__name__}"
    d = d.rename(columns=lambda c: _NSE.get(str(c).strip(), c))
    if not {"symbol", "series", *_NUM} <= set(d.columns):
        return "columns"
    return _clean(d, pd.to_datetime("".join(m.groups()), format="%d%b%Y"), "nse")


def read_sec(path: Path) -> pd.DataFrame | str:
    """A ``sec_bhavdata_full`` file. The mirror repeats the last session on holidays: those are refused."""
    m = re.search(r"(\d{4}-\d\d-\d\d)", path.name)
    if not m:
        return "file name"
    try:
        d = pd.read_csv(path, skipinitialspace=True)
    except Exception as exc:
        return f"unreadable: {type(exc).__name__}"
    d.columns = [str(c).strip() for c in d.columns]
    if "DATE1" not in d or not set(_SEC) <= set(d.columns) or d.empty:
        return "columns"
    day = pd.to_datetime(str(d["DATE1"].iloc[0]).strip(), format="%d-%b-%Y")
    if day != pd.Timestamp(m[1]):
        return "holiday copy of another session"
    d = d.rename(columns=_SEC)
    d["value"] = pd.to_numeric(d["value"], errors="coerce") * 1e5
    return _clean(d, day, "sec")


def _read(job: tuple[str, Path]) -> pd.DataFrame | str:
    return (read_nse if job[0] == "nse" else read_sec)(job[1])


def build_raw(files: dict[str, Iterable[Path]], out: Path, workers: int = 2) -> dict[str, int]:
    """Stream every file into ``out``; returns {reason: count} for the files that were skipped."""
    jobs = [(src, p) for src, paths in files.items() for p in paths]
    # not "tmp_": DuckDB's COPY uses tmp_<name> itself when <name> exists, so a second build would destroy its own input
    tmp, skipped, writer, batch = out.with_name("parts_" + out.name), {}, None, []

    def flush() -> None:
        nonlocal writer
        if not batch:
            return
        table = pa.Table.from_pandas(pd.concat(batch, ignore_index=True), preserve_index=False)
        writer = writer or pq.ParquetWriter(tmp, table.schema)
        writer.write_table(table.cast(writer.schema))
        batch.clear()

    with ProcessPoolExecutor(workers) as pool:
        for d in pool.map(_read, jobs, chunksize=40):
            if isinstance(d, str):
                skipped[d] = skipped.get(d, 0) + 1
                continue
            batch.append(d)
            if len(batch) >= 200:
                flush()
    flush()
    if writer is None:
        raise ValueError("no usable bhavcopy file was found")
    writer.close()
    con = duckdb.connect()
    con.execute(f"set memory_limit='2GB'; set threads=2; set temp_directory='{out.parent / 'duckdb_tmp'}'")
    # one row per symbol and session: the original file wins over the mirror, then the busiest series
    con.execute(f"""
        copy (select date::date as date, symbol, series, open::float as open, high::float as high, low::float as low,
                     close, prevclose, qty::float as qty, value::float as value, isin
              from '{tmp}'
              qualify row_number() over (partition by symbol, date order by src, value desc nulls last, series) = 1
              order by symbol, date) to '{out}'""")
    tmp.unlink()
    return skipped
