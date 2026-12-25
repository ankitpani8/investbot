"""Raw parquet + corporate actions + adjusted recent tail -> ``panel.parquet`` (one row per company and session)."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from investbot.nse import adjust, identity

PANEL_COLUMNS = ["root", "symbol", "d", "o", "h", "l", "c", "raw", "v", "tv", "ser"]
_FLOAT32 = ["o", "h", "l", "raw", "v", "tv"]


def _connect(folder: Path) -> duckdb.DuckDBPyConnection:
    con = duckdb.connect()
    con.execute(f"set memory_limit='2GB'; set threads=2; set temp_directory='{folder / 'duckdb_tmp'}'")
    return con


def build_reference(eod2_data: Path, out: Path) -> None:
    """The adjusted daily CSVs of listed names as one parquet (index files, with a space, and SME skipped).

    The source deletes a name about a year after it stops trading. Rows of names that have vanished since the
    previous build are carried over, otherwise survivorship bias would creep back in from 2027 on.
    """
    writer, tmp, seen = None, out.with_name("tmp_" + out.name), set()
    for path in sorted((eod2_data / "daily").glob("*.csv")):
        if " " in path.stem or path.stem.endswith("_sme"):
            continue
        d = pd.read_csv(path, usecols=["Date", "Open", "High", "Low", "Close", "Volume", "Series"], parse_dates=["Date"])
        d = d[d["Close"] > 0]
        table = pa.table({
            "f": [path.stem.upper()] * len(d), "d": pa.array(d["Date"].dt.date, pa.date32()),
            **{a: d[b].to_numpy("float64") for a, b in zip("ohlcv", ["Open", "High", "Low", "Close", "Volume"])},
            "ser": pa.array(d["Series"].astype(str).tolist(), pa.string()),
        })
        writer = writer or pq.ParquetWriter(tmp, table.schema)
        writer.write_table(table)
        seen.add(path.stem.upper())
    if writer is None:
        raise ValueError(f"no daily files in {eod2_data / 'daily'}")
    if out.exists():
        old = pq.read_table(out).cast(writer.schema)
        gone = pa.array([f not in seen for f in old["f"].to_pylist()])
        writer.write_table(old.filter(gone))
    writer.close()
    tmp.replace(out)


def load_actions(main_db: Path, recent: pd.DataFrame | None = None) -> pd.DataFrame:
    """name, d (ex-date, IST), k, scheme, dividend: splits, bonuses, schemes and rupee dividends."""
    con = sqlite3.connect(f"file:{main_db}?mode=ro", uri=True)
    a = pd.read_sql("select name, subject, exDate from Actions join Stocks on id = stock_id", con).dropna()
    con.close()
    a["d"] = (pd.to_datetime(a["exDate"], unit="s") + pd.Timedelta(minutes=330)).dt.normalize()
    if recent is not None and len(recent):  # newer than the database; a repeated entry is harmless
        a = pd.concat([a, recent[["name", "subject", "d"]]], ignore_index=True)
    a["k"] = a["subject"].map(adjust.subject_factor)
    a["scheme"] = a["subject"].map(adjust.is_scheme)
    a["dividend"] = a["subject"].map(adjust.subject_dividend)
    return a.loc[(a["k"] > 1.02) | a["scheme"] | (a["dividend"] > 0), ["name", "d", "k", "scheme", "dividend"]]


def _match_reference(con, raw: Path, ref: Path, symbols: pd.DataFrame) -> dict[str, str]:
    """root -> file name in the reference set: same last symbol, else same close and volume on the last day both have."""
    names = set(con.execute(f"select distinct f from '{ref}'").df()["f"])
    last_symbol = symbols.sort_values("last").groupby("root")["symbol"].last()
    out = {r: s for r, s in last_symbol.items() if s in names}
    con.register("u", pd.DataFrame({"f": sorted(names - set(out.values()))}, dtype="object"))
    left = [(r, s) for r, s in last_symbol.items() if r not in out]
    con.register("m", pd.DataFrame(left, columns=["root", "symbol"], dtype="object"))
    hit = con.execute(f"""
        with t as (select max(date) d from '{raw}' where date in (select distinct d from '{ref}')),
        a as (select m.root, close c, qty v from '{raw}' join m using (symbol) where date = (select d from t)),
        b as (select f, c, v from '{ref}' join u using (f) where d = (select d from t))
        select root, f from a join b on abs(a.v - b.v) <= greatest(1, a.v * 1e-6) and a.v > 50""").df()
    hit = hit[~hit["root"].duplicated(keep=False) & ~hit["f"].duplicated(keep=False)]
    out.update(zip(hit["root"], hit["f"]))
    return out


def adjust_company(g: pd.DataFrame, ref: pd.DataFrame | None, actions) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(panel rows, factor events) of one company. ``g`` and ``ref`` are sorted by date."""
    d = g["date"].to_numpy("datetime64[D]")
    c, o = g["close"].to_numpy(float), g["open"].to_numpy(float)
    reference = None
    if ref is not None:
        ref = ref[~ref["d"].duplicated()]
        reference = pd.Series(ref["c"].to_numpy(), index=ref["d"].to_numpy("datetime64[D]")).reindex(d).to_numpy()
    k, src = adjust.detect_factors(d, o, c, actions, reference)
    div = adjust.back_adjust(k)
    root = g["root"].iat[0]
    out = pd.DataFrame({
        "root": root, "symbol": g["symbol"].to_numpy(), "d": d, "o": np.where(o > 0, o, c) / div,
        "h": np.maximum(np.nan_to_num(g["high"].to_numpy(float)), c) / div, "l": g["low"].to_numpy(float) / div,
        "c": c / div, "raw": c, "v": g["qty"].to_numpy(float) * div, "tv": g["value"].to_numpy(float),
        "ser": g["series"].to_numpy(),
    })
    hit = np.flatnonzero(src != "")
    events = pd.DataFrame({"root": root, "d": d[hit], "k": k[hit], "source": src[hit]})
    if ref is None or not (ref["d"].to_numpy("datetime64[D]") == d[-1]).any():
        return out, events
    tail = ref[ref["d"].to_numpy("datetime64[D]") > d[-1]]
    if tail.empty:
        return out, events
    base = float(ref.loc[ref["d"].to_numpy("datetime64[D]") == d[-1], "c"].iat[0])
    tc = tail["c"].to_numpy(float)
    gap = tail["o"].to_numpy(float) / np.r_[base, tc[:-1]]
    # demergers and consolidations the reference leaves in
    kt = np.where(((gap < 0.75) | (gap > adjust.RISE)) & (tc > adjust.MIN_PRICE), 1 / gap, 1.0)
    s = c[-1] / base * np.cumprod(kt)
    more = pd.DataFrame({
        "root": root, "symbol": g["symbol"].iat[-1], "d": tail["d"].to_numpy("datetime64[D]"),
        **{x: tail[x].to_numpy(float) * s for x in "ohlc"}, "raw": tc, "v": tail["v"].to_numpy(float) / s,
        "tv": tc * tail["v"].to_numpy(float), "ser": tail["ser"].to_numpy(),
    })
    j = np.flatnonzero(kt != 1)
    tail_events = pd.DataFrame({"root": root, "d": more["d"].to_numpy()[j], "k": kt[j], "source": "tail"})
    return pd.concat([out, more], ignore_index=True), pd.concat([events, tail_events], ignore_index=True)


def build_panel(
    raw: Path, ref: Path, main_db: Path, isin_map: Path, out: Path, chunk: int = 250, recent: pd.DataFrame | None = None
) -> dict:
    """Write ``out`` and ``events.parquet`` next to it. Returns counts for the CLI to print."""
    con = _connect(out.parent)
    s = con.execute(f"""
        select symbol, min(date) as first, max(date) as last, arg_min(prevclose, date) as prevclose0,
               arg_max(close, date) as close_last, list(distinct isin) as isins, arg_max(isin, date) as isin
        from '{raw}' group by symbol""").df()
    s["root"] = s["symbol"].map(identity.link_symbols(s))
    sym2isin = json.loads(isin_map.read_text())["sym2isin"]
    s["isin"] = [i if isinstance(i, str) else sym2isin.get(x) for x, i in zip(s["symbol"], s["isin"])]
    s = s[[identity.is_company_share(x, i) for x, i in zip(s["symbol"], s["isin"])]]
    con.register("s", s[["symbol", "root"]])
    files = _match_reference(con, raw, ref, s)

    a = load_actions(main_db, recent)
    root_of = dict(zip(s["symbol"], s["root"])) | {f: r for r, f in files.items()}
    a["root"] = a["name"].map(root_of)
    actions = {
        r: list(zip(g["d"].to_numpy("datetime64[D]"), g["k"], g["scheme"], g["dividend"]))
        for r, g in a.dropna(subset=["root"]).sort_values("d").groupby("root")
    }

    writer, events, roots = None, [], sorted(s["root"].unique())

    def write(t: pd.DataFrame) -> None:
        nonlocal writer
        t = t[PANEL_COLUMNS].astype({x: "float32" for x in _FLOAT32}).assign(d=t["d"].astype("datetime64[ms]"))
        table = pa.Table.from_pandas(t, preserve_index=False)
        writer = writer or pq.ParquetWriter(out, table.schema)
        writer.write_table(table.cast(writer.schema))

    for i in range(0, len(roots), chunk):
        part = roots[i:i + chunk]
        con.register("r", pd.DataFrame({"root": part, "f": [files.get(x, "") for x in part]}))
        d = con.execute(f"""
            select s.root, x.* from '{raw}' x join s using (symbol) join r on r.root = s.root
            qualify row_number() over (partition by s.root, x.date order by x.value desc nulls last) = 1
            order by s.root, x.date""").df()
        e = con.execute(f"select r.root, e.* exclude (f) from '{ref}' e join r on e.f = r.f order by 1, e.d").df()
        refs = dict(tuple(e.groupby("root")))
        done = [adjust_company(g, refs.get(x), actions.get(x)) for x, g in d.groupby("root", sort=False)]
        write(pd.concat([p for p, _ in done], ignore_index=True))
        events += [ev for _, ev in done if len(ev)]

    # companies first listed after the raw files end: the reference is their whole history
    known = set(files.values())
    fresh = con.execute(f"""select f, min(d) d0 from '{ref}' group by f having min(d) > (select max(date) from '{raw}')""").df()
    fresh = [f for f in fresh["f"] if f not in known and identity.is_company_share(f, sym2isin.get(f))]
    if fresh:
        con.register("n", pd.DataFrame({"f": fresh}))
        write(con.execute(f"""select f as root, f as symbol, d, o, h, l, c, c as raw, v, c * v as tv, ser
                              from '{ref}' join n using (f) order by f, d""").df())
    writer.close()
    ev = pd.concat(events, ignore_index=True)
    ev.to_parquet(out.with_name("events.parquet"))
    return {
        "companies": len(roots) + len(fresh), "symbols": len(s), "still listed": len(files) + len(fresh),
        "adjustments": len(ev), "listed since the raw files end": len(fresh),
    }
