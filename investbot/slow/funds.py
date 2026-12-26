"""
Our books against every Indian equity fund since 2006, closed ones included (docs/research/PREREG_improve.md, part D).

Pure except ``month_navs``, which reads the AMFI history (github.com/captn3m0/historical-mf-data, funds.db).
"""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

GROWTH = re.compile(r"growth|cumulative", re.I)
OUT = re.compile(r"index|\betf\b|exchange traded|bees|nifty|sensex|dividend|idcw|bonus|institutional|fof|fund of fund|overseas|global|gold|arbitrage", re.I)
LEAST_MONTHS, CORRELATION, BETA = 36, 0.75, (0.5, 1.5)


def month_navs(db: Path) -> pd.DataFrame:
    """month x scheme: the last NAV of each month, growth options that aren't index funds by name."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    names = pd.read_sql("select scheme_code as code, scheme_name as name from schemes", con)
    keep = names[names["name"].str.contains(GROWTH) & ~names["name"].str.contains(OUT)]
    parts = []
    for i in range(0, len(keep), 500):
        codes = ",".join(str(int(x)) for x in keep["code"].iloc[i:i + 500])
        parts.append(pd.read_sql(f"select scheme_code as code, substr(date, 1, 7) as m, max(date) as d, nav from nav where scheme_code in ({codes}) and nav > 0 group by 1, 2", con))
    con.close()
    d = pd.concat(parts, ignore_index=True)
    grid = d.pivot(index="m", columns="code", values="nav").sort_index()
    grid.columns = [f"{names.set_index('code')['name'][c]} [{c}]" for c in grid.columns]
    return grid


def equity_only(navs: pd.DataFrame, market: pd.Series) -> pd.DataFrame:
    """Monthly returns of the funds that behave like Indian equity funds. A jump beyond 60% in a month is a bad record."""
    r = navs / navs.shift() - 1
    r = r.where(r.abs() < 0.6)
    m = market.reindex(r.index)
    n = r.notna().sum()
    r = r.loc[:, n >= LEAST_MONTHS]
    beta = r.apply(lambda x: x.cov(m) / m[x.notna()].var())
    ok = (r.corrwith(m) > CORRELATION) & beta.between(*BETA)
    return r.loc[:, ok]


def one_each(r: pd.DataFrame) -> pd.DataFrame:
    """One series per fund: direct and regular plans, and copies, move together almost exactly; the longer record stays."""
    key = [re.sub(r"\W+", " ", re.sub(r"direct|regular|retail|standard|plan|option|growth|cumulative|\[.*\]| - ", " ", c, flags=re.I)).strip().lower() for c in r.columns]
    order = pd.DataFrame({"c": r.columns, "k": key, "n": r.notna().sum().to_numpy()}).sort_values(["k", "n"], ascending=[True, False], kind="stable")
    return r[order.drop_duplicates("k")["c"]]


def window(r: pd.DataFrame, end: str, years: int) -> pd.Series:
    """Yearly return of every fund with a full record over the ``years`` up to month ``end``."""
    first = str(pd.Period(end) - 12 * years + 1)
    x = r.loc[first:end]
    x = x.loc[:, x.notna().all()]
    return (1 + x).prod() ** (1 / years) - 1 if len(x) == 12 * years else pd.Series(dtype=float)


def place(funds: pd.Series, own: float) -> float:
    """Share of the funds that did worse."""
    return float((funds < own).mean())


def repeat(r: pd.DataFrame, years: int, top: float = 0.2) -> dict:
    """How often a top-fifth fund is in the top fifth over the next span. Funds that closed count as not repeating."""
    last = pd.Period(r.index[-1])
    again, n, spans = 0, 0, 0
    for y in range(2006 + years, last.year - years + (last.month == 12)):
        a, b = window(r, f"{y}-12", years), window(r, f"{y + years}-12", years)
        if len(a) < 50 or not len(b):
            continue
        best, later = a.index[a >= a.quantile(1 - top)], b.index[b >= b.quantile(1 - top)]
        again, n, spans = again + len(best.intersection(later)), n + len(best), spans + 1
    return {"years": years, "spans": spans, "top funds": n, "still top": again / n}


def chase(r: pd.DataFrame, years: int = 3, count: int = 10, first: int = 2009) -> pd.Series:
    """Each January the ``count`` best funds of the last ``years``, equal money, no tax or exit load. A fund that closes hands its money to the others."""
    out = []
    for y in range(first + years, pd.Period(r.index[-1]).year + 1):
        best = window(r, f"{y - 1}-12", years).nlargest(count).index
        x = r.loc[f"{y}-01":f"{y}-12", best]
        value = (1 + x.fillna(0)).cumprod().where(x.notna())
        level = value.mean(axis=1)
        out.append(level / level.shift(fill_value=1.0) - 1)
    return pd.concat(out)
