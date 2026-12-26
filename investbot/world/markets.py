"""Markets and their companies. Adding a market is configuration, not code."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Country:
    code: str
    name: str
    region: str
    suffix: str
    unit: float
    usd: float
    cost: float
    fund: str


@lru_cache(maxsize=1)
def countries() -> dict[str, Country]:
    raw = yaml.safe_load((ROOT / "config" / "world.yaml").read_text())
    return {k: Country(k, **v) for k, v in raw.items()}


@lru_cache(maxsize=1)
def companies() -> pd.DataFrame:
    """market, symbol, name, sector. Frozen on 2026-12-26 from FinanceDatabase (MIT licence, Jeroen Bouma).

    ``left_out.csv`` is what a person reading that list crossed out before the first decision: listed funds, preference shares, second share classes.
    """
    here = Path(__file__)
    c, out = (pd.read_csv(here.with_name(f), keep_default_na=False) for f in ("companies.csv", "left_out.csv"))
    return c[~c["symbol"].isin(out["symbol"])].reset_index(drop=True)


def symbols(code: str) -> list[str]:
    c = companies()
    return c.loc[c["market"] == code, "symbol"].tolist()
