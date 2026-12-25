"""Universe filter and the five pre-registered signals (docs/research/PREREG_slow_factors.md)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from investbot.slow.features import MIN_HISTORY
from investbot.slow.portfolio import real_value
from investbot.slow.settings import S

FLOORS = {"ALL": S["universe"]["floor_all"], "LIQ": S["universe"]["floor_liq"]}  # median daily traded value, 2026 rupees
SIGNALS = ("MOM", "MOMVOL", "HI52", "LOWVOL", "COMBO")
MIN_PRICE, MIN_TRADED = S["universe"]["min_price"], S["universe"]["min_days_traded"]
W = S["signals"]["combo_momvol_weight"]


def in_universe(months: pd.DataFrame, floor: float) -> pd.Series:
    return (
        months["ser"].isin(["EQ", "BE"]) & (months["raw"] >= MIN_PRICE) & (months["age"] >= MIN_HISTORY)
        & (months["traded"] >= MIN_TRADED) & (real_value(months["tv_126"].to_numpy(), months["m"]) >= floor)
        & months["mom_12_1"].notna() & (months["vol_252"] > 0)
    )


def add_signals(u: pd.DataFrame) -> pd.DataFrame:
    """Signals for rows already restricted to the universe (COMBO ranks within it)."""
    u = u.assign(MOM=u["mom_12_1"], MOMVOL=u["mom_12_1"] / u["vol_252"], HI52=u["hi52"], LOWVOL=-u["vol_252"])
    by = u.groupby("m")
    return u.assign(COMBO=W * by["MOMVOL"].rank(pct=True) + (1 - W) * by["LOWVOL"].rank(pct=True))


def rank_lists(u: pd.DataFrame, signal: str, roots: np.ndarray) -> dict[pd.Timestamp, np.ndarray]:
    """month-end -> company column indices, best first. Ties break by symbol, so runs are reproducible."""
    x = u.loc[u[signal].notna(), ["m", "root", signal]].sort_values(["m", signal, "root"], ascending=[True, False, True])
    col = np.searchsorted(roots, x["root"].to_numpy(str))
    cuts = np.flatnonzero(np.r_[True, x["m"].to_numpy()[1:] != x["m"].to_numpy()[:-1]])
    return dict(zip(x["m"].iloc[cuts], np.split(col, cuts[1:])))
