"""
Walk-forward LightGBM ranker with indicators as features (fixed parameters, no tuning).

Label: cross-sectional percentile rank of the return from the next open to the open after the following
month-end. Features are ranked within each month too, so the model sees relative standing, not levels that
drift over 30 years. ``PURGE_MONTHS`` keeps every training label finished before the first prediction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investbot.slow.features import ML

PARAMS = dict(
    objective="regression", n_estimators=300, learning_rate=0.03, num_leaves=15, min_child_samples=200,
    subsample=0.7, subsample_freq=1, colsample_bytree=0.5, random_state=20261225, n_jobs=2, verbose=-1,
)
FIRST_YEAR, PURGE_MONTHS, MIN_NAMES = 2008, 2, 50


def add_label(months: pd.DataFrame) -> pd.DataFrame:
    """``fwd``: exec_open(next month) / exec_open(this month) - 1; the last close stands in after a delisting."""
    ends = pd.DatetimeIndex(np.sort(months["m"].unique()))
    nxt = pd.Series(ends[1:], index=ends[:-1])
    later = months[["root", "m", "exec_open", "c"]].rename(columns={"m": "m2", "exec_open": "o2", "c": "c2"})
    out = months.assign(m2=months["m"].map(nxt)).merge(later, on=["root", "m2"], how="left")
    return out.assign(fwd=out["o2"].fillna(out["c2"]) / out["exec_open"] - 1)


def training_frame(universe: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    by = universe.groupby("m")
    x = by[ML].rank(pct=True).astype("float32")
    y = by["fwd"].rank(pct=True) - 0.5
    return x, y.where(by["fwd"].transform("count") >= MIN_NAMES)


def walk_forward(universe: pd.DataFrame, first_year: int = FIRST_YEAR) -> tuple[pd.Series, pd.DataFrame]:
    """(out-of-sample score per row of ``universe``, gain importance per refit year)."""
    import lightgbm as lgb

    x, y = training_frame(universe)
    month = universe["m"].dt.year * 12 + universe["m"].dt.month
    score, gains = pd.Series(np.nan, index=universe.index), {}
    for year in range(first_year, int(universe["m"].dt.year.max()) + 1):
        train = (month <= year * 12 + 1 - PURGE_MONTHS) & y.notna()
        test = universe["m"].dt.year == year
        if not test.any() or train.sum() < 5000:
            continue
        model = lgb.LGBMRegressor(**PARAMS).fit(x[train], y[train])
        score[test] = model.predict(x[test])
        g = model.booster_.feature_importance("gain")
        gains[year] = pd.Series(g / g.sum(), index=ML)
    return score, pd.DataFrame(gains)
