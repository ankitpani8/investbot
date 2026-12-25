"""
Walk-forward LightGBM ranker with indicators as features (fixed parameters, no tuning).

Label: cross-sectional percentile rank of the return from the next open to the open after the following
month-end. Features are ranked within each month too, so the model sees relative standing, not levels that
drift over 30 years. The purge is the label's horizon plus one month, so every training label is finished before
the first prediction.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investbot.slow.features import ML
from investbot.slow.settings import S

_M = S["model"]

PARAMS = dict(
    objective="regression", n_estimators=_M["trees"], learning_rate=_M["learning_rate"], num_leaves=_M["leaves"],
    min_child_samples=_M["min_rows_per_leaf"], subsample=_M["row_sample"], subsample_freq=1,
    colsample_bytree=_M["feature_sample"], random_state=20261225, n_jobs=2, verbose=-1,
)
FIRST_YEAR, MIN_NAMES = 2008, 50
# Version 2 (docs/research/PREREG_ml_v2.md): a longer label and averaged scores, so that it trades less.
V2 = dict(horizon=_M["horizon_months"], smooth=_M["smooth_months"])


def add_label(months: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """``fwd``: exec_open(``horizon`` months later) / exec_open(this month) - 1.

    Without a fill at the far end its month-end close stands in; without any row there (delisted, or the horizon is
    not over) the last close seen inside the horizon does, but only once the horizon is over.
    """
    ends = pd.DatetimeIndex(np.sort(months["m"].unique()))
    far = pd.Series(ends[horizon:], index=ends[:len(ends) - horizon])
    later = months[["root", "m", "exec_open", "c"]].rename(columns={"m": "m2", "exec_open": "o2", "c": "c2"})
    out = months.assign(m2=months["m"].map(far)).merge(later, on=["root", "m2"], how="left")
    end_price = out["o2"].fillna(out["c2"])
    if horizon > 1:
        place = pd.Series(np.arange(len(ends)), index=ends)
        row = pd.DataFrame({"root": months["root"], "k": months["m"].map(place), "last_c": months["c"]}).sort_values("k")
        want = pd.DataFrame({"root": out["root"], "k": out["m2"].map(place), "i": out.index}).dropna()
        want["k"] = want["k"].astype(row["k"].dtype)
        seen = pd.merge_asof(want.sort_values("k"), row, on="k", by="root").set_index("i")["last_c"]
        end_price = end_price.fillna(seen)
    return out.assign(fwd=end_price / out["exec_open"] - 1)


def training_frame(universe: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    by = universe.groupby("m")
    x = by[ML].rank(pct=True).astype("float32")
    y = by["fwd"].rank(pct=True) - 0.5
    return x, y.where(by["fwd"].transform("count") >= MIN_NAMES)


def smoothed(universe: pd.DataFrame, score: pd.Series, months: int) -> pd.Series:
    """Mean of a company's scores at the last ``months`` month-ends (those it was in the universe for)."""
    d = pd.DataFrame({"root": universe["root"], "m": universe["m"], "s": score})
    d["k"] = d["m"].dt.year * 12 + d["m"].dt.month
    total, count = d["s"].fillna(0.0), d["s"].notna().astype(float)
    for back in range(1, months):
        past = d[["root", "k", "s"]].assign(k=d["k"] + back).rename(columns={"s": "p"})
        p = d[["root", "k"]].merge(past, on=["root", "k"], how="left")["p"].set_axis(d.index)
        total, count = total + p.fillna(0.0), count + p.notna()
    return (total / count.where(count > 0)).where(d["s"].notna())


def fit_latest(universe: pd.DataFrame, horizon: int = V2["horizon"], smooth: int = V2["smooth"]) -> tuple[pd.Series, pd.Series]:
    """(score at the newest month-end, share of gain per feature): the model refitted on everything known by then.

    Each of the last ``smooth`` month-ends is scored by a model that saw only labels finished before it.
    """
    import lightgbm as lgb

    x, y = training_frame(universe)
    month = universe["m"].dt.year * 12 + universe["m"].dt.month
    last, gain = int(month.max()), None
    score = pd.Series(np.nan, index=universe.index)
    for k in range(last - smooth + 1, last + 1):
        train, test = (month <= k - horizon - 1) & y.notna(), month == k
        if not test.any():
            continue
        model = lgb.LGBMRegressor(**PARAMS).fit(x[train], y[train])
        score[test] = model.predict(x[test])
        g = model.booster_.feature_importance("gain")
        gain = pd.Series(g / g.sum(), index=ML)
    return smoothed(universe, score, smooth)[month == last], gain


def walk_forward(
    universe: pd.DataFrame, first_year: int = FIRST_YEAR, horizon: int = 1, smooth: int = 1
) -> tuple[pd.Series, pd.DataFrame]:
    """(out-of-sample score per row of ``universe``, gain importance per refit year)."""
    import lightgbm as lgb

    x, y = training_frame(universe)
    month = universe["m"].dt.year * 12 + universe["m"].dt.month
    score, gains = pd.Series(np.nan, index=universe.index), {}
    for year in range(first_year, int(universe["m"].dt.year.max()) + 1):
        train = (month <= year * 12 + 1 - (horizon + 1)) & y.notna()
        test = universe["m"].dt.year == year
        if not test.any() or train.sum() < 5000:
            continue
        model = lgb.LGBMRegressor(**PARAMS).fit(x[train], y[train])
        score[test] = model.predict(x[test])
        g = model.booster_.feature_importance("gain")
        gains[year] = pd.Series(g / g.sum(), index=ML)
    return (score if smooth == 1 else smoothed(universe, score, smooth)), pd.DataFrame(gains)
