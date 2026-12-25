"""
The rules of docs/research/PREREG_risk_rules.md. Pure; every value at month-end *t* uses data up to *t* only
(tested by truncation).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TREND_MONTHS, VOL_SESSIONS, VOL_STEP = 10, 126, 3
RESIDUAL_MONTHS, RESIDUAL_MIN = 36, 30


def month_weights(universe: pd.DataFrame, ends: pd.DatetimeIndex) -> pd.DataFrame:
    """(root, month the weight applies to, weight): the universe at a month-end weighted by traded value, for the next month."""
    nxt = dict(zip(ends[:-1], ends[1:]))
    u = universe[["root", "m", "tv_126"]].assign(m2=universe["m"].map(nxt)).dropna(subset=["m2"])
    return pd.DataFrame({"root": u["root"], "m2": u["m2"], "w": u["tv_126"] / u.groupby("m2")["tv_126"].transform("sum")})


def market_monthly(months: pd.DataFrame, weights: pd.DataFrame) -> pd.Series:
    """Return of the market series in each month. A company without a price at the far month-end drops out."""
    ends = pd.DatetimeIndex(np.sort(months["m"].unique()))
    close = months[["root", "m", "c"]]
    nxt = dict(zip(ends[:-1], ends[1:]))
    prior = close.assign(m2=close["m"].map(nxt)).dropna(subset=["m2"])[["root", "m2", "c"]].rename(columns={"c": "c0"})
    d = weights.merge(prior, on=["root", "m2"]).merge(close.rename(columns={"m": "m2", "c": "c1"}), on=["root", "m2"])
    d["wr"] = d["w"] * (d["c1"] / d["c0"] - 1)
    by = d.groupby("m2")
    return (by["wr"].sum() / by["w"].sum()).sort_index()


def trend_on(market: pd.Series, window: int = TREND_MONTHS) -> pd.Series:
    """True when the market's level is at or above its average of the last ``window`` month-ends (True until known)."""
    level = (1 + market).cumprod()
    mean = level.rolling(window).mean()
    return (level >= mean) | mean.isna()


def volatility_exposure(daily: pd.Series, ends: pd.DatetimeIndex, names: int, step: int = VOL_STEP) -> dict:
    """month-end -> share of ``names`` to hold: min(1, typical volatility / current), moved in steps of ``step`` names."""
    s = daily.rolling(VOL_SESSIONS).std()
    target = s.expanding().median()
    held, out = names, {}
    for m in ends:
        i = s.index.searchsorted(m, "right") - 1
        if i >= 0 and np.isfinite(s.iat[i]) and s.iat[i] > 0:
            want = int(round(names * min(1.0, target.iat[i] / s.iat[i])))
            if abs(want - held) >= step or (want == names and held != names):
                held = want
        out[m] = held / names
    return out


def residual_momentum(months: pd.DataFrame, market: pd.Series) -> pd.Series:
    """Per row of ``months``: mean / std of the market-model residuals of months t-11..t-1, regression over t-35..t."""
    ends = pd.DatetimeIndex(np.sort(months["m"].unique()))
    roots = np.sort(months["root"].unique())
    i, j = ends.get_indexer(months["m"]), np.searchsorted(roots, months["root"].to_numpy(str))
    close = np.full((len(ends), len(roots)), np.nan)
    close[i, j] = months["c"].to_numpy(float)
    ret = np.full_like(close, np.nan)
    ret[1:] = close[1:] / close[:-1] - 1
    x = market.reindex(ends).to_numpy(float)
    out = np.full_like(close, np.nan)
    for t in range(RESIDUAL_MONTHS, len(ends)):
        y, mx = ret[t - RESIDUAL_MONTHS + 1:t + 1], x[t - RESIDUAL_MONTHS + 1:t + 1]
        ok = np.isfinite(y) & np.isfinite(mx)[:, None]
        n = ok.sum(0)
        use = n >= RESIDUAL_MIN
        if not use.any():
            continue
        y, ok = np.where(ok[:, use], y[:, use], 0.0), ok[:, use]
        xx = np.where(ok, np.nan_to_num(mx)[:, None], 0.0)
        mean_x, mean_y = xx.sum(0) / n[use], y.sum(0) / n[use]
        dx, dy = np.where(ok, xx - mean_x, 0.0), np.where(ok, y - mean_y, 0.0)
        var = (dx**2).sum(0)
        beta = np.divide((dx * dy).sum(0), var, out=np.zeros_like(var), where=var > 0)
        resid = dy - beta * dx
        form, have = resid[-12:-1], ok[-12:-1]
        k = have.sum(0)
        mean = form.sum(0) / np.maximum(k, 1)
        std = np.sqrt(np.where(have, (form - mean) ** 2, 0.0).sum(0) / np.maximum(k - 1, 1))
        out[t, use] = np.where((k >= 9) & (std > 0), np.divide(mean, std, out=np.zeros_like(std), where=std > 0), np.nan)
    return pd.Series(out[i, j], index=months.index)
