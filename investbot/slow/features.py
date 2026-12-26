"""
Month-end feature frame from one company's adjusted daily bars. Pure: arrays in, DataFrame out.

Every value at month-end *t* uses bars dated <= *t* (tested by truncation). The execution price
(``exec_open``) is the only forward-looking column and is never a feature.

``SLOW`` are the pre-registered signals' inputs, ``ML`` adds TA-Lib indicators sampled at month-end.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import talib

from investbot.slow.settings import S

YEAR, HALF, MONTH = 252, 126, 21
_SIGNAL = S["signals"]
# The column names below say 12-1 and 252: they are a contract. The settings decide what the columns hold.
MOM_DAYS, SKIP_DAYS, VOL_DAYS = MONTH * _SIGNAL["momentum_months"], MONTH * _SIGNAL["skip_months"], _SIGNAL["volatility_days"]
MIN_HISTORY = max(MOM_DAYS, VOL_DAYS) + 1
STALE_SESSIONS, EXEC_WINDOW = 5, 10

SLOW = ["mom_12_1", "vol_252", "hi52"]
ML = SLOW + [
    "ret_1m", "ret_3m", "ret_6m", "mom_36_12", "vol_21", "vol_ratio", "downside_vol", "max_ret_21", "skew_126",
    "amihud", "log_tv", "tv_trend", "zero_days", "range_21", "ema_50_200", "px_ema_200", "rsi_14", "rsi_63", "adx_14",
    "macd_hist", "bb_pos", "mfi_14", "aroon_osc", "obv_slope", "atr_pct", "stoch_k", "cci_20", "age",
]


def month_ends(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last session of each calendar month (the final, possibly unfinished month included)."""
    s = pd.Series(sessions, index=sessions)
    return pd.DatetimeIndex(s.groupby([sessions.year, sessions.month]).last().to_numpy())


def week_ends(sessions: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Last session of each ISO week (the final, possibly unfinished week included)."""
    s, iso = pd.Series(sessions, index=sessions), sessions.isocalendar()
    return pd.DatetimeIndex(s.groupby([iso["year"].to_numpy(), iso["week"].to_numpy()]).last().sort_values().to_numpy())


def _roll(x: np.ndarray, n: int, how: str) -> np.ndarray:
    r = pd.Series(x).rolling(n, min_periods=max(2, int(n * 0.8)))
    return getattr(r, how)().to_numpy()


def _lag(x: np.ndarray, n: int) -> np.ndarray:
    out = np.full(len(x), np.nan)
    if len(x) > n:
        out[n:] = x[:-n]
    return out


def daily_features(o, h, l, c, v, tv) -> dict[str, np.ndarray]:
    """Bar-aligned features (warm-up is NaN). Inputs are float64 arrays of one company."""
    f: dict[str, np.ndarray] = {}
    ret = np.r_[np.nan, c[1:] / c[:-1] - 1]
    f["mom_12_1"] = (_lag(c, SKIP_DAYS) if SKIP_DAYS else c) / _lag(c, MOM_DAYS) - 1
    f["vol_252"] = _roll(ret, VOL_DAYS, "std")
    f["hi52"] = c / _roll(c, YEAR, "max")
    f["ret_1m"] = c / _lag(c, MONTH) - 1
    f["ret_3m"] = c / _lag(c, 63) - 1
    f["ret_6m"] = c / _lag(c, HALF) - 1
    f["mom_36_12"] = _lag(c, YEAR) / _lag(c, 3 * YEAR) - 1
    f["vol_21"] = _roll(ret, MONTH, "std")
    f["vol_ratio"] = f["vol_21"] / f["vol_252"]
    f["downside_vol"] = np.sqrt(_roll(np.where(np.isnan(ret), np.nan, np.minimum(ret, 0) ** 2), HALF, "mean"))
    f["max_ret_21"] = _roll(ret, MONTH, "max")
    f["skew_126"] = _roll(ret, HALF, "skew")
    f["amihud"] = np.log1p(1e9 * _roll(np.abs(ret) / np.where(tv > 0, tv, np.nan), HALF, "mean"))
    f["tv_126"] = _roll(tv, HALF, "median")
    f["log_tv"] = np.log1p(f["tv_126"])
    f["tv_trend"] = np.log((_roll(tv, MONTH, "mean") + 1) / (_roll(tv, YEAR, "mean") + 1))
    f["zero_days"] = _roll((ret == 0).astype(float), HALF, "mean")
    f["range_21"] = _roll((h - l) / c, MONTH, "mean")
    ema50, ema200 = talib.EMA(c, 50), talib.EMA(c, 200)
    f["ema_50_200"], f["px_ema_200"] = ema50 / ema200 - 1, c / ema200 - 1
    f["rsi_14"], f["rsi_63"] = talib.RSI(c, 14), talib.RSI(c, 63)
    f["adx_14"] = talib.ADX(h, l, c, 14)
    f["macd_hist"] = talib.MACD(c, 12, 26, 9)[2] / c
    up, _, low = talib.BBANDS(c, 20)
    with np.errstate(divide="ignore", invalid="ignore"):
        f["bb_pos"] = np.where(up > low, (c - low) / (up - low), np.nan)
    f["mfi_14"] = talib.MFI(h, l, c, v, 14)
    f["aroon_osc"] = talib.AROONOSC(h, l, 25)
    signed = np.where(np.isnan(ret), 0.0, np.sign(ret)) * v
    f["obv_slope"] = _roll(signed, 63, "sum") / (_roll(v, 63, "sum") + 1)
    f["atr_pct"] = talib.ATR(h, l, c, 14) / c
    f["stoch_k"] = talib.STOCH(h, l, c)[0]
    f["cci_20"] = talib.CCI(h, l, c, 20)
    f["age"] = np.arange(1, len(c) + 1, dtype=float)
    return f


def company_months(g: pd.DataFrame, sessions: pd.DatetimeIndex, ends: pd.DatetimeIndex) -> pd.DataFrame:
    """One row per month-end at which the company traded within the last ``STALE_SESSIONS`` sessions.

    ``exec_open``: open of its first session after the month-end, if within ``EXEC_WINDOW`` sessions. NaN
    otherwise. ``locked``: +1 / -1 when that whole session traded at one price above / below the previous close
    (circuit limit: a buyer / seller could not count on a fill), else 0. ``ended``: no bar at all after the month-end (delisted, or the end of the data).
    """
    d = pd.DatetimeIndex(g["d"])
    pos = sessions.get_indexer(d)
    o, h, l, c, v, tv = (g[x].to_numpy("float64") for x in ("o", "h", "l", "c", "v", "tv"))
    l = np.where(l > 0, np.minimum(l, c), c)
    f = daily_features(o, h, l, c, np.nan_to_num(v), np.nan_to_num(tv))
    e = sessions.get_indexer(ends)
    i = np.searchsorted(pos, e, side="right") - 1
    ok = (i >= 0) & (e - pos[np.maximum(i, 0)] < STALE_SESSIONS)
    i, e, m = i[ok], e[ok], ends[ok]
    first = np.searchsorted(pos, e - HALF + 1, side="left")
    nxt = i + 1
    has = nxt < len(c)
    j = np.where(has, nxt, 0)
    can = has & (pos[j] - e <= EXEC_WINDOW)
    one_price = can & (h[j] <= l[j] * 1.0001)
    out = {k: a[i] for k, a in f.items()}
    out.update(
        root=g["root"].iat[0], m=m, symbol=g["symbol"].to_numpy()[i], c=c[i], raw=g["raw"].to_numpy("float64")[i],
        ser=g["ser"].to_numpy()[i], traded=(i - first + 1) / HALF, exec_open=np.where(can, o[j], np.nan), ended=~has,
        locked=np.where(one_price, np.sign(o[j] - c[i]), 0.0),
    )
    return pd.DataFrame(out)
