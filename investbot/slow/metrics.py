"""Return per unit of risk, after everything. Pure: a simulated book and the T-bill series in, numbers out."""

from __future__ import annotations

import numpy as np
import pandas as pd

from investbot.evaluation.performance import stationary_bootstrap_indices
from investbot.slow.study import BLOCK, DRAWS, SEED, drawdown, monthly


def monthly_rates(iima: pd.DataFrame, ends: pd.DatetimeIndex) -> pd.Series:
    """T-bill return of the month ending at each month-end (IIMA ``RF``, percent); the last value is carried forward."""
    rf = iima["RF"] / 100
    out = pd.Series([rf.get(f"{m:%Y-%m}", np.nan) for m in ends], index=ends)
    return out.ffill().bfill()


def excess(nav: pd.Series, rates: pd.Series) -> pd.Series:
    """Monthly return of the book minus the T-bill's, keyed by calendar month."""
    r = monthly(nav)
    rf = pd.Series(rates.to_numpy(), index=rates.index.to_period("M"))
    return r - rf.reindex(r.index).ffill()


def sharpe(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = np.asarray(x, float)
    return x.mean(axis=axis) / x.std(axis=axis, ddof=1) * 12**0.5


def measures(run, rates: pd.Series, inflation: float) -> dict:
    """``run``: a ``portfolio.Run`` with tax paid yearly, so the monthly figures are after costs and tax."""
    r, ex, fall = monthly(run.nav), excess(run.nav, rates), drawdown(run.nav)
    downside = float(np.sqrt((np.minimum(ex, 0) ** 2).mean()))
    return {
        "cagr": run.cagr, "real_cagr": (1 + run.cagr) / (1 + inflation) - 1, "vol": float(r.std() * 12**0.5),
        "sharpe": float(sharpe(ex.to_numpy())), "sortino": float(ex.mean() / downside * 12**0.5) if downside else np.nan,
        "worst_fall": fall, "return_per_fall": run.cagr / -fall if fall else np.nan,
    }


def sharpe_difference_p(variant: pd.Series, base: pd.Series, seed: int = SEED) -> float:
    """One-sided p of "the variant's Sharpe is not higher": paired stationary block bootstrap, centred."""
    a, b = variant.align(base, join="inner")
    a, b = a.to_numpy(float), b.to_numpy(float)
    idx = stationary_bootstrap_indices(len(a), BLOCK, DRAWS, np.random.default_rng(seed))
    seen = sharpe(a) - sharpe(b)
    boot = sharpe(a[idx], 1) - sharpe(b[idx], 1)
    return float((1 + (boot - seen >= seen).sum()) / (1 + DRAWS))
