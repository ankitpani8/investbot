"""
Does the rule hold in other countries, and which information is missing? (docs/research/PREREG_world_and_pace.md, parts A and B)

Pure: JKP Global Factor Data in (CC BY-NC 4.0, never committed here), tables out. Long-short returns, before costs.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from investbot.evaluation.stats import bh_adjust
from investbot.slow import metrics
from investbot.slow.study import bootstrap_p

MOMENTUM, LOW_VOL = "ret_12_1", "rvol_21d"
FIRST, LAST, LEAST_STOCKS = "2005-01", "2025-12", 100
REGION = {
    "Europe": "AUT BEL CHE DEU DNK ESP FIN FRA GBR GRC IRL ITA NLD NOR POL PRT SWE TUR".split(),
    "Asia-Pacific": "AUS CHN HKG IDN JPN KOR MYS NZL PHL SGP THA TWN VNM".split(),
    "Americas, Middle East, Africa": "ARE ARG BRA CAN CHL COL EGY ISR KWT MAR MEX NGA PER QAT SAU USA ZAF".split(),
}


def rule_by_country(factors: pd.DataFrame) -> pd.DataFrame:
    """month x country: half momentum, half low volatility, for countries with enough stocks and a complete record."""
    d = factors[factors["factor"].isin([MOMENTUM, LOW_VOL])].assign(m=lambda x: x["date"].str[:7])
    d = d[(d["m"] >= FIRST) & (d["m"] <= LAST)]
    enough = d.groupby(["country", "factor"])["n_stocks"].median().unstack().min(axis=1) >= LEAST_STOCKS
    x = d[d["country"].isin(enough[enough].index)].pivot_table(index="m", columns=["country", "factor"], values="ret")
    out = {c: (x[c][MOMENTUM] + x[c][LOW_VOL]) / 2 for c in x.columns.levels[0] if c in x and {MOMENTUM, LOW_VOL} <= set(x[c].columns)}
    out = pd.DataFrame(out)
    return out.loc[:, out.notna().all()]


def tests(rule: pd.DataFrame) -> pd.DataFrame:
    groups = {"All": [c for c in rule if c != "IND"], **{r: [c for c in names if c in rule] for r, names in REGION.items()}}
    rows = []
    for name, countries in groups.items():
        x = rule[countries].mean(axis=1)
        rows.append({"region": name, "countries": len(countries), "a year": 12 * x.mean(), "sharpe": float(metrics.sharpe(x.to_numpy())),
                     "early": float(metrics.sharpe(x[:"2015-12"].to_numpy())), "late": float(metrics.sharpe(x["2016-01":].to_numpy())),
                     "above zero": float((rule[countries].mean() > 0).mean()), "p": bootstrap_p(x.to_numpy())})
    t = pd.DataFrame(rows)
    return t.assign(q=bh_adjust(t["p"]))


def worth(k: int, r: float) -> float:
    """How many independent markets ``k`` markets are worth when their leads correlate at ``r``."""
    return k / (1 + (k - 1) * r)


def theme_gain(themes: pd.DataFrame, country: str, first: str, last: str) -> pd.Series:
    """Sharpe of (momentum, low risk, theme) less Sharpe of (momentum, low risk), each part at equal volatility."""
    x = themes[themes["country"] == country].pivot_table(index="m", columns="theme", values="ret").loc[first:last]
    x = x.loc[:, x.notna().mean() > 0.95].dropna()
    if not {"momentum", "low_risk"} <= set(x) or len(x) < 60:
        return pd.Series(dtype=float)
    z = x / x.std()
    base = float(metrics.sharpe((z["momentum"] + z["low_risk"]).to_numpy()))
    return pd.Series({t: float(metrics.sharpe((z["momentum"] + z["low_risk"] + z[t]).to_numpy())) - base for t in z if t not in ("momentum", "low_risk")})
