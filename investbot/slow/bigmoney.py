"""
Bulk and block deals: who really bought or sold (docs/research/PREREG_big_money.md). Pure: frames in, frames out.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

ONE_WAY, LEAST_SHARE, WINDOW = 0.95, 0.10, 63
DESK = re.compile(r"\bETF|ISHARES|INDEX|ARBITRAGE|\bODI\b|SWAP|DERIVATIVE|SECURITIES|CAPITAL MARKETS|\bBANK\b|BROKING|BROKER|SHARE|STOCK|SOCIETE GENERALE|MORGAN STANLEY|GOLDMAN SACHS|CITIGROUP|"
                  r"MERRILL|BNP PARIBAS|MACQUARIE|CREDIT SUISSE|NOMURA|\bUBS\b|CLSA|DEUTSCHE|BOFA|BARCLAYS|\bHSBC\b|JP ?MORGAN|J P MORGAN|SWISS FINANCE|COPTHALL|INTEGRATED CORE STRATEGIES|MARSHALL WACE|BSMA")
INVESTOR = re.compile(r"MUTUAL FUND|\bMF\b|INSURANCE|ASSURANCE|PENSION|PROVIDENT|SOVEREIGN|NORGES|GOVERNMENT|MONETARY AUTHORITY|ABU DHABI INVESTMENT|KUWAIT INVESTMENT|TEMASEK|\bGIC\b|SMALLCAP WORLD|"
                      r"NEW WORLD FUND|EUROPACIFIC|FIDELITY|FRANKLIN|TEMPLETON|ABERDEEN|VANGUARD|T ROWE|MATTHEWS|WASATCH|GOLDMAN SACHS (?:INDIA|FUNDS|TRUST)|MORGAN STANLEY INVESTMENT FUND|NOMURA INDIA|"
                      r"AMANSA|WESTBRIDGE|CAPITAL GROUP|GROWTH FUND|EMERGING MARKETS (?:FUND|EQUITY)|OPPORTUNITIES FUND|(?<!AXIS )TRUSTEE\b")
NOT_INDEX = re.compile(r"\bETF|ISHARES|INDEX|ARBITRAGE|\bODI\b|SWAP|DERIVATIVE")


def clean(name: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^A-Z0-9 ]", "", str(name).upper())).strip()


def kind_of(client: str) -> str:
    """INVESTOR, DESK or OTHER. An investor's name wins over a desk's, unless it is an index or derivatives book."""
    c = clean(client)
    if INVESTOR.search(c) and not NOT_INDEX.search(c):
        return "INVESTOR"
    return "DESK" if DESK.search(c) else "OTHER"


def one_way(deals: pd.DataFrame) -> pd.DataFrame:
    """root, d, who, net shares, per client-day with a clear direction. ``deals``: root, d, client, side, quantity, kind."""
    x = deals[deals["side"].isin(["BUY", "SELL"])].drop_duplicates()
    names = {c: (clean(c), kind_of(c)) for c in x["client"].unique()}
    x = x.assign(who=x["client"].map(lambda c: names[c][1]), client=x["client"].map(lambda c: names[c][0]), net=np.where(x["side"] == "BUY", x["quantity"], -x["quantity"]))
    g = x.groupby(["root", "d", "client", "who"], as_index=False).agg(net=("net", "sum"), gross=("quantity", "sum"))
    return g[g["net"].abs() >= ONE_WAY * g["gross"]][["root", "d", "who", "net"]]


def flows(clients: pd.DataFrame, traded: pd.DataFrame) -> pd.DataFrame:
    """root, d, who, net, share: the class's net over the day's traded shares. ``traded``: root, d, qty (exchange total, unadjusted)."""
    g = clients[clients["who"] != "DESK"].groupby(["root", "d", "who"], as_index=False)["net"].sum().merge(traded, on=["root", "d"])
    return g.assign(share=g["net"] / g[["qty"]].assign(n=g["net"].abs()).max(axis=1))


def events(flow: pd.DataFrame) -> pd.DataFrame:
    """root, d, kind: INVESTOR-BUY and so on. ``d`` is the day of the deal; it is known that evening."""
    e = flow[flow["share"].abs() >= LEAST_SHARE]
    return pd.DataFrame({"root": e["root"], "d": e["d"], "kind": e["who"] + np.where(e["net"] > 0, "-BUY", "-SELL")}).reset_index(drop=True)


def net_bought(flow: pd.DataFrame, daily: pd.DataFrame, days: pd.DatetimeIndex) -> pd.DataFrame:
    """root, m, x: INVESTOR net value over the value traded in the last 63 sessions, at every decision day. Companies without a deal are left out.
    ``daily``: root, d, qty, price, tv of the companies with deals, one row per session."""
    f = flow[flow["who"] == "INVESTOR"][["root", "d", "net"]]
    x = daily[daily["root"].isin(f["root"].unique())].merge(f, on=["root", "d"], how="left").sort_values(["root", "d"])
    x["value"] = x["net"].fillna(0) * x["price"]
    x["any"] = x["net"].notna().astype(float)
    by = x.groupby("root", sort=False)
    roll = lambda c: by[c].transform(lambda s: s.rolling(WINDOW, min_periods=1).sum())  # noqa: E731
    x["x"] = np.where(roll("any") > 0, roll("value") / roll("tv"), np.nan)
    x = x.dropna(subset=["x"]).sort_values("d")
    x["d"] = x["d"].astype("datetime64[ns]")
    want = pd.DataFrame({"m": days.sort_values().astype("datetime64[ns]")})
    parts = []
    for root, g in x.groupby("root", sort=False):
        y = pd.merge_asof(want, g[["d", "x"]], left_on="m", right_on="d", tolerance=pd.Timedelta(days=10)).dropna(subset=["x"])
        parts.append(y.assign(root=root)[["root", "m", "x"]])
    return pd.concat(parts, ignore_index=True)
