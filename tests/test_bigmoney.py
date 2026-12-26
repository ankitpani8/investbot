"""Bulk and block deals (docs/research/PREREG_big_money.md)."""

import pandas as pd
import pytest

from investbot.nse import deals
from investbot.slow import bigmoney


@pytest.mark.parametrize("name,kind", [
    ("SBI MUTUAL FUND", "INVESTOR"), ("Norges Bank On Account Of The Government Pension Fund Global", "INVESTOR"), ("RELIANCE CAPITAL TRUSTEE CO LTD ", "INVESTOR"),
    ("KOTAK MAHINDRA LIFE INSURANCE COMPANY LIMITED", "INVESTOR"), ("ISHARES CORE MSCI EMERGING MARKETS ETF", "DESK"), ("GOLDMAN SACHS (SINGAPORE) PTE - ODI", "DESK"),
    ("BNP PARIBAS ARBITRAGE", "DESK"), ("QE SECURITIES LLP", "DESK"), ("IDBI TRUSTEESHIP SERVICES LTD", "OTHER"), ("AXIS TRUSTEE SERVICES LIMITED", "OTHER"),
    ("PRASHANT JAYANTILAL PATEL", "OTHER"), ("NIPPON INDIA ETF NIFTY BEES MUTUAL FUND", "DESK")])
def test_who_is_who(name, kind):
    assert bigmoney.kind_of(name) == kind


def _deals(*rows):
    return pd.DataFrame(rows, columns=["root", "d", "client", "side", "quantity"]).assign(d=lambda x: pd.to_datetime(x["d"]))


def test_day_traders_are_dropped_and_a_class_is_netted():
    x = _deals(("A", "2026-01-05", "SBI MUTUAL FUND", "BUY", 500), ("A", "2026-01-05", "HDFC MUTUAL FUND", "SELL", 200), ("A", "2026-01-05", "SOME TRADER", "BUY", 900),
               ("A", "2026-01-05", "SOME TRADER", "SELL", 899), ("A", "2026-01-05", "ISHARES ETF", "BUY", 5000))
    f = bigmoney.flows(bigmoney.one_way(x), pd.DataFrame({"root": ["A"], "d": pd.to_datetime(["2026-01-05"]), "qty": [2000.0]}))
    assert f[["who", "net", "share"]].values.tolist() == [["INVESTOR", 300, 0.15]]
    assert bigmoney.events(f)["kind"].tolist() == ["INVESTOR-BUY"]


def test_net_bought_is_known_only_from_the_day_of_the_deal():
    days = pd.bdate_range("2026-01-01", periods=80)
    daily = pd.DataFrame({"root": "A", "d": days, "qty": 100.0, "price": 10.0, "tv": 1000.0})
    flow = pd.DataFrame({"root": ["A"], "d": [days[70]], "who": "INVESTOR", "net": [630.0], "share": [1.0]})
    got = bigmoney.net_bought(flow, daily, days[[69, 70, 75]]).set_index("m")["x"]
    assert list(got.index) == [days[70], days[75]] and got.iloc[0] == pytest.approx(6300 / 63000)


def test_the_archive_header_is_read():
    body = b'"Date ","Symbol ","Security Name ","Client Name ","Buy / Sell ","Quantity Traded ","Trade Price / Wght. Avg. Price ","Remarks "\n"04-JAN-2004","AXLES","A","B FUND ","SELL","1,01,235","1,595.00","-"\n'
    x = deals.parse(body, "bulk").iloc[0]
    assert (x["quantity"], x["price"], x["side"]) == (101235, 1595.0, "SELL")


def test_avoided_companies_come_back_after_half_a_year():
    from investbot.slow import extra
    from investbot.slow.improve import AVOID_DAYS

    e = pd.DataFrame({"root": ["A"], "d": pd.to_datetime(["2026-01-05"])})
    m = pd.DatetimeIndex(["2026-01-02", "2026-01-05", "2026-07-07", "2026-07-08"])
    assert extra.as_of(e, m, "d", None, AVOID_DAYS)["m"].tolist() == [m[1], m[2]]
