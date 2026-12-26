"""The world paper book: synthetic markets, no network."""

import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from investbot.nse import deals
from investbot.world import book, cli, markets, prices

NOW = datetime(2027, 1, 4, 3, 0, tzinfo=timezone.utc)


def _country(code="XX", **k):
    return markets.Country(code, "Testland", "Nowhere", ".XX", **{"unit": 1.0, "usd": 1.0, "cost": 0.001, "fund": "FUND.XX", **k})


def _bars(n=130, end="2027-03-10", seed=1, drift=None) -> pd.DataFrame:
    d = pd.bdate_range("2024-12-01", end)
    rng = np.random.default_rng(seed)
    drift = np.linspace(-0.001, 0.002, n) if drift is None else drift
    c = 50 * np.exp(np.cumsum(rng.normal(drift, 0.01, (len(d), n)), axis=0))
    out = [pd.DataFrame({"symbol": f"S{i:03d}.XX", "d": d, "o": np.r_[c[0, i], c[:-1, i]], "h": c[:, i] * 1.01, "l": c[:, i] * 0.99, "c": c[:, i], "v": 1e6}) for i in range(n)]
    fund = pd.DataFrame({"symbol": "FUND.XX", "d": d, "o": 10.0, "h": 10.0, "l": 10.0, "c": 10.0, "v": 1e6})
    return pd.concat([*out, fund], ignore_index=True)


def test_a_decision_uses_nothing_after_the_month_end():
    bars = _bars()
    a = book.decide(_country(), bars, NOW)
    b = book.decide(_country(), bars[bars["d"] <= "2026-12-31"], NOW)
    assert a == b and a["month_end"] == "2026-12-31" and len(a["COMBO"]) == 60 and len(a["eligible"]) == 130
    assert "FUND.XX" not in a["eligible"]


def test_late_thin_or_stale_markets_are_not_logged():
    bars = _bars()
    with pytest.raises(ValueError, match="days 1 to 10"):
        book.decide(_country(), bars, NOW.replace(day=11))
    with pytest.raises(ValueError, match="only 80 eligible"):
        book.decide(_country(), bars[bars["symbol"].isin([f"S{i:03d}.XX" for i in range(80)])], NOW)
    with pytest.raises(ValueError, match="prices end on 2026-12-18"):
        book.decide(_country(), bars[bars["d"] <= "2026-12-18"], NOW)
    with pytest.raises(ValueError, match="only 0 eligible"):  # the same shares quoted in pence and too small in dollars
        book.decide(_country(unit=0.01, usd=0.5), bars.assign(v=1e4), NOW)


def test_a_wrong_split_keeps_a_company_out():
    bars = _bars()
    bad = (bars["symbol"] == "S129.XX") & (bars["d"] > "2026-10-01")
    bars.loc[bad, ["o", "h", "l", "c"]] *= 10
    x = book.decide(_country(), bars, NOW)
    assert x["left_out_as_suspicious"] == ["S129.XX"] and "S129.XX" not in x["eligible"]


def test_the_log_is_written_once_and_never_by_agents(tmp_path, monkeypatch):
    path, line = tmp_path / "w" / "decisions.jsonl", {"market": "JP", "month_end": "2026-12-30"}
    book.append(line, path)
    with pytest.raises(ValueError, match="already logged"):
        book.append({**line, "month_end": "2026-12-31"}, path)
    monkeypatch.setenv("INVESTBOT_AGENT", "1")
    with pytest.raises(ValueError, match="agents"):
        book.append({**line, "market": "US"}, path)
    assert "JP" not in book.due(NOW, path) and "US" in book.due(NOW, path) and book.due(NOW.replace(day=12), path) == []


def test_orders_fill_after_the_log_entry_and_the_winner_leads():
    bars, c = _bars(), _country()
    line = book.decide(c, bars, NOW)
    v = book.replay(c, bars, [line])
    assert v.index[0] == pd.Timestamp("2027-01-04") and (v.iloc[0] == 1).all()  # valued on the logging day, bought at the next open
    assert v["MOMVOL"].iloc[-1] > v["all eligible"].iloc[-1] and v["fund"].iloc[-1] == 1.0
    assert book.replay(c, bars[bars["d"] <= "2027-01-04"], [line]) is None
    dear = book.replay(_country(cost=0.02), bars, [line])
    assert dear["COMBO"].iloc[-1] < v["COMBO"].iloc[-1] and dear["all eligible"].iloc[-1] == v["all eligible"].iloc[-1]


def test_a_company_that_vanishes_is_sold_not_forgotten():
    bars, c = _bars(), _country()
    line = book.decide(c, bars, NOW)
    gone = line["COMBO"][0]
    short = bars[(bars["symbol"] != gone) | (bars["d"] <= "2027-01-20")]
    v = book.replay(c, short, [line])
    assert np.isfinite(v.to_numpy()).all()


def test_unfinished_months_do_not_count():
    v = book.replay(_country(), _bars(), [book.decide(_country(), _bars(), NOW)])
    assert book.monthly_lead(v, "COMBO").index.astype(str).tolist() == ["2027-02"]  # January began late, March is not over


def test_the_pooled_line_knows_that_markets_move_together():
    r = np.random.default_rng(0).normal(0.01, 0.02, 24)
    same = pd.DataFrame({"A": r, "B": r, "C": r})
    assert book.pooled(same)["worth"] == pytest.approx(1.0)
    assert np.isnan(book.pooled(same.iloc[:5])["t"])


def test_what_yahoo_forgets_is_kept_and_a_poor_answer_changes_nothing(tmp_path, monkeypatch):
    c, bars, today = _country(), _bars(n=9, end="2027-01-04"), pd.Timestamp("2027-01-04")
    names = sorted(set(bars["symbol"]) - {"FUND.XX"})
    monkeypatch.setattr(prices, "symbols", lambda code: names)
    full = prices.renew(c, today, lambda b, s: bars[bars["symbol"].isin(b)], tmp_path, pause=0)
    less = prices.renew(c, today, lambda b, s: bars[bars["symbol"].isin(b) & (bars["symbol"] != names[0])], tmp_path, pause=0)
    assert set(less["symbol"]) == set(full["symbol"])

    def broken(b, s):
        raise ConnectionError

    with pytest.raises(ValueError, match="no prices at all"):
        prices.renew(c, today, broken, tmp_path, pause=0, log=lambda x: None)
    assert len(prices.load(c, tmp_path)) == len(less)


def test_the_clerk_step_from_fetch_to_report(tmp_path, monkeypatch):
    two = {"AA": _country("AA"), "BB": _country("BB")}
    data = {"AA": _bars(seed=1, end="2027-01-04"), "BB": _bars(seed=2, end="2027-01-04")}
    monkeypatch.setattr(book, "LOG", tmp_path / "decisions.jsonl")
    for f in (book.read_log, book.append, book.due):
        monkeypatch.setattr(f, "__defaults__", (tmp_path / "decisions.jsonl",))
    for module in (book, cli):
        monkeypatch.setattr(module, "countries", lambda: two)
    monkeypatch.setattr(cli, "_now", lambda: NOW)

    def renew(c, today):
        if c.code == "BB":
            raise KeyError("Yahoo changed its answer")
        return data[c.code]

    monkeypatch.setattr(prices, "renew", renew)
    monkeypatch.setattr(prices, "load", lambda c: data[c.code] if c.code == "AA" else None)
    cli.cmd_world(["run"])
    log = [json.loads(x) for x in (tmp_path / "decisions.jsonl").read_text().splitlines()]
    assert [x["market"] for x in log] == ["AA"] and "none has a price after it yet" in (tmp_path / "REPORT.md").read_text()
    data["AA"], data["BB"] = _bars(seed=1), _bars(seed=2)
    monkeypatch.setattr(prices, "renew", lambda c, today: data[c.code])
    cli.cmd_world(["run"])  # only the other market is left
    text = (tmp_path / "REPORT.md").read_text()
    assert "Testland" in text and "All markets together" in text
    with pytest.raises(SystemExit) as e:
        cli.cmd_world(["run"])
    assert e.value.code == cli.NOTHING_DUE


def test_the_shipped_markets_are_complete():
    c = markets.companies()
    assert set(c["market"]) == set(markets.countries()) and not c.duplicated(["market", "symbol"]).any()
    assert (c.groupby("market").size() >= 150).all()
    assert all(c.loc[c["market"] == k, "symbol"].str.endswith(m.suffix).all() for k, m in markets.countries().items())


def test_deals_are_filed_under_their_own_day(tmp_path):
    body = b"Date,Symbol,Security Name,Client Name,Buy/Sell,Quantity Traded,Trade Price / Wght. Avg. Price,Remarks\n24-DEC-2026,ABC,Abc Ltd,SOME FUND,BUY,\"1,000\",12.5,-\n"
    said = deals.collect(tmp_path, lambda url: body if "bulk" in url else b"<html>Oops</html>")
    x = pd.read_csv(tmp_path / "deals" / "2026-12-24_bulk.csv")
    assert x.loc[0, "quantity"] == 1000 and x.loc[0, "side"] == "BUY" and "block: " in said
    assert len(list((tmp_path / "deals").iterdir())) == 1


def test_yahoos_table_is_read_whatever_it_leaves_out(monkeypatch):
    yf = pytest.importorskip("yfinance")
    d = pd.bdate_range("2026-12-01", periods=3)
    cols = pd.MultiIndex.from_product([["A.XX", "B.XX"], ["Open", "High", "Low", "Close", "Adj Close", "Volume"]], names=["Ticker", "Price"])
    wide = pd.DataFrame(np.arange(36.0).reshape(3, 12), index=pd.DatetimeIndex(d, name="Date").tz_localize("Asia/Tokyo"), columns=cols)
    wide.loc[wide.index[0], "B.XX"] = np.nan  # not listed yet
    monkeypatch.setattr(yf, "download", lambda *a, **k: wide)
    got = prices.yahoo(["A.XX", "B.XX"], "2026-12-01")
    assert list(got) == prices.COLUMNS and len(got) == 5 and set(got["d"]) == set(d)
    assert got[got["symbol"] == "A.XX"]["c"].tolist() == [3.0, 15.0, 27.0]
    monkeypatch.setattr(yf, "download", lambda *a, **k: pd.DataFrame())
    assert prices.yahoo(["A.XX"], "2026-12-01").empty


def test_the_check_goes_on_after_a_bad_market_and_logs_nothing(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(book, "LOG", tmp_path / "decisions.jsonl")
    monkeypatch.setattr(cli, "countries", lambda: {"AA": _country("AA"), "BB": _country("BB")})
    monkeypatch.setattr(cli, "_now", lambda: datetime(2027, 1, 4, tzinfo=timezone.utc))

    def renew(c, today):
        if c.code == "AA":
            raise RuntimeError("something new")
        return _bars(end="2027-01-04")

    monkeypatch.setattr(prices, "renew", renew)
    with pytest.raises(SystemExit):
        cli.cmd_world(["check"])
    said = capsys.readouterr().out
    assert "NOT READY: RuntimeError: something new" in said and "130 eligible at 2026-12-31" in said and "Nothing was logged" in said
    assert not (tmp_path / "decisions.jsonl").exists()


def test_funds_preference_shares_and_second_classes_are_left_out():
    listed = set(markets.companies()["symbol"])
    assert not listed & {"HICL.L", "INPP.L", "UKW.L", "MFF.AX", "C-PN", "WRB-PF", "SEB-C.ST", "FOX"}
    assert {"SEB-A.ST", "FOXA", "BLK", "INVE-A.ST", "SOL.AX", "SHEL.L"} <= listed  # businesses, and the class that stays
    out = pd.read_csv(markets.Path(markets.__file__).with_name("left_out.csv"), keep_default_na=False)
    assert out["symbol"].is_unique and set(out["why"]) == {"listed fund", "preference share", "second share class"}
