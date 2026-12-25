"""All-NSE panel: raw readers, identity links, corporate-action factors, end-to-end build on tiny files."""

import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from investbot.nse import adjust, identity, panel, raw, sources

DAYS = pd.bdate_range("2020-01-01", periods=40).to_numpy("datetime64[D]")


def flat(n=40, price=100.0):
    return np.full(n, price), np.full(n, price)


@pytest.mark.parametrize("subject, k", [
    ("Bonus 1:1", 2.0), ("BONUS 3:2", 2.5), ("Face Value Split (Sub-Division) - From Rs 10/- Per Share To Rs 2/- Per Share", 5.0),
    ("Fv Split Rs.10/- To Re.1/-", 10.0), ("Annual General Meeting/Dividend - Rs 1.50 Per Share", 1.0),
    ("Dividend Rs 2 Per Share / Face Value Split From Rs 10 To Rs 5", 2.0), ("Bonus Debentures 1:1", 1.0),
    ("Consolidation Of Shares From Re 1 To Rs 10", 1.0),
])
def test_subject_factor(subject, k):
    assert adjust.subject_factor(subject) == pytest.approx(k)


def test_subject_dividend_ignores_percentages_and_split_terms():
    assert adjust.subject_dividend("Interim Dividend - Rs 974 Per Share") == 974
    assert adjust.subject_dividend("Dividend - 25%") == 0
    assert adjust.subject_dividend("Dividend Rs 2 Per Share / Face Value Split From Rs 10 To Rs 5") == 2


def test_announced_split_is_found_even_a_day_off():
    o, c = flat()
    o[20:], c[20:] = 20.5, 20.5
    k, src = adjust.detect_factors(DAYS, o, c, [(DAYS[19], 5.0, False, 0.0)])
    assert src[20] == "act" and k[20] == 5.0 and (k != 1).sum() == 1
    adjusted = c / adjust.back_adjust(k)
    assert adjusted[0] == pytest.approx(20.0) and adjusted[-1] == 20.5


def test_unannounced_split_uses_the_standard_ratio_not_the_gap():
    o, c = flat()
    o[20:], c[20:] = 52.0, 52.0
    k, src = adjust.detect_factors(DAYS, o, c)
    assert src[20] == "gap" and k[20] == pytest.approx(2.0)  # the 4% gain on the day stays


def test_a_real_collapse_is_kept():
    o, c = flat()
    o[20], c[20:], o[21:] = 99.0, 22.0, 22.0  # opens flat, closes 78% down
    k, _ = adjust.detect_factors(DAYS, o, c)
    assert (k == 1).all()


def test_one_day_spike_is_not_a_corporate_action():
    o, c = flat()
    o[20], c[20] = 50.0, 51.0
    assert (adjust.detect_factors(DAYS, o, c)[0] == 1).all()


def test_special_dividend_is_not_a_loss():
    o, c = flat()
    o[20:], c[20:] = 40.0, 40.0
    k, src = adjust.detect_factors(DAYS, o, c, [(DAYS[20], 1.0, False, 60.0)])
    assert src[20] == "div" and k[20] == pytest.approx(2.5)


def test_return_between_two_dates_ignores_later_events():
    o, c = flat()
    c = c * np.linspace(1, 1.3, 40)
    o = c.copy()
    o[30:], c[30:] = o[30:] / 2, c[30:] / 2
    whole = c / adjust.back_adjust(adjust.detect_factors(DAYS, o, c)[0])
    part = c[:25] / adjust.back_adjust(adjust.detect_factors(DAYS[:25], o[:25], c[:25])[0])
    assert whole[20] / whole[5] == pytest.approx(part[20] / part[5])


def _symbols(rows):
    return pd.DataFrame(rows, columns=["symbol", "first", "last", "prevclose0", "close_last", "isins"]).assign(
        first=lambda d: pd.to_datetime(d["first"]), last=lambda d: pd.to_datetime(d["last"]))


def test_link_symbols_by_previous_close_and_by_isin():
    s = _symbols([
        ("INFOSYSTCH", "1995-02-08", "2011-06-28", 0.0, 2800.05, [None, "INE009A01021"]),
        ("INFY", "2011-06-29", "2020-01-10", 2800.05, 770.0, ["INE009A01021"]),
        ("OLDCO", "2001-01-01", "2010-05-05", 10.0, 33.0, ["INE111A01011"]),
        ("NEWCO", "2012-03-01", "2020-01-10", 5.0, 44.0, ["INE111A01011"]),
        ("OTHER", "2011-06-30", "2020-01-10", 123.0, 9.0, [None]),
    ])
    assert identity.link_symbols(s) == {
        "INFOSYSTCH": "INFOSYSTCH", "INFY": "INFOSYSTCH", "OLDCO": "OLDCO", "NEWCO": "OLDCO", "OTHER": "OTHER"}


def test_an_ambiguous_previous_close_links_nothing():
    s = _symbols([
        ("A", "2000-01-01", "2010-01-04", 1.0, 50.0, [None]), ("B", "2000-01-01", "2010-01-04", 1.0, 50.0, [None]),
        ("C", "2010-01-05", "2020-01-10", 50.0, 9.0, [None])])
    assert identity.link_symbols(s)["C"] == "C"


@pytest.mark.parametrize("symbol, isin, ok", [
    ("RELIANCE", "INE002A01018", True), ("NIFTYBEES", "INF204KB14I2", False), ("ABFRL-RE", "INE647O20011", False),
    ("TATAMTRDVR", "IN9155A01020", False), ("GOLDBEES", None, False), ("SKYGOLD", None, True), ("DEADCO", None, True),
])
def test_is_company_share(symbol, isin, ok):
    assert identity.is_company_share(symbol, isin) is ok


HEADER = "SYMBOL,SERIES,OPEN,HIGH,LOW,CLOSE,LAST,PREVCLOSE,TOTTRDQTY,TOTTRDVAL,TIMESTAMP,\n"


def _bhav(folder, day, rows):
    p = folder / f"cm{day:%d%b%Y}bhav.csv".replace(f"{day:%b}", f"{day:%b}".upper())
    p.write_text(HEADER + "".join(f"{s},{ser},{o},{max(o, c)},{min(o, c)},{c},{c},{pc},{q},{q * c},x,\n" for s, ser, o, c, pc, q in rows))
    return p


def test_holiday_copy_of_the_mirror_is_refused(tmp_path):
    p = tmp_path / "sec_bhavdata_full_2024-01-26.csv"
    p.write_text("SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, "
                 "TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\nX, EQ, 25-Jan-2024, 1,1,1,1,1,1,1,5,1,1,1,1\n")
    assert raw.read_sec(p) == "holiday copy of another session"


def test_build_end_to_end(tmp_path):
    """A listed company with a split, one that is delisted, an ETF; then the source forgets a company."""
    bh, days = tmp_path / "bhav", pd.bdate_range("2020-01-01", periods=30)
    bh.mkdir()
    (tmp_path / "eod2/daily").mkdir(parents=True)
    prev = 100.0
    for i, d in enumerate(days):
        px = 100.0 if i < 15 else 50.0
        rows = [("LIVE", "EQ", px, px, prev, 1000), ("MYETF", "EQ", 10, 10, 10, 1000), ("DEBT", "N1", 10, 10, 10, 10)]
        prev = px
        if i < 20:
            rows.append(("DEAD", "EQ", 30, 30, 30, 700))
        _bhav(bh, d, rows)
    assert raw.build_raw({"nse": sorted(bh.glob("*.csv"))}, tmp_path / "raw.parquet", workers=1) == {}

    more = days.append(pd.bdate_range(days[-1] + pd.Timedelta(days=1), periods=5))

    def daily(name, dates, close):
        pd.DataFrame({"Date": dates, "Open": close, "High": close, "Low": close, "Close": close, "Volume": 1000, "Series": "EQ"}
                     ).to_csv(tmp_path / f"eod2/daily/{name}.csv", index=False)

    daily("live", more, 50.0)
    daily("fresh", more[-3:], 70.0)
    ref = tmp_path / "ref.parquet"
    panel.build_reference(tmp_path / "eod2", ref)
    (tmp_path / "eod2/daily/fresh.csv").unlink()
    panel.build_reference(tmp_path / "eod2", ref)  # FRESH vanished from the source, not from us

    con = sqlite3.connect(tmp_path / "main.db")
    con.executescript("create table Stocks (id integer, name text); create table Actions (stock_id integer, subject text, exDate integer);")
    con.execute("insert into Stocks values (1, 'LIVE')")
    con.execute("insert into Actions values (1, 'Bonus 1:1', ?)", (int((days[15] - pd.Timedelta(minutes=330)).timestamp()),))
    con.commit()
    con.close()
    (tmp_path / "isin.json").write_text(json.dumps({"sym2isin": {}}))
    out = tmp_path / "panel.parquet"
    info = panel.build_panel(tmp_path / "raw.parquet", ref, tmp_path / "main.db", tmp_path / "isin.json", out)
    p = pd.read_parquet(out)
    assert info["companies"] == 3 and set(p["root"]) == {"LIVE", "DEAD", "FRESH"}
    live = p[p["root"] == "LIVE"]
    assert len(live) == 35 and np.allclose(live["c"], 50.0)  # split removed, recent tail appended
    assert live["raw"].iloc[0] == 100
    assert p[p["root"] == "DEAD"]["d"].max() == days[19]


def test_iima_download_walks_back_to_the_newest_file(tmp_path, monkeypatch):
    import io
    import urllib.error
    from datetime import date
    asked = []

    def urlopen(url, timeout):
        asked.append(url)
        if "2026-12" in url:  # what the site really does for a month that isn't out yet
            return io.BytesIO(b"<!DOCTYPE html>\n<html>\n<head>\n<title>IIMA</title>\n<meta content='a, b'>\n")
        if "2026-10" not in url:
            raise urllib.error.URLError("not there")
        return io.BytesIO(b"Date,SMB,HML,WML,MF,RF\n1993-10,1,1,1,NA,NA\n2026-10,1,2,3,4,0.4\n")

    monkeypatch.setattr(sources.urllib.request, "urlopen", urlopen)
    assert sources.fetch_iima(tmp_path, date(2026, 12, 25)) == "IIMA market returns to 2026-10"
    assert len(asked) == 3
    assert (tmp_path / "iima_market.csv").read_text().split() == ["m,WML,MF,RF", "2026-10,3,4.0,0.4"]
    monkeypatch.setattr(sources.urllib.request, "urlopen", lambda url, timeout: io.BytesIO(b"<html>"))
    assert "kept the old copy" in sources.fetch_iima(tmp_path, date(2026, 12, 25))
    (tmp_path / "iima_market.csv").unlink()
    with pytest.raises(ValueError, match="no market history"):  # not a late crash in the next step
        sources.fetch_iima(tmp_path, date(2026, 12, 25))


def _nse(calls, sessions):
    import io
    import zipfile

    def get(url):
        calls.append(url)
        for d in sessions:
            if f"sec_bhavdata_full_{d:%d%m%Y}" in url:
                return f"SYMBOL, SERIES, DATE1, PREV_CLOSE\nABC, EQ, {d:%d-%b-%Y}, 10\n".encode()
            if f"ind_close_all_{d:%d%m%Y}" in url:
                return b"Index Name,Index Date,Closing Index Value\nNifty 500,x,100\n"
            if f"historical/EQUITIES/{d:%Y}/{d:%b}".upper() in url.upper() and f"PR{d:%d%m%y}" in url:
                z = io.BytesIO()
                with zipfile.ZipFile(z, "w") as f:
                    f.writestr(f"Bc{d:%d%m%y}.csv", "SERIES,SYMBOL,SECURITY,RECORD_DT,BC_STRT_DT,BC_END_DT,EX_DT,ND_STRT_DT,ND_END_DT,PURPOSE\n"
                               "EQ,ABC ,ABC LTD,05/01/2026,,,05/01/2026,,,FV SPLIT RS.10 TO RS.2\nEQ,XYZ,XYZ LTD,,,,,,,AGM\n")
                return z.getvalue()
        return None

    return get


def test_recent_reports_are_asked_for_once_and_holidays_only_when_settled(tmp_path):
    from datetime import date
    calls, sessions = [], [date(2026, 1, 1), date(2026, 1, 2), date(2026, 1, 5)]
    assert sources.fetch_recent(tmp_path, date(2026, 1, 7), _nse(calls, sessions), log=lambda *_: None) == 3
    assert (tmp_path / "bhav_recent/holidays.txt").read_text().split() == ["2026-01-03"]  # 4 to 7 January are asked for again
    calls.clear()
    assert sources.fetch_recent(tmp_path, date(2026, 1, 7), _nse(calls, sessions), log=lambda *_: None) == 0
    assert sum("sec_bhavdata" in c for c in calls) == 3 and not any("PR" in c for c in calls)
    a = sources.recent_actions(tmp_path / "bhav_recent")
    assert a.to_dict("records") == [{"name": "ABC", "subject": "FV SPLIT RS.10 TO RS.2", "d": pd.Timestamp("2026-01-05")}]
    assert adjust.subject_factor(a["subject"].iat[0]) == 5


def test_a_copy_of_an_earlier_session_is_a_holiday_not_a_session(tmp_path):
    from datetime import date

    def get(url):  # NSE answering Saturday with Friday's file
        return b"SYMBOL, SERIES, DATE1, PREV_CLOSE\nABC, EQ, 02-Jan-2026, 10\n" if "sec_bhavdata" in url else None

    assert sources.fetch_recent(tmp_path, date(2026, 1, 3), get, log=lambda *_: None) == 1
    assert [p.name for p in (tmp_path / "bhav_recent").glob("sec_*.csv")] == ["sec_2026-01-02.csv"]


def test_a_refusal_by_nse_is_not_taken_for_a_holiday(tmp_path):
    import urllib.error
    from datetime import date

    def get(url):
        raise urllib.error.HTTPError(url, 403, "Forbidden", {}, None)

    with pytest.raises(urllib.error.HTTPError):
        sources.fetch_recent(tmp_path, date(2026, 1, 7), get)
    assert not (tmp_path / "bhav_recent/holidays.txt").exists()


def test_recent_actions_without_a_header_are_read_by_position(tmp_path):
    (tmp_path / "actions_2026-01-01.csv").write_text("EQ,ABC,ABC LTD,02/01/2026, , ,13/01/2026,,,BONUS 1:1\n")
    a = sources.recent_actions(tmp_path)
    assert a["d"].iat[0] == pd.Timestamp("2026-01-13") and a["name"].iat[0] == "ABC"
    assert sources.recent_actions(tmp_path / "none").empty


def test_agents_may_not_rebuild_the_shared_panel(monkeypatch):
    from investbot.nse.store import Store
    monkeypatch.setenv("INVESTBOT_AGENT", "1")
    with pytest.raises(ValueError, match="agents may read"):
        Store().build(fetch=False)


def _audit(**kw):
    from datetime import date

    from investbot.nse import audit
    s = pd.bdate_range("2023-01-02", "2026-12-31")
    base = dict(sessions=s, breadth=pd.Series(2500, s), external=pd.DataFrame(
        {"series": ["wml", "market"], "correlation": [0.86, 0.96]}), today=date(2027, 1, 1))
    return audit.hard_checks(**(base | kw))


def test_audit_passes_good_data_and_names_each_fault():
    from datetime import date
    s = pd.bdate_range("2023-01-02", "2026-12-31")
    assert _audit() == []
    assert "days old" in _audit(today=date(2027, 1, 8))[0]
    short = s[s <= "2026-12-23"]
    faults = _audit(sessions=short, breadth=pd.Series(2500, short))
    assert any("2026-12 is incomplete" in f for f in faults)
    hole = s[~((s.year == 2025) & (s.month < 3))]
    assert _audit(sessions=hole, breadth=pd.Series(2500, hole)) == ["2025 has only 218 sessions"]
    b = pd.Series(2500, s)
    b.iloc[-1] = 1900
    assert "usual 2500" in _audit(breadth=b)[0]
    weak = pd.DataFrame({"series": ["wml", "market"], "correlation": [0.5, float("nan")]})
    assert len(_audit(external=weak)) == 2
    assert "OLDCO" in _audit(held_missing=["OLDCO"])[0]


def test_every_implementing_agent_is_the_latest_sonnet_at_high_effort():
    from pathlib import Path
    root = Path(__file__).resolve().parents[1] / "tools/agents"
    run = (root / "run.sh").read_text()
    assert "\nWORKER_MODEL=sonnet\nWORKER_EFFORT=high\n" in run and "model=$WORKER_MODEL; effort=$WORKER_EFFORT" in run
    assert "s/^model:" not in run and "\nmodel:" not in (root / "prompts/planner.md").read_text()


def test_the_raw_file_can_be_built_again_over_an_existing_one(tmp_path):
    head = "SYMBOL, SERIES, DATE1, PREV_CLOSE, OPEN_PRICE, HIGH_PRICE, LOW_PRICE, LAST_PRICE, CLOSE_PRICE, AVG_PRICE, TTL_TRD_QNTY, TURNOVER_LACS, NO_OF_TRADES, DELIV_QTY, DELIV_PER\n"
    f = tmp_path / "sec_2026-01-02.csv"
    f.write_text(head + "ABC, EQ, 02-Jan-2026, 10, 10, 11, 9, 10, 10.5, 10, 1000, 0.1, 5, 500, 50\n")
    for _ in range(3):
        raw.build_raw({"sec": [f]}, tmp_path / "raw_recent.parquet")
    assert len(pd.read_parquet(tmp_path / "raw_recent.parquet")) == 1
    assert sorted(p.name for p in tmp_path.glob("*.parquet")) == ["raw_recent.parquet"]
