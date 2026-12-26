"""Results filings: the right quarter, the right figures, and a collector that can be stopped."""

import multiprocessing
import os
import signal
import threading
import time

import pandas as pd
import pytest

from investbot.nse import filings


def _xml(*contexts, extra=""):
    body = "".join("".join(f'<f:{k} contextRef="{ref}">{v}</f:{k}>' for k, v in items.items()) for ref, items in contexts)
    return f'<?xml version="1.0"?><x:xbrl xmlns:x="x" xmlns:f="f">{body}{extra}</x:xbrl>'.encode()


QUARTER = {"DateOfStartOfReportingPeriod": "2025-01-01", "DateOfEndOfReportingPeriod": "2025-03-31", "RevenueFromOperations": "100", "ProfitLossForPeriod": "20",
           "PaidUpValueOfEquityShareCapital": "50", "FaceValueOfEquityShareCapital": "5", "NatureOfReportStandaloneConsolidated": "Consolidated"}
YEAR = {**QUARTER, "DateOfStartOfReportingPeriod": "2024-04-01", "RevenueFromOperations": "400", "ProfitLossForPeriod": "70"}


def test_the_quarter_is_read_not_the_year_to_date():
    x = filings.parse(_xml(("FourD", YEAR), ("OneD", QUARTER), ("OneI", {"EquityAttributableToOwnersOfParent": "900"})))
    assert (x["revenue"], x["profit"], x["equity"], x["end"], x["nature"]) == (100, 20, 900, "2025-03-31", "Consolidated")


def test_of_two_quarters_the_later_one_counts():
    before = {**QUARTER, "DateOfStartOfReportingPeriod": "2024-10-03", "DateOfEndOfReportingPeriod": "2024-12-31", "RevenueFromOperations": "1"}
    assert filings.parse(_xml(("A", {**before, "DateOfStartOfReportingPeriod": "2024-10-02"}), ("B", {**QUARTER, "DateOfStartOfReportingPeriod": "2024-12-31"})))["revenue"] == 100


def test_what_is_absent_stays_absent_and_traps_are_refused():
    x = filings.parse(_xml(("OneD", QUARTER)))
    assert pd.isna(x["eps"]) and pd.isna(x["equity"])
    with pytest.raises(ValueError, match="document type"):
        filings.parse(b'<?xml version="1.0"?><!DOCTYPE a [<!ENTITY b "c">]><a>&b;</a>')
    with pytest.raises(ValueError, match="no reporting period"):
        filings.parse(_xml())


def _folder(tmp_path, n=6):
    pd.DataFrame({"symbol": ["A", "B"] * (n // 2), "broadcast_ts": [f"2025-05-{i + 1:02d} 10:00:00" for i in range(n)],
                  "url": [f"https://x/{i}.xml" for i in range(n)]}).to_csv(tmp_path / "results_filings.csv", index=False)
    return tmp_path


GOOD = _xml(("OneD", QUARTER))
QUIET = dict(every=0, log=lambda x: None, sleep=lambda s: None)


def test_it_goes_on_where_it_stopped_and_tries_doubtful_files_three_times(tmp_path):
    f, asked = _folder(tmp_path), []

    def get(name):
        asked.append(name)
        return {"5.xml": None, "3.xml": GOOD[:-20]}.get(name, GOOD)

    assert filings.collect(f, 1, {"A"}, get=get, **QUIET)["left"] == 0 and sorted(asked) == ["0.xml", "2.xml", "4.xml"]
    x = filings.collect(f, 1, get=get, **QUIET)
    assert (x["saved"], x["missing"], x["broken"], x["left"]) == (4, 1, 1, 0)
    assert (asked.count("5.xml"), asked.count("3.xml"), asked.count("4.xml"), asked.count("1.xml")) == (3, 3, 1, 1)
    asked.clear()
    assert filings.collect(f, 1, get=get, **QUIET)["downloaded now"] == 0 and not asked
    assert filings.figures(f) == {"filings": 6, "without figures": 2}
    d = pd.read_csv(f / "results.csv").set_index("file")
    assert d.loc["5.xml", "status"] == "missing" and d.loc["3.xml", "status"] == "broken" and d.loc["4.xml", "revenue"] == 100


def test_half_a_file_today_is_a_whole_one_tomorrow(tmp_path):
    f, sent = _folder(tmp_path, 2), []

    def get(name):
        sent.append(name)
        return GOOD[:-20] if sent.count(name) == 1 else GOOD

    assert filings.collect(f, 1, get=get, **QUIET)["saved"] == 2


def test_a_lost_network_is_waited_out_and_a_refusal_slows_it_down(tmp_path):
    f, waits, calls = _folder(tmp_path), [], [0]

    def get(name):
        calls[0] += 1
        if calls[0] <= 9:
            raise ConnectionError("no route") if calls[0] <= 8 else filings.Refused("NSE answered 429")
        return GOOD

    x = filings.collect(f, 600, get=get, every=0.4, log=lambda x: None, sleep=waits.append)
    assert x["saved"] == 6 and x["left"] == 0
    assert [w for w in waits if w >= 30] == [30, 60, 120, 240] and waits[-1] == 0.8


def test_a_refusing_nse_is_left_alone_and_nothing_is_written_off(tmp_path):
    said = []

    def refuse(name):
        raise filings.Refused("NSE answered 403")

    x = filings.collect(_folder(tmp_path), 600, get=refuse, every=0, log=said.append, sleep=lambda s: None)
    assert x["saved"] == x["missing"] == x["broken"] == 0 and x["left"] == 6 and "stopped" in said[-1]


def test_thirty_missing_files_in_a_row_mean_the_archive_moved(tmp_path):
    x = filings.collect(_folder(tmp_path, 60), 600, get=lambda n: None, **QUIET)
    assert x["missing"] == 0 and x["left"] == 60


def test_one_file_that_always_fails_does_not_hold_up_the_rest(tmp_path):
    def get(name):
        if name == "99.xml":
            raise filings.Refused("NSE answered 500")
        return GOOD

    x = filings.collect(_folder(tmp_path, 100), 600, get=get, **QUIET)
    assert x["saved"] == 99 and x["left"] == 1


def _slow_run(folder):
    def get(name):
        time.sleep(0.01)
        return GOOD
    filings.collect(folder, 5, get=get, every=0.01, log=lambda x: None)


def test_a_killed_run_keeps_its_files_and_frees_the_lock(tmp_path):
    f = _folder(tmp_path, 600)
    p = multiprocessing.get_context("fork").Process(target=_slow_run, args=(f,))
    p.start()
    for _ in range(200):
        time.sleep(0.05)
        if (f / "filings.db").exists() and filings.progress(f)["saved"] >= 30:
            break
    with pytest.raises(ValueError, match="another window"):
        filings.collect(f, 1, get=lambda n: GOOD, **QUIET)
    os.kill(p.pid, signal.SIGKILL)
    p.join()
    had = filings.progress(f)["saved"]
    assert 30 <= had < 600
    x = filings.collect(f, 5, get=lambda n: GOOD, **QUIET)
    assert x["downloaded now"] == 600 - had and x["saved"] == 600


def test_what_nse_sends_is_checked(monkeypatch):
    class Answer:
        def __init__(self, code, body):
            self.status_code, self.body = code, body

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def iter_content(self, n):
            yield self.body

    def answer(code, body):
        monkeypatch.setattr(filings, "_session", lambda: type("S", (), {"get": lambda self, *a, **k: Answer(code, body), "close": lambda self: None})())
        monkeypatch.setattr(filings, "_mine", threading.local())
        return filings.fetch("a.xml")

    assert answer(200, GOOD) == GOOD and answer(404, b"") is None
    for code, body in ((403, b""), (503, b""), (200, b"<!DOCTYPE html><html>Access denied</html>")):
        with pytest.raises(filings.Refused):
            answer(code, body)


def test_a_dead_connection_is_replaced(monkeypatch):
    opened, now = [], [100.0]

    class Line:
        """Goes silent for good after ten idle seconds."""
        def __init__(self):
            self.last = now[0]
            opened.append(self)

        def close(self):
            pass

        def ask(self):
            if now[0] - self.last > 10 or self is hangs[0]:
                raise ConnectionError("read timed out")
            self.last = now[0]
            return GOOD

    hangs = [None]
    monkeypatch.setattr(filings, "_mine", threading.local())
    monkeypatch.setattr(filings, "_session", Line)
    monkeypatch.setattr(filings, "_ask", lambda name: filings._mine.session.ask())
    monkeypatch.setattr(filings.time, "monotonic", lambda: now[0])
    assert filings.fetch("a") == filings.fetch("b") == GOOD and len(opened) == 1  # one connection while it is busy
    now[0] += 60
    assert filings.fetch("c") == GOOD and len(opened) == 2  # not trusted after a pause
    hangs[0] = opened[-1]
    assert filings.fetch("d") == GOOD and len(opened) == 3  # a hang: once more on a new one


def test_one_slow_answer_does_not_stop_the_rest(tmp_path):
    waits, slow = [], {"7.xml": 1, "50.xml": 1}

    def get(name):
        if slow.pop(name, None):
            raise ConnectionError("read timed out")
        return GOOD

    x = filings.collect(_folder(tmp_path, 120), 600, get=get, every=0.4, log=lambda x: None, sleep=waits.append)
    assert x["saved"] == 120 and max(waits) <= 0.8
