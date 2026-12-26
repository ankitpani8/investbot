"""Results filings: the right quarter, the right figures, and a collector that can be stopped."""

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


def test_the_collector_resumes_and_only_wants_what_it_is_told(tmp_path):
    f, asked = _folder(tmp_path), []

    def get(name):
        asked.append(name)
        return {"5.xml": None, "3.xml": b"<broken"}.get(name, _xml(("OneD", QUARTER)))

    quiet = dict(get=get, pause=0, log=lambda x: None, sleep=lambda s: None)
    ticks = iter([0, 0, 0, 999])
    assert filings.collect(f, 1, clock=lambda: next(ticks), **quiet)["read now"] == 2
    assert asked == ["5.xml", "4.xml"]  # newest first
    assert filings.collect(f, 1, {"A"}, **quiet)["read now"] == 2 and asked[2:] == ["2.xml", "0.xml"]
    assert filings.collect(f, 1, **quiet) == {"read now": 2, "read in all": 6, "listed": 6}
    d = pd.read_csv(f / "results.csv").set_index("file")
    assert d.loc["5.xml", "status"] == "missing" and d.loc["3.xml", "status"].startswith("unreadable") and d.loc["4.xml", "revenue"] == 100


def test_a_refusal_stops_the_collector_and_loses_nothing(tmp_path):
    def refused(name):
        raise ConnectionError("no")

    f = _folder(tmp_path)
    assert filings.collect(f, 1, get=refused, pause=0, log=lambda x: None, sleep=lambda s: None)["read now"] == 0
    assert not (f / "results.csv").exists()
