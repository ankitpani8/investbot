"""
What InvestBot hands to Dynora: one row of its ``signals`` table. See docs/DYNORA_CONTRACT.md.

Dynora owns the household plan (emergency money, goals, how much equity). InvestBot owns two things only:
what sits *inside* the equity bucket, and long-run return and risk assumptions for it. It never sends rupees.
"""

from __future__ import annotations

import json
from datetime import date

VERSION = 1
STATUSES = ("research", "paper", "live")
BUCKETS = ("equity", "debt", "gold", "cash", "intl")
MAX_SHARE_OF_EQUITY = 25  # percent, also when live
MAX_TILT = 10  # percentage points per bucket


def equity_assumption(risk_free: float, premium: float, vol: float) -> dict:
    """Percent. Today's short rate plus the long-run premium of the *index*. The sleeve's edge is never added."""
    return {"ret": round(risk_free + premium, 1), "vol": round(vol, 1)}


def build(
    *, status: str, as_of: date, holdings: list[str], equity: dict, evidence: dict, views: dict | None = None,
    paper_months: int = 0, names: int = 30, capacity: float = 0.0,
) -> dict:
    if status not in STATUSES:
        raise ValueError(f"status must be one of {STATUSES}")
    views = {b: float((views or {}).get(b, 0)) for b in BUCKETS}
    if any(abs(v) > MAX_TILT for v in views.values()):
        raise ValueError(f"a tilt may not exceed {MAX_TILT} percentage points")
    if status != "live" and any(views.values()):
        raise ValueError("only a live signal may tilt the household plan")
    return {
        "source": "InvestBot", "as_of": as_of.isoformat(), "status": status, "views": views,
        "payload": {
            "version": VERSION, "assumptions": {"equity": equity},
            "sleeve": {
                "name": f"Steady momentum, {names} NSE companies", "benchmark": "NIFTY 500",
                "max_share_of_equity": MAX_SHARE_OF_EQUITY, "paper_months": paper_months, "holdings": holdings,
                "capacity_crore": round(capacity / 1e7),
            },
            "evidence": evidence,
        },
    }


def to_sql(row: dict) -> str:
    """An insert for the Supabase SQL editor (literals quoted; needs Dynora migration 0002)."""
    q = lambda s: "'" + s.replace("'", "''") + "'"  # noqa: E731
    return (
        "insert into public.signals (source, as_of, status, views, payload) values ("
        f"{q(row['source'])}, {q(row['as_of'])}, {q(row['status'])}, {q(json.dumps(row['views']))}::jsonb, "
        f"{q(json.dumps(row['payload']))}::jsonb);"
    )
