"""
The monthly Claude review (limits agreed with Ankit on 2026-12-26, docs/paper/README.md).

Claude gets one packet of facts and no tools, and returns JSON. This module builds the packet's numbers, refuses an answer
that breaks the limits, and renders what is saved. The reviewer can't change settings, the champion or the log: nothing here
writes them, and a test plan it proposes waits in ``docs/paper/proposals`` until Ankit moves it.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from investbot.slow.portfolio import Market, Run

JUMP = 0.20  # a move in one session worth a second look
MAX_TESTS, MAX_WATCH, MAX_FAULTS = 12, 3, 5
LIMITS = {"summary": 700, "gained": 700, "lost": 700, "versus_history": 500}
PLAN = {"title": 90, "idea": 700, "new_information": 500, "rule": 900, "pass_rule": 700, "why_it_may_fail": 500}


def contributions(run: Run, market: Market, names: dict[str, str], first: pd.Timestamp, last: pd.Timestamp) -> pd.DataFrame:
    """Rupees made or lost per company between two month-ends, before costs: value change minus what was bought, plus what was sold."""
    a, b = market.ends.get_loc(first), market.ends.get_loc(last)
    price = pd.DataFrame(market.close[: b + 1]).ffill().to_numpy()
    held = np.zeros(len(market.roots))
    start, flow = np.zeros(len(market.roots)), np.zeros(len(market.roots))
    for day, side, r, quantity, paid, _ in run.orders:
        when, sign = pd.Timestamp(day), 1 if side == "BUY" else -1
        if when > last:
            continue
        held[r] += sign * quantity
        if when <= first:
            start[r] += sign * quantity
        else:
            flow[r] += sign * quantity * paid
    pnl = np.nan_to_num(held * price[b]) - np.nan_to_num(start * price[a]) - flow
    touched = (held != 0) | (start != 0) | (flow != 0)
    out = pd.DataFrame({"company": [names.get(x, x) for x in market.roots[touched]], "rupees": pnl[touched],
                        "still_held": held[touched] > 0, "price_change": (price[b] / price[a] - 1)[touched]})
    return out.sort_values("rupees", ascending=False).reset_index(drop=True)


def data_flags(daily: pd.DataFrame, sessions: int) -> list[str]:
    """Things in the held companies' prices that a person should look at. ``daily``: company, d, c (adjusted), raw."""
    out = []
    for company, g in daily.sort_values("d").groupby("company"):
        move, factor = g["c"].pct_change(), (g["raw"] / g["c"]).round(6)
        for d, x in zip(g["d"], move):
            if abs(x) > JUMP:
                out.append(f"{company} moved {100 * x:+.1f}% on {d:%Y-%m-%d} after adjustment")
        if factor.nunique() > 1 and (factor / factor.iloc[0] - 1).abs().max() > 0.005:
            out.append(f"{company}: the price was adjusted for a corporate action in the month")
        if len(g) < sessions:
            out.append(f"{company} traded on {len(g)} of {sessions} sessions")
    return out


def place_in_history(lead: float, history: np.ndarray) -> float:
    """Share of past months in which the lead over the index was at least this bad."""
    return float((np.asarray(history) <= lead).mean())


def quarter(day: date) -> str:
    return f"{day.year}-Q{(day.month - 1) // 3 + 1}"


def _numbers(text: str) -> list[float]:
    return [float(x.replace(",", "")) for x in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", text)]


def unsupported(text: str, packet: str) -> list[str]:
    """Numbers in the review that are not in the packet, allowing for rounding and for shares written as percentages."""
    known = np.array(_numbers(packet) or [0.0])
    known = np.concatenate([known, known * 100, known / 1000, known / 1e5])
    bad = []
    for raw in re.findall(r"(?<![\w.])\d[\d,]*(?:\.\d+)?", text):
        x = float(raw.replace(",", ""))
        places = len(raw.split(".")[1]) if "." in raw else 0
        if x > 12 and not (np.abs(known - x) <= 0.5 * 10.0**-places + 1e-9).any():
            bad.append(raw)
    return sorted(set(bad))


def parse(answer: str) -> dict:
    """The JSON object in Claude's answer. Raises ValueError with a reason Claude can act on."""
    m = re.search(r"\{.*\}", answer, re.S)
    if not m:
        raise ValueError("the answer holds no JSON object")
    try:
        x = json.loads(m[0])
    except json.JSONDecodeError as exc:
        raise ValueError(f"the JSON can't be read: {exc}") from None
    for key, longest in LIMITS.items():
        if not isinstance(x.get(key), str) or not x[key].strip():
            raise ValueError(f"'{key}' must be a non-empty text")
        if len(x[key]) > longest:
            raise ValueError(f"'{key}' has {len(x[key])} characters, the limit is {longest}")
    for key, most in (("data_faults", MAX_FAULTS), ("watch", MAX_WATCH)):
        if not isinstance(x.get(key), list) or len(x[key]) > most or not all(isinstance(i, str) and 0 < len(i) <= 300 for i in x[key]):
            raise ValueError(f"'{key}' must be a list of at most {most} texts of up to 300 characters")
    plan = x.get("test_plan")
    if plan is not None:
        if not isinstance(plan, dict):
            raise ValueError("'test_plan' must be null or an object")
        for key, longest in PLAN.items():
            if not isinstance(plan.get(key), str) or not 0 < len(plan[key].strip()) <= longest:
                raise ValueError(f"test_plan '{key}' must be a text of up to {longest} characters")
        if not isinstance(plan.get("tests"), int) or not 1 <= plan["tests"] <= MAX_TESTS:
            raise ValueError(f"test_plan 'tests' must be a whole number from 1 to {MAX_TESTS}")
    extra = set(x) - set(LIMITS) - {"data_faults", "watch", "test_plan"}
    if extra:
        raise ValueError(f"unknown fields: {', '.join(sorted(extra))}")
    return x


def save(answer: dict, packet: str, month: str, today: date, folder: Path) -> list[Path]:
    """Write the review and, if this quarter has none yet, its test plan. Never overwrites, never writes anything else."""
    review, proposals = folder / "reviews" / f"{month}.md", folder / "proposals"
    if review.exists():
        raise ValueError(f"{month} already has a review")
    plan, note, out = answer.get("test_plan"), "None this month.", [review]
    if plan and list(proposals.glob(f"{quarter(today)}*.md")):
        note = f"One was offered and dropped: {quarter(today)} already has its test plan."
    elif plan:
        slug = re.sub(r"[^a-z0-9]+", "-", plan["title"].lower()).strip("-")[:40] or "plan"
        path = proposals / f"{quarter(today)}-{slug}.md"
        proposals.mkdir(parents=True, exist_ok=True)
        path.write_text(f"""# {plan['title']}

**Status: waiting for Ankit.** Written by the monthly Claude review on {today}. Nothing runs from this file. If approved, it becomes a
`docs/research/PREREG_*.md`, committed before any code. Tests: {plan['tests']}.

**Idea.** {plan['idea']}

**What is new about it.** {plan['new_information']}

**Rule.** {plan['rule']}

**Passes when.** {plan['pass_rule']}

**Why it may fail.** {plan['why_it_may_fail']}
""")
        note = f"[{plan['title']}](../proposals/{path.name}): waiting for Ankit."
        out.append(path)
    words = " ".join([*(answer[k] for k in LIMITS), *answer["data_faults"], *answer["watch"]])
    bad = unsupported(words, packet)
    bullets = lambda xs: "\n".join(f"- {i}" for i in xs) or "None."  # noqa: E731
    review.parent.mkdir(parents=True, exist_ok=True)
    review.write_text(f"""# Review of {month}

Written by Claude on {today} from the paper records alone. It can't change settings, the champion or the log. Not investment advice.
{f"**Numbers not found in the records, so don't rely on them: {', '.join(bad)}.**" if bad else "Every number above 12 was found in the records."}

{answer['summary']}

**What made money.** {answer['gained']}

**What lost money.** {answer['lost']}

**Is this month unusual?** {answer['versus_history']}

**Possible data faults**

{bullets(answer['data_faults'])}

**To check next month**

{bullets(answer['watch'])}

**Test plan.** {note}
""")
    return out
