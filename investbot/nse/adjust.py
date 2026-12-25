"""
Split, bonus, demerger and capital-reduction factors for one company's raw daily series.

NSE's PREVCLOSE is the previous *raw* close, also on an ex-date, so it does not reveal the factor. Evidence,
strongest first:

1. ``act``  the exchange's corporate-action subject ("Bonus 1:1", "Face value split from Rs 10 to Rs 2"),
            accepted only when the price moved by that ratio within 3 sessions of the ex-date;
2. ``eod``  a level shift between the raw close and an independently adjusted close (names still listed);
3. ``dem``  a demerger/scheme subject with a fall, and dividends above 8% of the price (``div``): the value paid
            out is treated as received, not lost;
4. ``gap``  an overnight fall that lasts and is close to a standard ratio (price bands make a true overnight fall
            of more than 28% rare);
5. ``cls``  a close-to-close fall of more than 80% that lasts: an unannounced demerger that opened at the old
            price (Satyam's fall on the day of its fraud was 78%, so real collapses stay in);
6. ``up``   a lasting overnight rise above 40%: consolidation, capital reduction or a relisting. Set to zero
            return, so the panel never credits a gain nobody could have traded.

Factors use later prices to confirm themselves. That is data cleaning, not a signal: a factor only rescales the
history before it, so returns between two dates never depend on anything after the later date.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

_RATIOS = np.array(sorted(1 / k for k in (
    1.2, 1.25, 4 / 3, 1.4, 1.5, 1.6, 5 / 3, 1.75, 2, 2.4, 2.5, 3, 4, 5, 6, 20 / 3, 7.5, 8, 10, 12.5, 15, 20, 25, 50, 100
)))
FALL, RISE = 0.72, 1.40
CLOSE_COLLAPSE = 0.20
SPECIAL_DIVIDEND = 0.08
MIN_PRICE = 2.0  # below this one 5-paise tick is a 2.5% move and overnight ratios are noise


def subject_factor(subject: str) -> float:
    """Share multiplier in a corporate-action subject; 1.0 when it is not a split or bonus."""
    t, k = subject.lower(), 1.0
    m = re.search(r"split|splt|sub-?\s?division|\bfv ?spl|\bfv ", t)
    if m and "consolid" not in t:
        x = re.search(r"(\d+\.?\d*)[/\- a-z.]+?(\d+\.?\d*)", t[m.start():])
        if x and float(x[2]) > 0:
            k *= float(x[1]) / float(x[2])
    x = re.search(r"bonus[^\d]*(\d+) ?: ?(\d+)", t)
    if x and not re.search(r"deb|pref", t) and int(x[2]) > 0:
        k *= 1 + int(x[1]) / int(x[2])
    return k if 1.0 < k <= 100 else 1.0


def subject_dividend(subject: str) -> float:
    """Rupees per share of the cash dividends in a subject (0.0 when none, or stated as % of face value)."""
    t = subject.lower()
    if "div" not in t or "revised" in t:
        return 0.0
    t = re.split(r"split|sub-?\s?division|bonus", t)[0]
    return sum(float(x) for x in re.findall(r"r[se]\.?\s*-?\s*(\d+(?:\.\d+)?)", t))


def is_scheme(subject: str) -> bool:
    return bool(re.search(r"demerger|scheme|spin|reduction", subject.lower()))


def detect_factors(
    dates: np.ndarray,
    open_: np.ndarray,
    close: np.ndarray,
    actions: list[tuple[np.datetime64, float, bool, float]] | None = None,
    reference_close: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """(k, source) per session: every price *before* session j is to be divided by ``k[j]``.

    ``actions``: (ex-date, factor or 1.0, is_scheme, dividend per share). ``reference_close``: adjusted closes on ``dates``, NaN
    where missing.
    """
    n = len(close)
    k, src = np.ones(n), np.full(n, "", dtype="U4")
    if n < 2:
        return k, src
    op = np.where(open_ > 0, open_, close)
    gap = np.r_[1.0, op[1:] / close[:-1]]
    day_gap = np.r_[1, np.diff(dates.astype("datetime64[D]")).astype(int)]

    move = np.r_[1.0, close[1:] / close[:-1]]
    for j in np.flatnonzero((gap < FALL) | (gap > RISE) | (move < CLOSE_COLLAPSE)):
        if close[j - 1] < MIN_PRICE and close[j] < MIN_PRICE:
            continue
        lasting = np.log(np.median(close[j:j + 5]) / np.median(close[max(0, j - 5):j]))
        if move[j] < CLOSE_COLLAPSE and move[j] < 0.5 * gap[j]:
            if abs(lasting - np.log(move[j])) < 0.5 and day_gap[j] <= 45:
                k[j], src[j] = 1 / move[j], "cls"
            continue
        if abs(lasting - np.log(gap[j])) > (0.5 if gap[j] < 0.3 else 0.25):
            continue
        if gap[j] > 1:
            k[j], src[j] = 1 / gap[j], "up"
        else:
            r = _RATIOS[np.argmin(np.abs(np.log(gap[j] / _RATIOS)))]
            if abs(np.log(gap[j] / r)) < 0.12 and day_gap[j] <= 45:
                k[j], src[j] = 1 / r, "gap"

    for ex, factor, scheme, dividend in actions or ():
        j = int(np.searchsorted(dates, ex))
        if j <= 0 or j >= n or (dates[j] - ex).astype("timedelta64[D]").astype(int) > 10:
            continue
        if factor > 1.02:
            near = np.arange(max(1, j - 3), min(n, j + 4))
            z = near[np.argmin(np.abs(np.log(gap[near] * factor)))]
            if abs(np.log(gap[z] * factor)) < 0.18:
                k[z], src[z] = factor, "act"
        elif scheme and day_gap[j] <= 10 and (gap[j] < 0.88 or move[j] < 0.6):
            k[j], src[j] = 1 / (gap[j] if gap[j] < 0.88 else move[j]), "dem"
        elif dividend > SPECIAL_DIVIDEND * close[j - 1] and gap[j] < 1 - dividend / close[j - 1] / 2:
            if dividend < close[j - 1]:
                k[j], src[j] = close[j - 1] / (close[j - 1] - dividend), "div"

    if reference_close is not None:
        ok = np.flatnonzero(np.isfinite(reference_close) & (reference_close >= 1))
        if len(ok) > 10:
            level = np.log(close[ok] / reference_close[ok])
            jump = level[:-1] - level[1:]
            for p in np.flatnonzero(np.abs(jump) > 0.04):
                j = ok[p + 1]
                shift = np.median(level[max(0, p - 6):p + 1]) - np.median(level[p + 1:p + 8])
                if abs(shift - jump[p]) > 0.03 or ok[p] != j - 1 or abs(np.log(gap[j]) + shift) > 0.35:
                    continue
                if src[j] == "div":
                    continue
                if src[j] in ("", "gap", "up") or abs(np.log(k[j]) - shift) > 0.03:
                    k[j], src[j] = np.exp(shift), "eod"
    return k, src


def back_adjust(k: np.ndarray) -> np.ndarray:
    """Divisor per session: the product of the factors of every *later* session."""
    after = np.cumprod(k[::-1])[::-1]
    return np.r_[after[1:], 1.0]
