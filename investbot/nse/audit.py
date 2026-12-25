"""Is the panel fit to decide on? Pure checks on frames; an empty list means yes. A failure stops ``slow decide``."""

from __future__ import annotations

from datetime import date

import pandas as pd

MIN_SESSIONS, MIN_WML, MIN_MARKET = 235, 0.80, 0.90
MAX_AGE_DAYS, MAX_MONTH_GAP = 5, 3
MIN_COMPANIES, MAX_BREADTH_CHANGE = 1500, 0.15


def hard_checks(
    sessions: pd.DatetimeIndex, breadth: pd.Series, external: pd.DataFrame | None, today: date, held_missing: list[str] = (),
) -> list[str]:
    """``breadth``: companies priced per session. ``external``: ``study.external_check``. ``held_missing``: paper
    holdings without a price in the newest month."""
    out, last = [], sessions[-1]
    years = pd.Series(1, sessions).groupby(sessions.year).sum()
    thin = years[(years.index > sessions[0].year + 1)  # NSE's first full year was a patchy one
                 & (years.index < last.year) & (years < MIN_SESSIONS)]
    out += [f"{y} has only {n} sessions" for y, n in thin.items()]
    if (today - last.date()).days > MAX_AGE_DAYS:
        out.append(f"the newest session is {last:%Y-%m-%d}, {(today - last.date()).days} days old")
    month = pd.Timestamp(today).to_period("M") - 1
    inside = sessions[sessions.to_period("M") == month]
    final = pd.bdate_range(end=month.end_time.normalize(), periods=1)[0]
    if not len(inside) or (final - inside[-1]).days > MAX_MONTH_GAP:
        out.append(f"{month} is incomplete: its last session here is {f'{inside[-1]:%Y-%m-%d}' if len(inside) else 'missing'}")
    recent = breadth.iloc[-60:]
    if recent.iloc[-1] < MIN_COMPANIES:
        out.append(f"only {recent.iloc[-1]} companies have a price on the newest session")
    if abs(recent.iloc[-1] / recent.median() - 1) > MAX_BREADTH_CHANGE:
        out.append(f"{recent.iloc[-1]} companies priced against a usual {recent.median():.0f}")
    if external is not None:
        c = external.set_index("series")["correlation"]
        if not c["wml"] >= MIN_WML:
            out.append(f"momentum correlation with the IIMA library is {c['wml']:.2f}, below {MIN_WML}")
        if not c["market"] >= MIN_MARKET:
            out.append(f"market correlation with the IIMA library is {c['market']:.2f}, below {MIN_MARKET}")
    if held_missing:
        out.append(f"paper holdings without a recent price (check for a delisting or rename): {', '.join(held_missing)}")
    return out
