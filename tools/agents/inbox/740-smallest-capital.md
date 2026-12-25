---
id: 740-smallest-capital
depends: []
---
# How little money does the sleeve work with?

With whole shares, Rs 1 lakh over 30 companies is Rs 3,333 each, and some shares cost more than that. Find where whole shares, minimum charges
and skipped companies start to hurt.

## Requirements
- Descriptive, so no PREREG is needed, but no rule may be chosen from it. Read `investbot/slow/portfolio.py` (`whole_shares=True`) first.
- Adjusted prices understate what a share cost in the past. Rebuild the real price: `raw` at the month-end from the month frame times
  `exec_open / c`. Add it to `Market` as an optional matrix that `simulate` uses for affordability and share counts only. `None` must leave
  every current result unchanged (test it).
- Run COMBO on LIQ from 2016-12-31 for Rs 50,000, 1, 2, 3, 5 and 10 lakh, with 30, 20 and 15 names. Report after-tax return, share of slots
  passed over, cash left idle, charges as a share of value.
- Report `docs/research/smallest_capital_<year-month>.md`, with the smallest amount that stays within 1 point a year of the Rs 10 lakh result.

## Acceptance criteria
- A hand-computed test of the real price around a 1:5 split. Suite green. Blocked (not worked around) if the panel is missing. Never download.
