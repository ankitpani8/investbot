# Pre-registration: weekly decisions, buying gold with the trend, borrowing, and how long to paper trade

Written 2026-12-26, **before** any code of this study. Committed first: `git log` shows it older than the code.
Asked by Ankit: why monthly and not weekly, why 12 months of paper, should gold purchases follow the trend, does margin (MTF) help?

**Known before writing:** all monthly results (`slow_factors`, `risk_rules`, `mix`). No weekly run of these books has been made. TECH_SCORE and its
families had no rank correlation with returns 1, 5 or 20 days ahead, and lost 4-22% a year to costs: that was a different, faster kind of signal.

## Part A: weekly decisions (4 tests)
One grid: the last session of every week, 2004-12-31 to 2026-12. Same universe rule, features, 30 names, keep-rank, charges, slippage by
liquidity and tax as the monthly study, features sampled at the week-end, orders at the next session's open. The reference decides at the last week-end of each
month **on the same grid**, so both have the same valuation dates.

| test | what is weekly |
|---|---|
| COMBO, MOMVOL | the whole decision |
| MOMTREND | the whole decision; the move to cash uses a 43-week average |
| MOMTREND-X | only the move to cash and back; the list of names stays the month's |

**Passes when all hold:** after-tax CAGR above the monthly reference in the whole window and in both halves (split 2015-12-31); one-sided block bootstrap of
the mean weekly difference (block 26 weeks, 5000 draws, seed 20261225), BH q < 0.10 over the 4. A pass earns a watched line in the paper
report, nothing else. Reported beside it: turnover, charges, tax, Sharpe, worst fall.
**Timing luck (descriptive):** the same monthly rule deciding every 4th week, started in week 0, 1, 2 or 3. The spread shows how large a difference means nothing.

## Part B: gold
**B1, timing the purchases (2 tests).** Rs 100 arrives every month from 1980-01. FLAT buys gold with it at once. TREND buys only while gold (in rupees) is at or
above its 10-month average and otherwise lets the money wait at the T-bill rate after 30% tax, putting all of it in when the trend returns. DIP is the opposite.
Signal at a month's end, purchase at the next month's price. World price x exchange rate, monthly **averages** (they make trends look
smoother than they were, which flatters TREND). T-bill 8% before 1994, IIMA after. All 10-year windows starting each month.
**Passes when** the final value beats FLAT in at least 60% of windows starting before 2000 **and** of those starting later, and the median lead is above 1%
in both. Overlapping windows: this is weak evidence either way.
**B2, how much (descriptive).** The balanced mix with 10, 15 and 20% gold, the extra taken from equity, from debt, or half each; 2005-2026, rebalanced yearly,
with gold's lead over the T-bill whole, halved and gone. The amount is Ankit's decision; no rule is chosen here.

## Part C: borrowing (descriptive)
INDEX, MOMVOL, MOMTREND at 1x, 1.25x, 1.5x and 2x, reset monthly, borrowed money at 14.95% a year (Groww's MTF rate, December 2026) and 0.1% on what is bought or
sold to reset, no borrowing while the rule is in cash. Interest is not set off against tax. With the lead over the index whole and halved. Reported: return,
Sharpe, worst fall, and the return the borrowed part must make to break even. Monthly data understates margin calls, which happen within the month.

## Part D: how long to paper trade (descriptive)
For windows of 3, 6, 12, 24, 36 and 60 months: how often each book trailed the index with its historical lead, and how often a book with **no** lead (the mean
difference removed) would have looked ahead. If the two overlap widely, a window of that length can't tell a good book from a useless one.
