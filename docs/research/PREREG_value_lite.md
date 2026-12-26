# Pre-registration: the parts of value and seasonality we can already compute

Written 2026-12-26, **before** the code. Committed first. Part B of `PREREG_world_and_pace.md` found that value would have added most to our rule in India (both halves) and in 20 of 21 other countries, and seasonality in both
Indian halves too. Real value needs balance sheets we don't have. Three pieces need only prices and dividends:

| rule | score added | reason |
|---|---|---|
| REVERSAL | the lower the return from 60 to 12 months ago, the better; needs 60 months of record, none = 0.5 | the price-only relative of cheapness |
| YIELD | dividends of the last 365 days / price; non-payers rank last; from 2010-01 | cash return on the price |
| SEASON | average return of the coming calendar month in years 2 to 5 back (year 1 is inside momentum); at least 3 of 4, none = 0.5 | results, budgets and festivals recur |

Everything else as in `PREREG_improve.md`: score = 2/3 the base's percentile + 1/3 the rule's percentile, COMBO and MOMVOL, 30 names, five decision days, after costs and tax, same pass rule (return and Sharpe above the base in the
whole window and both halves, block bootstrap of the Sharpe difference, BH q < 0.10), here over **6 tests**. YIELD: 2010-01 to 2026-12, halves split at 2018-06. The returns leave out dividends for both sides, which works against YIELD; its result with dividends is shown beside it.
A pass earns a paper book. No pass still leaves the question open for real value, measured from accounts.
