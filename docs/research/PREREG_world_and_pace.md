# Pre-registration: other countries, missing information, and a pace for each indicator

Written 2026-12-26, **before** any code of this study. Committed first. Ankit's ideas: (1) let each indicator be reviewed at its own pace, because big deals are known the same evening
while trends move slowly; (2) paper trade several markets around the world at once.

**What exists today:** every indicator is read once a month. Windows differ (21 to 756 sessions), the *review* does not. The parked `multi_timeframe.py` aligns 15-minute, hourly and daily bars; nothing uses it.
Weekly review of everything was tested (`cadence_2026-12.md`, 0 of 4). A separate pace per indicator was not. Block and bulk deals: planned as confirmation only, never collected; the public registers found
start in 2026, so they can't be tested on history yet. Their footprint in volume can.

## Part A: does the rule work where nobody here has looked? (4 tests)
Data: JKP Global Factor Data (Jensen, Kelly and Pedersen 2023, CC BY-NC 4.0), monthly long-short returns, capped value weights, to 2025-12, via github.com/Tonyshrewd/International-Heterogeneity-in-Equity-Factor-Exposures.
Our rule's nearest relative there: **half `ret_12_1` (momentum), half `rvol_21d` (low volatility)**, no costs, no tax. Countries: median of at least 100 stocks behind both factors since 2005 and a complete record 2005-01 to 2025-12;
India is left out of the tests. Tests, one-sided at 0.05 with BH over the 4: mean above zero for the equal-weighted average of (1) all countries, (2) Europe, (3) Asia-Pacific, (4) Americas plus Middle East and Africa; block bootstrap, block 6.
Reported: share of countries above zero, each country's Sharpe, both halves, and the average correlation between countries.
**How much faster several markets answer:** with K markets whose monthly leads correlate at r, the evidence of K markets is worth K / (1 + (K-1) r) markets. From the measured r.

## Part B: which missing information has paid? (descriptive)
The 13 JKP themes. For each theme outside momentum and low risk: the Sharpe of (1/3 momentum, 1/3 low risk, 1/3 theme) less that of (half, half), all scaled to the same volatility over the window, in India 2005-2015 and 2016-2025
and, as the check that it isn't only India's luck, the median over the other countries. A theme is **worth buying data for** when the gain is positive in both Indian halves and in at least 60% of the other countries. Long-short, before costs:
it ranks information, it does not promise a return.

## Part C: a pace for each indicator (6 tests)
**How fast news fades (descriptive).** From 2005 on LIQ, known at the close of day t, bought at the next open: average return less the average of all eligible companies over sessions 1-5, 6-21, 22-63 and 64-126.
Events: SURGE-UP / SURGE-DOWN (traded value at least 5 times its 126-session median and the price up / down more than 3%: the footprint of a big buyer or seller); BREAKOUT (first 252-session high close in 60 sessions: resistance); BREAKDOWN
(first close below the 200-session average in 60 sessions: support); RESULTS-UP / RESULTS-DOWN (reaction in the best / worst tenth of the last year's reactions, from 2018-08); DELIVERED (delivered value at least 3 times its 252-session average on an up day, from 2020-10).
A round trip costs about 0.7% here before 20% short-term tax: a signal must beat that inside its own life.

**Strategies (weekly grid of `cadence_2026-12.md`, same simulator).** The slow list (COMBO or MOMVOL) is set at the last week-end of each month. Events of the week are read every week-end:
- FASTOUT: a company with SURGE-DOWN, BREAKDOWN or RESULTS-DOWN that week goes to the end of the list until the next month's list, so it is sold and replaced;
- FASTIN: a company in the best 150 of the list with SURGE-UP, BREAKOUT or RESULTS-UP in the last 13 weeks counts as one of the first 30, newest event first;
- OWNPACE: both.
3 rules x 2 bases = 6 tests against the same base decided monthly on the same grid. **Pass:** after-tax CAGR above the base in the whole window and both halves (split 2015-12-31), one-sided block bootstrap of the weekly difference (block 26), BH q < 0.10.

## Part D: a paper book in several countries (no test: it starts now)
Rule, sizes and settings are India's registered ones, copied without tuning. Markets are chosen before their numbers are seen, by: free daily data, at least 100 liquid companies, open to foreign investors, spread over regions.
No market is dropped later because it does badly.
