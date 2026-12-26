# Pre-registration: where the return leaks, how many companies, and eight ways to improve the book

Written 2026-12-26, **before** any code of this study. Committed first. Asked by Ankit: why 30 companies, why not a rule; top funds make 15-20%, so what are we missing?

**Already seen on day 0** (`risk_rules_2026-12.md`, sensitivity grid; so these are not clean): 15, 20, 50 names; kept to rank 45 and 90; floor Rs 1 and 25 crore;
move to cash on COMBO. **Not seen:** anything over several decision days, tax-aware holding, count set by a rule, dividends, results dates, delivery volume, blends.

**Every run:** five decision days (0, 4, 8, 12, 16 sessions after the month-end), valued at month-ends, 2004-12 to 2026-12, LIQ universe, charges, slippage and tax as in
`portfolio.simulate`. A figure is the average over the five days; the monthly series tested is the mean of the five books' monthly returns.

## Part A: the leaks (descriptive)
COMBO and MOMVOL with slippage, charges and tax taken away one at a time and all together; cash dividends added (the panel's prices leave them out; the index includes them; records are complete
enough from 2009). COMBO and MOMVOL with the move to cash, share of months in cash, and what was missed.

## Part B: number of companies (descriptive)
10, 15, 20, 25, 30, 45, 60 and 100 names (keep rank = twice that) for both books: return, Sharpe, worst fall, in the whole window and in halves. **The registered 30 changes only
if** another number has the higher Sharpe in both halves for both books and its neighbours in the grid beat 30 as well.

## Part C: improvements (15 tests)
Bases: COMBO and MOMVOL, 30 names, kept to rank 60. Each rule is one change with a reason fixed beforehand:

| rule | change | reason |
|---|---|---|
| PATIENT | kept to rank 90 | fewer trades, less tax |
| TAXDATE | a holding with a gain that is 9 to 12 months old is not sold on rank until its first anniversary has passed, unless it is in the lower half of the universe | 12.5% instead of 20% tax |
| TOP5PCT | hold the best 5% of the eligible companies, at least 15 and at most 60 (kept to twice that) | the count follows how many good candidates exist |
| SMALLER | floor of Rs 1 crore a day instead of 5 | a small investor can own what large funds can't |
| PAYERS | only companies that went ex-dividend in the last 400 days; from 2010-01 | cash paid out is a hard-to-fake sign of profit: fundamentals as a gate |
| RESULTS | score = 2/3 the base's percentile + 1/3 the percentile of the price reaction to the latest results filing: return from 2 sessions before to 1 session after the filing's first trading day, less the median company's; filing at most 100 days old, reaction complete by the decision; none = 0.5; from 2018-08 | prices drift after earnings news |
| DELIVERY | same 2/3 + 1/3 with the percentile of (share of volume delivered, last 21 sessions, less last 252); from 2020-10 | delivered buying is investors, not day traders |

7 rules x 2 bases = 14, plus **BLEND**: half COMBO, half MOMVOL with the move to cash, never rebalanced, against COMBO.

**Passes when all hold:** after-tax return and Sharpe (over the T-bill) both above the base in the whole window of that rule and in both halves of it; one-sided paired block bootstrap of
the Sharpe difference (block 6, 5000 draws, seed 20261225), BH q < 0.10 over the 15. A pass earns a paper book beside the champion, nothing else.

**One combination, one look:** the rules that have both a higher return and a higher Sharpe on COMBO in 2005-2015 (RESULTS and DELIVERY can't qualify: no data then) are applied together to COMBO and judged against plain COMBO in
2016-2026 only. Reported whatever it shows.

**Honest expectation:** a rule worth 1 point a year is almost never provable on 22 years. Point estimates with the same sign in both halves and both books are the useful output.

## Part D: against real mutual funds (descriptive)
Every Indian equity fund's NAV since 2006, closed funds included (AMFI, via github.com/captn3m0/historical-mf-data). Equity funds are picked by behaviour, not name: growth option, 36 months or more of history, correlation above 0.75
and beta 0.5 to 1.5 with the market; index funds and ETFs left out by name. Before the investor's tax, after the fund's fee; our books before tax, after charges and slippage, without and with dividends.
Reported: percentile of COMBO, MOMVOL, MOMTREND and the index among the funds over 3, 5 and 10 years to 2026-11 and over all 3-year and 5-year windows ending in December; how
often a fund in the top fifth over 3 or 5 years is in the top fifth over the next; and the return of buying the ten best funds of the last 3 years each January.
