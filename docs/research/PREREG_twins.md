# Pre-registration: digital twins, the pigeonhole at household level, and a fourth paper book

Written 2026-12-25, **before** any twin result. Committed first: `git log` shows it older than the code.

## What twins can and cannot show
A twin is an invented household run through Dynora's own rule for new money. Many twins show how a *setting* behaves for many kinds of
people, and they find mistakes in the rules. **They are not independent tests of the strategy:** a million twins still live through one
Indian market history. So the number of twins is never quoted as evidence for an edge.

## The pigeonhole
Every month each household's money sits in slots: emergency money, the goal, equity (index fund, or partly an InvestBot book), debt, gold,
cash, international. The rule compares what is there with what should be there and moves money to close the gap.
- **new money only** (the app today): order as in Dynora's `recommend()`: half of free cash to the emergency fund until full, then goals
  under 7 years, then whichever slot is furthest below target.
- **yearly rebalance**: the same, and each January any slot more than 5 points off target is brought back, selling what is over (taxed).

## Households (2,000, seed 20261225)
Income Rs 25,000 to 5 lakh a month (log-uniform), spending 45 to 90% of it, starting wealth 0 to 60 months of income in the target mix, income growth
4 to 10% a year, spending grows 6%, one goal in 60% of them (due in 24 to 84 months, 5 to 40% of the free cash expected by then plus starting wealth),
horizon 5 to 11 years, start month random. Job loss: 2.5% a year, 3 to 9 months without income. These ranges are my assumptions, not a survey.

## Settings tried on every household (3 x 3 x 10 x 2 = 180, so 360,000 twins per run)
risk profile (conservative, balanced, growth) x emergency months (3, 6, 12) x equity (index only; or COMBO, MOMVOL, MOMVOL with the
move to cash at 25, 40 or 60% of equity) x rebalancing (new money only, yearly).

## Returns
Monthly, 2005 to 2026. Index: IIMA market return with dividends, then NIFTY 500, less 0.3% a year. Books: `simulate()` after charges, slippage and tax,
at Rs 50,000 / 2 lakh / 10 lakh / 50 lakh (each twin uses the band of its own sleeve; below Rs 50,000 the money stays in the index fund).
Gold: London price in rupees, GOLDBEES from 2007-04. International: S&P 500 with dividends in rupees. Debt: T-bill rate. Cash: T-bill rate less 30% tax.
Sales of index, gold and international pay 12.5% on the gain (no yearly exemption). Real = after 6% inflation.
Two sets of paths: **real windows** of the half, and **resampled** ones (blocks of 12 months, all assets together).

## Edge
The books were chosen on this history, and published factors earn less afterwards. So book return = index + k x (book - index), with **k = 0.5 for every decision**.
k = 1 and k = 0 are shown.

## Choosing the default (balanced profile; the other two are reported)
Baseline: 6 months, index only, new money only.
1. On **2005-2015**, k = 0.5, real and resampled paths pooled, a setting is eligible when, against the baseline: goals met not more than 0.5 points lower,
   households out of money not more than 0.5 points higher, and the worst real fall (95th percentile household) not more than 3 points deeper.
2. Among the eligible, take the highest 10th percentile of final real wealth divided by real money put in: the unlucky tenth decides.
3. It becomes the proposed default only if on **2016-2026** it is again eligible and again beats the baseline on that measure.
Otherwise the present default stays. Nothing changes in Dynora without Ankit's yes, and the sleeve share stays under the agreed ladder (25%, 40%, 60%).

## Fourth paper book
`MOMTREND` = MOMVOL, all in cash after a month-end at which the market is below its 10-month average (`TREND` of PREREG_risk_rules.md, 12 tests, not passed).
Logged from the first paper month, watched, never the champion except under PREREG_ml_v2.md part 2. All paper books now earn the T-bill rate less tax on idle cash.

## Paper twins
From the first logged decision on, the same 2,000 households and 180 settings start in that month and live on the paper books' real monthly results. Reported monthly.
No default is changed from them before 24 months.
