# Weekly or monthly, gold, borrowing, and how long to paper trade

Generated 2026-12-26, returns to 2026-12. Rules: `PREREG_cadence.md`, committed first. Reproduce with `python main.py slow cadence`.

## Part A: weekly decisions, after charges, slippage and tax

| book | decides | after tax | Sharpe | worst fall | turnover a year | charges a year | tax a year | 2005–15 | 2016–26 | q | passes |
|---|---|---|---|---|---|---|---|---|---|---|---|
| COMBO | weekly | 18.3% | 0.69 | -65% | 174% | 0.4% | 1.8% | 20.7% | 15.2% | 0.44 | no |
| COMBO | monthly | 17.6% | 0.66 | -61% | 159% | 0.4% | 1.6% | 21.1% | 16.0% | – | – |
| MOMVOL | weekly | 22.0% | 0.66 | -77% | 267% | 0.7% | 3.8% | 17.6% | 25.8% | 0.44 | no |
| MOMVOL | monthly | 21.0% | 0.64 | -76% | 224% | 0.6% | 4.1% | 14.9% | 27.2% | – | – |
| MOMTREND | weekly | 18.6% | 0.65 | -45% | 368% | 0.9% | 3.2% | 16.4% | 20.5% | 0.44 | no |
| MOMTREND | monthly | 18.2% | 0.63 | -43% | 243% | 0.6% | 3.3% | 17.2% | 19.1% | – | – |
| MOMTREND-X | weekly | 18.8% | 0.66 | -44% | 337% | 0.9% | 3.3% | 16.1% | 21.0% | 0.44 | no |
| MOMTREND-X | monthly | 18.2% | 0.63 | -43% | 243% | 0.6% | 3.3% | 17.2% | 19.1% | – | – |

MOMTREND-X keeps the month's list and checks only the move to cash every week.

**Timing luck:** the same rule every 4th week, starting in a different week. Differences of this size mean nothing.

| book | start week | after tax | Sharpe | worst fall | turnover a year | charges a year | tax a year |
|---|---|---|---|---|---|---|---|
| COMBO | 0 | 18.0% | 0.68 | -62% | 155% | 0.4% | 1.7% |
| COMBO | 1 | 19.0% | 0.73 | -61% | 152% | 0.4% | 1.8% |
| COMBO | 2 | 19.3% | 0.74 | -62% | 147% | 0.4% | 1.8% |
| COMBO | 3 | 17.6% | 0.66 | -63% | 156% | 0.4% | 1.6% |
| MOMVOL | 0 | 20.5% | 0.63 | -74% | 228% | 0.6% | 3.9% |
| MOMVOL | 1 | 19.3% | 0.59 | -77% | 231% | 0.6% | 3.8% |
| MOMVOL | 2 | 18.9% | 0.57 | -79% | 223% | 0.6% | 3.9% |
| MOMVOL | 3 | 21.3% | 0.65 | -77% | 228% | 0.6% | 3.7% |

## Which day of the month? (added after the results; not registered)

MOMTREND earned about 4 points less here than in every earlier report. The rule was the same; only the decision day differed. So: the monthly books deciding a fixed number of sessions after the month-end, valued at month-ends. Day 0 is what every earlier report and the paper log use.

| book (return / Sharpe / worst fall) | day 0 | average day | returns, lowest to highest | Sharpe | spread |
|---|---|---|---|---|---|
| COMBO | 18.4% / 0.65 / -61% | 18.5% / 0.66 / -59% | 17.7% to 19.5% | 0.62 to 0.70 | 18.5% / 0.66 / -59% |
| MOMVOL | 21.7% / 0.63 / -73% | 20.6% / 0.60 / -75% | 19.0% to 21.9% | 0.55 to 0.63 | 20.7% / 0.60 / -75% |
| MOMTREND | 22.3% / 0.77 / -36% | 18.7% / 0.62 / -39% | 16.7% to 22.3% | 0.54 to 0.77 | 19.0% / 0.65 / -36% |
| MOMTREND + gold by volatility | 20.5% / 1.00 / -14% | 18.9% / 0.89 / -17% | 18.0% to 20.5% | 0.83 to 1.00 | – |

Spread = the money split evenly over all these days. A result that needs one particular day is luck: read the average, not day 0.

## Part B1: should gold purchases follow the trend?

| rule | windows from before 2000 it won | median lead | later windows it won | median lead  | worst / best window | passes |
|---|---|---|---|---|---|---|
| TREND | 15% | -0.5% | 0% | -0.6% | -3% / 0% | no |
| DIP | 17% | -0.9% | 0% | -5.4% | -12% / 2% | no |

Final value after 10 years against buying every month, 444 overlapping windows. TREND buys only above the 10-month average, DIP only below it; money waits in T-bills.

## Part B2: how much gold in the balanced mix?

| gold | taken from | gold's whole lead | half | none |
|---|---|---|---|---|
| 10% | – | 12.0% / 0.54 / -29% | 11.6% / 0.50 / -29% | 11.2% / 0.47 / -30% |
| 15% | shares | 12.0% / 0.58 / -25% | 11.4% / 0.52 / -26% | 10.8% / 0.47 / -26% |
| 15% | debt | 12.4% / 0.57 / -28% | 11.8% / 0.52 / -29% | 11.2% / 0.46 / -29% |
| 15% | half each | 12.2% / 0.57 / -27% | 11.6% / 0.52 / -27% | 11.0% / 0.46 / -28% |
| 20% | shares | 12.0% / 0.62 / -22% | 11.1% / 0.54 / -22% | 10.3% / 0.46 / -23% |
| 20% | debt | 12.8% / 0.60 / -28% | 11.9% / 0.53 / -29% | 11.1% / 0.46 / -30% |
| 20% | half each | 12.4% / 0.61 / -25% | 11.6% / 0.53 / -26% | 10.7% / 0.46 / -26% |

Return / Sharpe / worst fall, 2005–2026, rebalanced each January, tax on the gains included. The columns are what gold earns above T-bills.

## Part C: borrowing at 14.95% a year

| book | lead over the index | money at work | return | Sharpe | worst fall |
|---|---|---|---|---|---|
| INDEX | whole | 1x | 13.7% | 0.42 | -62% |
| INDEX | whole | 1.25x | 12.3% | 0.34 | -72% |
| INDEX | whole | 1.5x | 10.4% | 0.28 | -81% |
| INDEX | whole | 2x | 5.7% | 0.22 | -91% |
| MOMVOL | whole | 1x | 21.8% | 0.63 | -73% |
| MOMVOL | whole | 1.25x | 21.5% | 0.57 | -83% |
| MOMVOL | whole | 1.5x | 20.5% | 0.53 | -90% |
| MOMVOL | whole | 2x | 15.7% | 0.47 | -97% |
| MOMVOL | half | 1x | 18.0% | 0.56 | -68% |
| MOMVOL | half | 1.25x | 17.4% | 0.49 | -78% |
| MOMVOL | half | 1.5x | 16.2% | 0.44 | -86% |
| MOMVOL | half | 2x | 12.0% | 0.38 | -95% |
| MOMTREND | whole | 1x | 22.4% | 0.77 | -36% |
| MOMTREND | whole | 1.25x | 24.5% | 0.73 | -45% |
| MOMTREND | whole | 1.5x | 26.2% | 0.70 | -53% |
| MOMTREND | whole | 2x | 28.5% | 0.67 | -67% |
| MOMTREND | half | 1x | 18.6% | 0.68 | -48% |
| MOMTREND | half | 1.25x | 19.7% | 0.63 | -54% |
| MOMTREND | half | 1.5x | 20.5% | 0.60 | -60% |
| MOMTREND | half | 2x | 21.5% | 0.56 | -71% |

After costs and tax, borrowed money put back to the same multiple each month, none borrowed while the rule sits in cash. Forced sales within a month are not in here, so the real falls would be worse.

## Part D: what a paper run of this length can show

**COMBO**

| months | good book trailed | useless book looked ahead |
|---|---|---|
| 3 | 37% | 53% |
| 6 | 32% | 53% |
| 12 | 30% | 51% |
| 24 | 22% | 51% |
| 36 | 21% | 49% |
| 60 | 14% | 52% |

**MOMTREND**

| months | good book trailed | useless book looked ahead |
|---|---|---|
| 3 | 40% | 50% |
| 6 | 38% | 43% |
| 12 | 36% | 46% |
| 24 | 20% | 49% |
| 36 | 12% | 48% |
| 60 | 11% | 53% |

The columns should be near 0% for a run that can tell a good book from a useless one.
