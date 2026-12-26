# Where the return leaks, how many companies, and what improves the book

Generated 2026-12-26. Rules: `PREREG_improve.md`, committed first. Reproduce with `python main.py slow improve`. Every figure is the average of five decision days.

## Part A: leaks, COMBO

| run | return | Sharpe | worst fall | 2005–15 | 2016–26 | Sharpe 05–15 | Sharpe 16–26 |
|---|---|---|---|---|---|---|---|
| after everything | 18.7% | 0.67 | -59% | 21.0% | 16.3% | 0.67 | 0.68 |
| without slippage | 19.2% | 0.69 | -59% | 21.6% | 16.8% | 0.69 | 0.70 |
| without charges | 19.2% | 0.69 | -59% | 21.7% | 16.8% | 0.69 | 0.71 |
| without tax | 19.6% | 0.71 | -59% | 21.2% | 18.0% | 0.68 | 0.77 |
| without all three | 20.9% | 0.76 | -57% | 22.8% | 19.0% | 0.74 | 0.82 |
| dividends added, after tax | 19.6% | 0.71 | -59% | 21.9% | 17.3% | 0.70 | 0.73 |
| dividends added, before tax | 20.5% | 0.74 | -59% | 22.2% | 18.8% | 0.71 | 0.81 |
| with the move to cash | 15.5% | 0.64 | -29% | 20.0% | 11.2% | 0.74 | 0.52 |

## Part A: leaks, MOMVOL

| run | return | Sharpe | worst fall | 2005–15 | 2016–26 | Sharpe 05–15 | Sharpe 16–26 |
|---|---|---|---|---|---|---|---|
| after everything | 21.1% | 0.61 | -75% | 16.1% | 26.2% | 0.44 | 0.81 |
| without slippage | 22.6% | 0.66 | -74% | 18.0% | 27.3% | 0.49 | 0.84 |
| without charges | 21.5% | 0.62 | -75% | 17.2% | 25.9% | 0.47 | 0.80 |
| without tax | 22.1% | 0.64 | -74% | 16.6% | 27.9% | 0.45 | 0.85 |
| without all three | 24.8% | 0.72 | -73% | 18.8% | 31.0% | 0.51 | 0.94 |
| dividends added, after tax | 21.6% | 0.63 | -75% | 16.7% | 26.7% | 0.45 | 0.81 |
| dividends added, before tax | 23.2% | 0.67 | -74% | 17.5% | 29.1% | 0.47 | 0.88 |
| with the move to cash | 19.2% | 0.66 | -39% | 17.8% | 20.7% | 0.55 | 0.78 |

## Part B: number of companies, COMBO

| run | return | Sharpe | worst fall | 2005–15 | 2016–26 | Sharpe 05–15 | Sharpe 16–26 |
|---|---|---|---|---|---|---|---|
| 10 names | 20.0% | 0.72 | -54% | 23.6% | 16.6% | 0.76 | 0.67 |
| 15 names | 19.5% | 0.70 | -58% | 23.1% | 16.0% | 0.74 | 0.66 |
| 20 names | 18.9% | 0.68 | -59% | 21.9% | 16.0% | 0.71 | 0.67 |
| 25 names | 18.8% | 0.68 | -59% | 21.8% | 15.9% | 0.70 | 0.66 |
| 30 names | 18.7% | 0.67 | -59% | 21.0% | 16.3% | 0.67 | 0.68 |
| 45 names | 18.0% | 0.64 | -60% | 19.7% | 16.4% | 0.62 | 0.68 |
| 60 names | 17.5% | 0.61 | -61% | 18.4% | 16.6% | 0.57 | 0.69 |
| 100 names | 15.9% | 0.52 | -63% | 16.3% | 15.5% | 0.47 | 0.62 |

## Part B: number of companies, MOMVOL

| run | return | Sharpe | worst fall | 2005–15 | 2016–26 | Sharpe 05–15 | Sharpe 16–26 |
|---|---|---|---|---|---|---|---|
| 10 names | 20.3% | 0.56 | -82% | 14.3% | 26.7% | 0.38 | 0.73 |
| 15 names | 21.1% | 0.59 | -78% | 14.6% | 27.9% | 0.39 | 0.80 |
| 20 names | 21.4% | 0.61 | -77% | 16.4% | 26.5% | 0.44 | 0.79 |
| 25 names | 21.1% | 0.61 | -76% | 15.6% | 26.9% | 0.42 | 0.82 |
| 30 names | 21.1% | 0.61 | -75% | 16.1% | 26.2% | 0.44 | 0.81 |
| 45 names | 20.0% | 0.59 | -73% | 16.4% | 23.7% | 0.44 | 0.75 |
| 60 names | 19.2% | 0.57 | -72% | 16.8% | 21.6% | 0.46 | 0.70 |
| 100 names | 18.1% | 0.54 | -73% | 15.5% | 20.9% | 0.41 | 0.70 |

## Part C: the fifteen tests, each against its own base over the same months

| base | rule | return whole | return early | return late | Sharpe whole | Sharpe early | Sharpe late | better everywhere | q | passes |
|---|---|---|---|---|---|---|---|---|---|---|
| COMBO | PATIENT | 19.4% vs 18.7% | 21.7% vs 21.0% | 17.2% vs 16.3% | 0.70 vs 0.67 | 0.70 vs 0.67 | 0.72 vs 0.68 | yes | 0.63 | no |
| COMBO | TAXDATE | 18.8% vs 18.7% | 21.5% vs 21.0% | 16.2% vs 16.3% | 0.67 vs 0.67 | 0.69 vs 0.67 | 0.67 vs 0.68 | no | 0.63 | no |
| COMBO | TOP5PCT | 19.3% vs 18.7% | 23.4% vs 21.0% | 15.3% vs 16.3% | 0.69 vs 0.67 | 0.75 vs 0.67 | 0.63 vs 0.68 | no | 0.63 | no |
| COMBO | SMALLER | 19.0% vs 18.7% | 21.7% vs 21.0% | 16.3% vs 16.3% | 0.71 vs 0.67 | 0.73 vs 0.67 | 0.69 vs 0.68 | no | 0.63 | no |
| COMBO | PAYERS | 16.9% vs 17.3% | 19.0% vs 18.3% | 14.8% vs 16.3% | 0.69 vs 0.72 | 0.81 vs 0.78 | 0.60 vs 0.68 | no | 0.90 | no |
| COMBO | RESULTS | 19.3% vs 16.0% | 23.0% vs 15.0% | 15.8% vs 17.1% | 0.77 vs 0.67 | 0.88 vs 0.64 | 0.63 vs 0.70 | no | 0.63 | no |
| COMBO | DELIVERY | 19.8% vs 19.2% | 27.9% vs 25.3% | 12.2% vs 13.4% | 0.90 vs 0.86 | 1.48 vs 1.27 | 0.42 vs 0.49 | no | 0.67 | no |
| MOMVOL | PATIENT | 20.1% vs 21.1% | 16.0% vs 16.1% | 24.3% vs 26.2% | 0.58 vs 0.61 | 0.43 vs 0.44 | 0.75 vs 0.81 | no | 0.91 | no |
| MOMVOL | TAXDATE | 21.2% vs 21.1% | 16.0% vs 16.1% | 26.6% vs 26.2% | 0.61 vs 0.61 | 0.43 vs 0.44 | 0.82 vs 0.81 | no | 0.68 | no |
| MOMVOL | TOP5PCT | 19.5% vs 21.1% | 14.3% vs 16.1% | 24.9% vs 26.2% | 0.56 vs 0.61 | 0.39 vs 0.44 | 0.76 vs 0.81 | no | 0.91 | no |
| MOMVOL | SMALLER | 25.9% vs 21.1% | 25.1% vs 16.1% | 26.7% vs 26.2% | 0.72 vs 0.61 | 0.66 vs 0.44 | 0.80 vs 0.81 | no | 0.63 | no |
| MOMVOL | PAYERS | 21.4% vs 22.1% | 19.3% vs 16.7% | 23.5% vs 27.7% | 0.69 vs 0.69 | 0.62 vs 0.50 | 0.74 vs 0.85 | no | 0.73 | no |
| MOMVOL | RESULTS | 27.0% vs 28.4% | 33.6% vs 27.8% | 20.7% vs 29.0% | 0.81 vs 0.88 | 0.97 vs 0.86 | 0.62 vs 0.89 | no | 0.89 | no |
| MOMVOL | DELIVERY | 31.7% vs 34.7% | 48.3% vs 48.4% | 16.9% vs 22.3% | 1.08 vs 1.07 | 1.83 vs 1.46 | 0.51 vs 0.68 | no | 0.71 | no |
| COMBO | BLEND | 18.9% vs 18.7% | 19.5% vs 21.0% | 18.4% vs 16.3% | 0.72 vs 0.67 | 0.65 vs 0.67 | 0.84 vs 0.68 | no | 0.63 | no |

## Result
**0 of 15 pass, and 30 names stay.** From 10 to 30 names nothing separates the sizes; above 45 both books get worse. Only PATIENT helps COMBO in the whole window and in both halves (+0.7 points a year), and it hurts MOMVOL.
RESULTS and DELIVERY look good at first (2018-22, 2020-23) and then turn: with a short window that is what luck looks like.

**The one combination.** PATIENT, TAXDATE, TOP5PCT, SMALLER and PAYERS had the better early half on COMBO. Together in 2016-2026, months not used to pick them: 17.9% a year against 16.8%, Sharpe 0.79 against 0.72,
a third fewer trades (turnover 1.04 against 1.59), worst fall -22% against -23%; p 0.16. The sign is right, the proof is missing. PAYERS and TOP5PCT were *worse* alone in those years, so the gain may be the others'.

**The move to cash.** Out of the market in 34% of months, 40 switches in 22 years. Months in cash would still have earned MOMVOL 0.6% on average (2.6% when invested), so sitting out costs a little return. It avoided October 2008 (-37%) and
March 2020 (-24%), and missed April 2020 (+16%) and April 2026 (+17%). It buys a calmer book, not a richer one.

## Part D: against every real equity fund (883 funds since 2006, closed ones included)
Before the investor's tax, after costs and fees. Books with dividends, as funds have them.

| to November 2026 | middle fund | best tenth above | COMBO | beats | MOMTREND | MOMVOL |
|---|---|---|---|---|---|---|
| 3 years | 12.0% | 16.9% | 15.5% | 82% of 479 | 24.3% | 29.3% |
| 5 years | 12.5% | 17.0% | 17.5% | 92% of 374 | 20.4% | 29.6% |
| 10 years | 13.8% | 16.8% | 18.9% | 98% of 251 | 26.6% | 33.6% |

COMBO was in the top quarter in all 15 five-year windows ending 2011-2025 and in 76% of the three-year ones; it was below the middle fund in 6% of those. The best of the 106 funds alive throughout the last 20 years made 15.7% a year; COMBO 17.5%.
**A backtest of a rule chosen today against money really managed then is not a fair race:** funds had billions to place, and we know in hindsight that momentum worked.
**Top funds don't stay top:** a fund in the best fifth over 3 years was in the best fifth over the next 3 in 20% of cases (chance: 20%), over 5 years in 18%. Buying the ten best funds of the last 3 years each January made 17.6% a year against the market's 15.1% (2012-2026), before tax and exit loads.
