# What would count as a breakthrough?

Written 2026-12-25. Figures from 2005-01 to 2026-12, monthly, after charges, slippage and yearly tax; Sharpe over the T-bill.

## Where we stand (history, not a live record)
| | return | volatility | Sharpe | worst fall |
|---|---|---|---|---|
| Index fund (before the final tax) | 13.7% | 21.6% | 0.42 | -62% |
| COMBO (champion) | 18.5% | 19.6% | 0.66 | -61% |
| MOMVOL | 21.8% | 28.2% | 0.63 | -73% |
| MOMTREND (momentum, cash below the 10-month average) | 22.4% | 21.3% | 0.77 | -36% |

**This is not a breakthrough.** Set against the market and the published Indian momentum factor (IIMA), what is left over per year is
1.2% (t 0.7) for COMBO, 3.5% (t 1.1) for MOMVOL and 5.8% (t 1.6) for MOMTREND. For a claim of something new the usual bar is t above 3.
We have built a careful, cheap, taxed version of a known effect. It has also been picked after about 25 registered tests on one history.

History alone can't settle it either: at the lead the books had, a live record needs roughly 13 (MOMVOL) to 30 years (COMBO, MOMTREND) to reach t = 2.

## The ladder
Every rung is measured **live or on paper, after tax, on months nobody had seen**, never on a backtest.

| rung | bar | why it matters |
|---|---|---|
| 1. Worth using | ahead of a NIFTY 500 index fund after tax, 3 years | most Indian funds fail this over 10 years |
| 2. Worth building | ahead of a NIFTY200 Momentum 30 index fund after tax, 3 years | otherwise buy that fund and stop |
| 3. Rare | Sharpe 0.8 or more and worst fall under 35%, 5 years | Berkshire's Sharpe over four decades is 0.79 |
| 4. Breakthrough | Sharpe 1.0 or more, worst fall under 25%, 5 years, and t above 3 for the lead over market plus momentum | nothing known explains it |

**Target: rung 4 for the whole household portfolio, rung 3 for the stock sleeve.**
Medallion (39% a year after fees) is not on the ladder: it is thousands of short-term, leveraged long and short trades, closed to outsiders.
A monthly, long-only, taxed, unleveraged book can't get there, and trying would mean leverage.

## What could move us up
1. **More things that don't move together**, rather than a better single one. Gold had a correlation of about -0.1 with every book.
   Tested on 2026-12-26 (`docs/research/mix_2026-12.md`): 9 of 9 mixes pass. Shares and gold split by volatility reach Sharpe 1.00 and a worst fall
   of -14% with MOMTREND, which would be rung 4 **if it happened live**. Three reasons not to celebrate: that mix is 56% gold on average; with gold earning
   no more than T-bills the Sharpe is 0.70, below the book alone; and a plain index fund with gold already gets 0.72 and -21% without InvestBot.
2. **New information**: published accounts of all companies, dated by filing. Prices alone are used up.
3. **Fewer own goals**: yearly rebalancing, tax timing, not selling in a crash. Small, but certain.
4. Not: more models or settings on the same prices.
