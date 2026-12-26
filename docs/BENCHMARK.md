# What would count as a breakthrough?

Written 2026-12-25. Figures from 2005-01 to 2026-12, monthly, after charges, slippage and yearly tax; Sharpe over the T-bill.

## Where we stand (history, not a live record)
| | return | volatility | Sharpe | worst fall |
|---|---|---|---|---|
| Index fund (before the final tax) | 13.7% | 21.6% | 0.42 | -62% |
| COMBO (champion) | 18.5% | 19.6% | 0.66 | -61% |
| MOMVOL | 21.8% | 28.2% | 0.63 | -73% |
| MOMTREND (momentum, cash below the 10-month average) | 22.4% | 21.3% | 0.77 | -36% |
| **MOMTREND, average of 11 decision days** | **18.7%** | | **0.62** | **-39%** |

**Correction, 2026-12-26.** MOMTREND's 22.4% depends on deciding exactly at month-end, the best of 11 days tried (16.7% to 22.3%; `docs/research/cadence_2026-12.md`).
The average day is the fair figure. On it the move to cash still halves the worst fall, but adds no return and hardly any Sharpe. COMBO barely depends on the
day (17.7% to 19.5%, average 18.5%) and MOMVOL moderately (19.0% to 21.9%, average 20.6%). The figures below for MOMTREND were computed on day 0 and are too good as well.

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

## Where each bar comes from
| bar | source |
|---|---|
| Index fund after tax; most active large-cap funds trail over 10 years | S&P's SPIVA India scorecard, twice a year (74% trailed over the 10 years to June 2026) |
| NIFTY200 Momentum 30 | NSE publishes the index and its rules; several funds and ETFs track it. The paper report follows MOMOMENTUM |
| Sharpe 0.79 | Berkshire Hathaway 1976-2017: Frazzini, Kabiller and Pedersen, "Buffett's Alpha", Financial Analysts Journal 2018 |
| t above 3 | Harvey, Liu and Zhu, "... and the Cross-Section of Expected Returns", Review of Financial Studies 2016 |
| Worst fall under 35% and 25% | **Claude's judgement**: about half of the index's -62%, and what a household may sit through. No outside source |
| Sharpe 1.0, 3 and 5 years | **Claude's judgement**: a round number above Berkshire's, and the shortest spans worth reading |

**Is there a public leaderboard?** None of verified Sharpe or alpha over all investors. The nearest are the monthly returns of Indian portfolio managers (APMI), SPIVA for
funds, and SEBI's PaRRVA, which has verified the numbers of registered advisers, analysts and algo providers since May 2026. Trading contests rank one year of
leveraged returns among people who chose to enter, so they reward luck and size of bet. **Trackable rivals for us:** the momentum fund every month (in the paper report) and the spread
of portfolio managers once a year. Five years to November 2026, before tax: managers' median 11.5%, best tenth above 18.5% (538 strategies, Wright Research from APMI data);
NIFTY200 Momentum 30 10.1%. Our **backtests** over the same span: COMBO 16.9%, MOMTREND 25.4% on day 0, MOMVOL 28.5%, market index 12.5%. A backtest is not a track record.

**Against real mutual funds** (`docs/research/improve_2026-12.md`, 883 equity funds since 2006, closed ones included; before the investor's tax, dividends included): COMBO's backtest beat 82% of funds over the 3 years to November 2026, 92% over 5 and 98% over 10,
and was in the top quarter in every one of 15 five-year windows. The best fund alive for all of the last 20 years made 15.7% a year, COMBO 17.5%. Funds in the best fifth repeat it no more often than chance.
Our earlier figures left out dividends (about 0.9 points a year), while the index and the funds include them.

## Borrowing
Tested 2026-12-26 at 14.95% a year (Groww's MTF rate). It lowers the Sharpe of every book and lowers the return of the index fund and MOMVOL. Only MOMTREND's return rises (22.4% to 26.2%
at 1.5x, on the lucky day 0) and its worst fall goes from -36% to -53%. Reconsider only after a live record on rung 3, and never above 1.25x.

## What could move us up
1. **More things that don't move together**, rather than a better single one. Gold had a correlation of about -0.1 with every book.
   Tested on 2026-12-26 (`docs/research/mix_2026-12.md`): 9 of 9 mixes pass. Shares and gold split by volatility reach Sharpe 1.00 and a worst fall
   of -14% with MOMTREND, which would be rung 4 **if it happened live**. On the average decision day it is 18.9%, Sharpe 0.89, -17%. Three more reasons not to celebrate: that mix is 56% gold on average; with gold earning
   no more than T-bills the Sharpe is 0.70, below the book alone; and a plain index fund with gold already gets 0.72 and -21% without InvestBot.
2. **New information**: published accounts of all companies, dated by filing. Prices alone are used up.
3. **Fewer own goals**: yearly rebalancing, tax timing, not selling in a crash. Small, but certain.
4. Not: more models or settings on the same prices.
