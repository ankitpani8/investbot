# Where InvestBot is going (decided 2026-12-25)

## One sentence
Kosh decides **how much** of the household's money goes into equity; InvestBot decides **what sits inside a capped
slice of that equity**, and proves it on paper before a rupee follows it.

## What changed
| before | now |
|---|---|
| intraday and daily technical scores | one decision a month, never more than weekly |
| NIFTY 50 | every company listed on NSE since 1994, dead ones included (4,300) |
| "beats the equal-weight universe" | "beats an index fund after charges, slippage and tax" |
| technical indicators as hand-weighted signals | indicators as features of a model that must beat a two-line rule |
| allocation across asset classes inside InvestBot | allocation lives in Kosh; InvestBot supplies a contract |

## What the evidence says (`docs/research/slow_factors_2026-12.md`)
- Five of ten pre-registered tests pass. The survivors are all momentum adjusted for risk, or momentum plus low volatility.
- The machine-learning model ranks companies slightly better than the rule on the wide universe, and hands the gain back by
  trading five times as much. **The rule stays; the model has to earn its place.**
- Low volatility alone and closeness to the 52-week high do not beat the index after tax.

**The sleeve:** `COMBO` on `LIQ`: 30 companies, equal parts steady momentum and low volatility, checked monthly.
`MOMVOL` earned more but fell 73% at its worst and once needed 80 months to regain its peak; it runs as a shadow.

**Read the numbers with these in mind.** Momentum in India was already well known when the rules were written, so
"registered first" protects against tuning, not against having picked a famous winner. Published factors usually
earn much less afterwards. Without the companies behind the 20 best trades the sleeve
makes 14.8% a year after tax, against 13.6% for the index. A 60% fall happened in
2008 and can happen again. Plan with the index's return, never with the backtest's.

## Stages and gates
1. **Research** (done for the first sleeve).
2. **Paper**, from the 2026-12-31 month-end: one logged decision a month, committed to git before its outcome is known.
3. **Live, small**, only when all of these hold, and only when Ankit says so:
   - 12 or more logged months, none missed or back-filled;
   - replayed fills within 0.5% a side of real opening prices;
   - worst fall no deeper than the backtest's 95th percentile for the same length;
   - emergency money full, and goals due within 3 years funded outside equity (Kosh shows both).

   Twelve months **cannot** prove an edge: with an information ratio near 0.44 that takes about 20 years. The gate tests that
   the process works and nothing is broken. The edge rests on 22 years of history, which is why the cap is
   25% of equity and the rest stays in an index fund.
4. **Stop rule:** back to paper if the sleeve trails the index by more than 15 points over 36 months, or a data error
   changed a decision.

## Next, in this order
1. Paper log every month (the only thing with a deadline).
2. A fall-reducing overlay, pre-registered: the 60% drawdown is the sleeve's worst feature.
3. Point-in-time quality and value for all companies. Needs a data source; see `DECISIONS_PENDING.md`.
4. A model trained for low turnover. Same data, same judge, one shot.
5. Gold and debt tilts for Kosh, only if a pre-registered test passes.

## Parked
Intraday scoring, regime labels, multi-timeframe work, news sentiment, Black-Litterman and PID execution. The code stays
(its indicators feed the model); no new work goes in.
