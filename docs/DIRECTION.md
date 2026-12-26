# Where InvestBot is going (decided 2026-12-25)

## One sentence
Dynora decides **how much** of the household's money goes into equity; InvestBot decides **what sits inside a capped
slice of that equity**, and proves it on paper before a rupee follows it.

## What changed
| before | now |
|---|---|
| intraday and daily technical scores | one decision a month (weekly was tested on 2026-12-26 and adds nothing) |
| NIFTY 50 | every company listed on NSE since 1994, dead ones included (4,300) |
| "beats the equal-weight universe" | "beats an index fund after charges, slippage and tax" |
| technical indicators as hand-weighted signals | indicators as features of a model that must beat a two-line rule |
| allocation across asset classes inside InvestBot | allocation lives in Dynora; InvestBot supplies a contract |

## What the evidence says (`docs/research/slow_factors_2026-12.md`)
- Five of ten pre-registered tests pass. The survivors are all momentum adjusted for risk, or momentum plus low volatility.
- The machine-learning model ranks companies slightly better than the rule on the wide universe, and hands the gain back by
  trading five times as much. A second one trades less and still doesn't win. **The rule stays; a model has to earn its place.**
- Low volatility alone and closeness to the 52-week high do not beat the index after tax.

**The sleeve:** `COMBO` on `LIQ`: 30 companies, equal parts steady momentum and low volatility, checked monthly.
`MOMVOL` earned more but fell 73% at its worst and once needed 80 months to regain its peak; it runs as a shadow.

**Read the numbers with these in mind.** Momentum in India was already well known when the rules were written, so
"registered first" protects against tuning, not against having picked a famous winner. Published factors usually
earn much less afterwards. Without the companies behind the 20 best trades the sleeve
makes 14.8% a year after tax, against 13.6% for the index. A 60% fall happened in
2008 and can happen again. Plan with the index's return, never with the backtest's.

**Twelve risk rules, tested once (`risk_rules_2026-12.md`): none passes.** The nearest is cash while the market is below its
10-month average, on the momentum rule: 22.0% a year after tax against 21.3%, worst fall -36% against -73%, but not
distinguishable from luck (q 0.58). The trend signal is logged with each decision, so new months can settle it.

**Is it a breakthrough? No** (`docs/BENCHMARK.md`): it is a careful version of the known momentum effect. That file sets the bar to beat.

**Digital twins (`twins_2026-12.md`)**: under every setting tried, an InvestBot book at half its historical lead helped the unlucky tenth of households
or left them equal (within 0.01x). Yearly rebalancing made falls smaller without needing any edge. The test can't judge the size of the emergency fund.

**Gold (`mix_2026-12.md`)** makes falls much smaller whatever it earns; it lifts the return per unit of risk only while it keeps beating T-bills.
**The move to cash** halves the worst fall on every decision day tried, but its extra return belonged to month-end only (average day 18.7% a year, not 22.4%).
**Weekly decisions** (`cadence_2026-12.md`): 0 of 4 tests pass; the lead of up to 1 point is smaller than what changing the starting week does.

**What improves it (`improve_2026-12.md`):** nothing we could test passes: 15 changes, 6 stand-ins for value, 6 ways to read events faster, 10 uses of big deals. 30 companies stay: 10 to 30 are alike, above 45 it gets worse.
**Following big money (`big_money_2026-12.md`):** 0 of 8 pass on 22 years of named bulk and block deals. Reading funds' deals weekly added up to 1.6 points a year, inside the noise. Watched, not used.
**What is missing (`world_and_pace_2026-12.md`):** value from real accounts. It would have added most to this rule in India and in 20 of 21 other countries. Collector: `slow filings`.
**Is it an accident of Indian history?** No: the nearest published relative was positive in all 21 other countries tested. The same rule now runs on paper in 13 of them (`docs/WORLD.md`).

**It is not a mass product.** The 30 names can absorb about Rs 150 crore in all. Scale review: `docs/SCALE.md` in the Dynora repo.

## Stages and gates
1. **Research** (done for the first sleeve).
2. **Paper**, from the 2026-12-31 month-end: one logged decision a month, committed to git before its outcome is known.
3. **Live, small**, only when all of these hold, and only when Ankit says so:
   - 12 or more logged months, none missed or back-filled;
   - replayed fills within 0.5% a side of real opening prices;
   - worst fall no deeper than the backtest's 95th percentile for the same length;
   - emergency money full, and goals due within 3 years funded outside equity (Dynora shows both).

   Twelve months **cannot** prove an edge: with an information ratio near 0.44 that takes about 20 years. The gate tests that
   the process works and nothing is broken. The edge rests on 22 years of history, which is why the cap is
   25% of equity and the rest stays in an index fund.
4. **Stop rule:** back to paper if the sleeve trails the index by more than 15 points over 36 months, or a data error
   changed a decision.

## How it follows the market without fooling itself
Each month the model is refitted on everything known by then and logged beside the champion, with a table of the features that
have mattered lately. It may replace the champion only under the rule in `docs/research/PREREG_ml_v2.md`, once a year, with
Ankit's approval. Two models have been tried so far; neither beat the simple rule (`docs/research/ml_v2_2026-12.md`).

## The monthly routine
`tools/paper/monthly.sh` (daily Windows task, or the agents' runner every 3 hours) refreshes NSE's own files, runs the data audit,
logs the decision on days 1 to 10, writes `docs/paper/REPORT.md` and pushes both. Orders fill at the first open after the log entry.
A failed audit logs nothing. A month missed is not made up later; the book holds.

## Next, in this order
1. Paper log every month, India and 13 countries (first ones 1 to 10 January 2027).
2. **Value and profit growth from NSE's own filings** (from 2018, dated by the minute): collect, check, pre-register, one test.
3. Money pilot from April 2027: at most 5% of equity, placed by Ankit by hand, after 3 clean decisions. The 25% step stays at month 12.
4. Bulk and block deals: tested, not used. Saved daily; looked at again with 12 new months (January 2028).
5. The smallest amount of money the sleeve works with.

**Apart for now (Ankit, 2026-12-26):** Dynora's goals and household plans stay out of InvestBot's design, tests and reports until the strategy has proven itself. The one-way contract stays as it is.

## Parked
Intraday scoring, regime labels, multi-timeframe work, news sentiment, Black-Litterman and PID execution. The code stays
(its indicators feed the model); no new work goes in.
