# Pre-registration: gold and T-bills beside the stock books, and a placebo for the move to cash

Written 2026-12-26, **before** any code of this study. Committed first: `git log` shows it older than the code.

**Not a clean test.** On 2026-12-25 I had already looked at two mixes of `MOMTREND` with yearly tax but no rebalancing cost
(60/20/20 with gold and T-bills: Sharpe 0.88; `docs/BENCHMARK.md`). So the result I expect is a pass, and a pass is worth less for it.
The parts not seen before: the other books, the other mixes, the costs and taxes of rebalancing, both halves, and the two stresses.

## Part A: the mix (9 tests)
Books (3): `COMBO`, `MOMVOL`, `MOMTREND` at Rs 10 lakh, as in `PREREG_twins.md`. Mixes (3), as stocks / gold / T-bills:

| mix | weights |
|---|---|
| 80/20/0 | fixed |
| 60/20/20 | fixed |
| RISK | stocks and gold only, each in proportion to 1 / its volatility over the last 36 months, set anew each January from data up to December; 50/50 until 36 months exist |

Months 2005-01 to 2026-12. Each January a slot more than 5 points off its weight is brought back (RISK: always). Selling pays: gold 12.5% on the gain
(average cost) and 0.1% each way; the stock book its measured exit cost and tax on the part sold. T-bill interest pays 30% tax every month.
Gold before 2007-04 is the London price in rupees (monthly average, less 0.5% a year for a fund), after that GOLDBEES.
International shares are left out: this repo has only monthly *averages* for them, which flatter the Sharpe ratio.

**A mix passes when all hold** (after tax, Sharpe over the T-bill before tax):
1. Sharpe above the book alone over the whole window and in both halves (split at 2015-12);
2. one-sided paired block bootstrap of the Sharpe difference (block 6, 5000 draws, seed 20261225), BH q < 0.10 over the 9;
3. return at least that of the same mix with the index fund in place of the book (else InvestBot adds nothing to it);
4. **stress**: with the book's lead over the index halved **and** gold's average return over the T-bill halved, Sharpe still above the book alone
   (under the same halved lead).

Reported beside each: worst fall, both halves, the same mix with the index fund, and how far it is from rung 4 of `docs/BENCHMARK.md`.

**What a pass earns:** a line in the monthly paper report (the best passing mix by Sharpe under the stress), nothing else. Dynora's target mix changes only by
Ankit's decision. With no pass, nothing is added.

## Part B: a placebo for the move to cash (descriptive, no decision)
Is `MOMTREND`'s small worst fall the signal's doing, or would any similar spell in cash have done it? The on/off series of the 10-month rule is shifted in a
circle by 1, 2, ... months through the whole window (all shifts), which keeps the share of time in cash and the length of the spells but breaks the link with
the market. Each shift is run through the same simulator. Reported: the share of shifts with a Sharpe, and with a worst fall, at least as good as the real one.
Shifts of 1 or 2 months are still partly informed, so the share is slightly pessimistic for the rule.
