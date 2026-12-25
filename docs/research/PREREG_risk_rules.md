# Pre-registration: rules meant to raise the return per unit of risk

Written 2026-12-25, **before** any result of these rules. Committed first: `git log` shows it older than the code.

**This test is weaker than the first one.** The 2005-2026 history has already been seen (10 factor tests, 2 models).
So the ideas come from published work, not from our results; the grid is fixed here; and a pass earns a place in
the paper book, never money. Only months after today are unseen.

## Common rules
Panel, universe **LIQ**, portfolio (30 names, kept to rank 60), dated costs, slippage and tax as `PREREG_slow_factors.md`.
One change for every run here, base rules included: idle cash earns the 91-day T-bill rate (IIMA file, last value carried
forward), less 30% income tax. Window: decisions from 2004-12; halves split at 2015-12.

**Market series** (ours, so it exists live): the return of the LIQ universe chosen at the previous month-end, weighted by
its traded value then. Monthly for the trend and the regression, daily for volatility.

## Base rules (2) x ideas (6) = 12 tests
Bases: `MOMVOL`, `COMBO` (champion).

| idea | rule | source |
|---|---|---|
| TREND | market below its 10-month average at the month-end: hold cash; else hold the 30 names | Faber 2007 |
| BUYSTOP | same signal, but only stop buying; holdings are kept until they leave the top 60 | tax-friendly form of TREND |
| VOLTGT | names held = round(30 x min(1, T / s)): s = volatility of daily market returns over 126 sessions, T = median of all s up to that day; changed only when the number moves by 3 or more | Moreira & Muir 2017; Barroso & Santa-Clara 2015 |
| ABSMOM | only companies with positive 12-1 momentum are bought or kept; unfilled slots stay in cash | Antonacci 2014 |
| INVVOL | new money is split in proportion to 1 / 252-day volatility, not equally | risk budgeting |
| RESMOM | momentum of market-model residuals (36-month regression with intercept, mean / std of the residuals of months t-11 to t-1) replaces MOMVOL, in COMBO too | Blitz, Huij & Martens 2011 |

With a number of names below 30, each new buy gets at most one thirtieth of the book.

## Measures (all after costs and tax)
CAGR; real CAGR at 6% inflation (moves every run alike); volatility; **Sharpe over the T-bill (the deciding measure)**;
Sortino; worst fall; CAGR / worst fall. Monthly returns of the book with tax paid each April.

## Pass rule: the variant against its base, same months
1. Sharpe higher over the full window **and** in both halves;
2. one-sided paired block bootstrap of the Sharpe difference (block 6, 5000 draws, seed 20261225), BH q < 0.10 over the 12;
3. after-tax CAGR not below the index fund's (13.6% window figure, recomputed on the same data).

A pass with a higher CAGR than its base is reported as **higher return**; with a lower one as **calmer**, not as higher
return. A pass is logged monthly as a challenger. Promotion follows `PREREG_ml_v2.md` part 2 (24 paper months).

## Settings sensitivity (descriptive, decides nothing)
One setting at a time on MOMVOL and COMBO: names 15 / 20 / 50; kept-to rank 1.5x / 3x names; momentum lookback 6 / 9 months;
no skipped month; volatility window 126; liquidity floor Rs 1 / 25 crore; rebalanced every 2 / 3 months.
**No setting is chosen from this table.** It shows whether the result stands on a wide base or on one lucky number.
