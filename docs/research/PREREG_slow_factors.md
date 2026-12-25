# Pre-registration: slow factors on every NSE-listed company

Written 2026-12-25, **before** any factor result was computed on the all-NSE panel. Committed first on
purpose: `git log` shows this file older than the code and the report. Changing a rule after seeing results
means a new dated section below, never an edit above it.

## Question
Can a monthly, long-only, do-it-yourself equity strategy beat simply holding an index fund,
**after charges, slippage and Indian capital-gains tax**?

## Data
All NSE cash-market securities from the exchange's daily bhavcopies, 1994-11 to 2026-12, including names
later delisted. Symbol changes are linked, splits/bonuses/demergers adjusted. Price returns only: dividends
are left out on both sides (strategy and price index).

## Universe at each month-end (uses only data up to that day)
- company equity shares only (no ETFs, rights entitlements, partly paid or DVR shares, SME board);
- last traded in series EQ or BE, within the last 5 sessions; raw price >= Rs 5;
- at least 253 sessions of history; traded on >= 80% of the last 126 sessions;
- median daily traded value over 126 sessions at or above a floor stated in 2026 rupees and deflated 6%/yr:
  **ALL** = Rs 50 lakh, **LIQ** = Rs 5 crore.

## Signals (higher = better; 5)
| name | definition |
|---|---|
| MOM | close 21 sessions ago / close 252 sessions ago - 1 |
| MOMVOL | MOM / std of daily returns over 252 sessions |
| HI52 | close / highest close of the last 252 sessions |
| LOWVOL | minus std of daily returns over 252 sessions |
| COMBO | mean of the cross-sectional percentile ranks of MOMVOL and LOWVOL |

5 signals x 2 universes = **10 primary tests**. Benjamini-Hochberg over exactly these 10.

## Portfolio
- Decide at the month-end close, trade at the next session's open. 30 names. A holding is kept while it ranks
  in the top 60 and stays in the universe; free slots go to the best-ranked names not held.
- No trimming of winners. Cash from exits is split equally over the new names.
- Start Rs 5,00,000, no contributions. Window: first decision 2004-12-31, last mark 2026-12-23.
- Costs: dated STT and statutory charges of `tax_rules`, brokerage min(Rs 20, 0.1%) + GST, DP Rs 20 + GST per sell,
  plus one-way slippage by the stock's median daily value (2026 rupees): > 50 cr 0.10%, 5-50 cr 0.25%,
  1-5 cr 0.50%, below 1.00%.
- Tax: FIFO lots, dated STCG/LTCG regimes, loss carry-forward, paid each April; everything sold and taxed at the end.
- A name that stops trading for good is sold at its last close, at half of it when that close is below 50% of
  its 52-week high (sensitivity: at zero).

## Benchmarks
1. Index fund, bought once, sold and taxed at the end: NIFTY 500 price index where our file has it (2012-02 on);
   the IIMA survivorship-adjusted market return (includes dividends) for the full window.
2. NIFTY200 Momentum 30 price index (2020-08 on).
3. 200 random portfolios with the same rules (what the portfolio construction earns with no signal).

## Pass rule (all must hold)
1. after-cost, after-tax CAGR above the index fund's, over the full window **and** in both halves
   (2005-2015, 2016-2026);
2. monthly after-cost return minus the benchmark: one-sided stationary block bootstrap (block 6, 5000 draws,
   seed 20261225), BH q < 0.10 over the 10 tests;
3. above the 95th percentile of the random portfolios.

A signal that passes goes to **paper trading**, not to live money. If none passes, InvestBot's advice for the
equity sleeve is "hold the index fund", and it says so.

## Machine learning (secondary, one shot)
LightGBM regression on the cross-sectional rank of next-month return; features = the slow signals plus
TA-Lib indicators computed on daily bars and sampled at month-end. Expanding window, refitted every January,
the training label's end at least one month before the first prediction, first prediction January 2008. Fixed
parameters: 300 trees, learning rate 0.03, 15 leaves, min 200 rows per leaf, 0.7 row and 0.5 feature sampling.
No tuning. Same portfolio, costs and tax. The model must beat COMBO on the same dates by the bootstrap in rule 2
(p < 0.05) to replace it; otherwise the simple factor stays.

## External check of the data
Our own winner-minus-loser and value-traded-weighted market series against the IIM-Ahmedabad four-factor library
(Agarwalla, Jacob and Varma, 2013). Correlation below 0.8 for the momentum series means the panel is
not trusted and the results are not used.
