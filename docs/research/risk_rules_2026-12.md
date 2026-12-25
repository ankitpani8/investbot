# Risk rules on the slow-factor sleeve: results

Generated 2026-12-25, prices to 2026-12-24. Rules: `PREREG_risk_rules.md`, committed first. Reproduce with `python main.py slow risk`.

Settings: the registered ones.

All figures are after charges, slippage and capital-gains tax; idle cash earns the T-bill less tax. Real = after 6% inflation. Sharpe is over the T-bill.

The index fund over the same window: **13.6%** after tax, volatility 21.6%, Sharpe 0.43 (before tax), worst fall -62%. It includes dividends; the strategies do not.

## The twelve registered tests

| base | rule | after tax | real | volatility | Sharpe | 2005–15 | 2016–26 | Sortino | worst fall | return / fall | q (BH) | passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| MOMVOL | (base) | 21.3% | 14.4% | 28.2% | 0.63 | 0.48 | 0.78 | 0.91 | -73% | 0.29 | – | – |
| COMBO | (base) | 18.3% | 11.6% | 19.6% | 0.65 | 0.65 | 0.68 | 0.97 | -61% | 0.30 | – | – |
| MOMVOL | TREND | 22.0% | 15.1% | 21.3% | 0.77 | 0.74 | 0.80 | 1.31 | -36% | 0.61 | 0.581 | no |
| MOMVOL | BUYSTOP | 21.3% | 14.4% | 23.7% | 0.69 | 0.59 | 0.80 | 1.10 | -51% | 0.42 | 0.581 | no |
| MOMVOL | VOLTGT | 21.1% | 14.2% | 27.0% | 0.64 | 0.50 | 0.76 | 0.93 | -67% | 0.31 | 0.626 | no |
| MOMVOL | ABSMOM | 19.5% | 12.8% | 27.9% | 0.58 | 0.38 | 0.78 | 0.83 | -73% | 0.27 | 0.960 | no |
| MOMVOL | INVVOL | 21.7% | 14.8% | 27.0% | 0.65 | 0.51 | 0.80 | 0.96 | -71% | 0.31 | 0.314 | no |
| MOMVOL | RESMOM | 14.7% | 8.2% | 28.3% | 0.42 | 0.28 | 0.60 | 0.60 | -77% | 0.19 | 0.960 | no |
| COMBO | TREND | 16.8% | 10.2% | 15.2% | 0.70 | 0.86 | 0.51 | 1.22 | -30% | 0.56 | 0.626 | no |
| COMBO | BUYSTOP | 17.9% | 11.3% | 17.4% | 0.70 | 0.76 | 0.66 | 1.10 | -50% | 0.36 | 0.581 | no |
| COMBO | VOLTGT | 17.7% | 11.0% | 18.9% | 0.64 | 0.64 | 0.65 | 0.95 | -59% | 0.30 | 0.960 | no |
| COMBO | ABSMOM | 16.2% | 9.6% | 19.7% | 0.56 | 0.49 | 0.67 | 0.80 | -64% | 0.25 | 0.960 | no |
| COMBO | INVVOL | 18.8% | 12.1% | 19.6% | 0.68 | 0.68 | 0.69 | 1.02 | -60% | 0.31 | 0.314 | no |
| COMBO | RESMOM | 17.3% | 10.7% | 20.1% | 0.60 | 0.58 | 0.65 | 0.88 | -58% | 0.30 | 0.960 | no |

## One setting changed at a time (descriptive; nothing is chosen from it)

| setting | MOMVOL return | MOMVOL Sharpe | MOMVOL worst fall | COMBO return | COMBO Sharpe | COMBO worst fall |
|---|---|---|---|---|---|---|
| as registered | 21.3% | 0.63 | -73% | 18.3% | 0.65 | -61% |
| 15 names | 20.5% | 0.58 | -79% | 18.7% | 0.67 | -61% |
| 20 names | 22.2% | 0.64 | -77% | 18.9% | 0.69 | -60% |
| 50 names | 19.4% | 0.58 | -73% | 18.0% | 0.64 | -59% |
| kept to rank 45 | 22.1% | 0.64 | -75% | 18.6% | 0.67 | -61% |
| kept to rank 90 | 20.8% | 0.61 | -73% | 19.7% | 0.72 | -59% |
| momentum over 6 months | 18.7% | 0.54 | -70% | 15.8% | 0.55 | -57% |
| momentum over 9 months | 21.7% | 0.63 | -73% | 17.1% | 0.60 | -61% |
| newest month not skipped | 22.0% | 0.64 | -74% | 19.0% | 0.69 | -60% |
| volatility over 126 days | 19.8% | 0.58 | -76% | 18.1% | 0.65 | -62% |
| floor Rs 1 crore | 25.2% | 0.72 | -78% | 18.1% | 0.67 | -61% |
| floor Rs 25 crore | 16.0% | 0.48 | -73% | 16.4% | 0.56 | -59% |
| every 2 months | 19.4% | 0.57 | -76% | 18.4% | 0.66 | -58% |
| every 3 months | 19.1% | 0.56 | -75% | 17.7% | 0.64 | -59% |
