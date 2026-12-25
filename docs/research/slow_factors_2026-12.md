# Slow factors on every NSE-listed company: results

Generated 2026-12-25 from the all-NSE panel (4,338 companies, 1994-11 to 2026-12-23). Rules: `PREREG_slow_factors.md`, committed first. Reproduce with `python main.py slow study`.

## Is the data right?

| series | months | correlation | ours/yr | IIMA/yr |
|---|---|---|---|---|
| wml | 261 | 0.86 | 10.7% | 11.1% |
| market | 261 | 0.96 | 10.3% | 13.9% |

Registered floor for the momentum correlation: 0.80. Weights are traded value, not market cap, so the means differ.

## The ten registered tests

Index to beat (IIMA survivorship-adjusted market, bought once, taxed at the end): **13.6%** after tax, 13.8% and 13.5% in the halves, worst fall -62%. It includes dividends; the strategies do not.

| universe | signal | after tax | 2005–15 | 2016–26 | before tax | worst fall | turnover/yr | excess/yr | info ratio | q (BH) | beats random | passes |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ALL | MOM | 20.7% | 19.1% | 21.9% | 22.0% | -82% | 1.9× | 10.3% | 0.49 | 0.036 | 100% | yes |
| ALL | MOMVOL | 26.6% | 27.3% | 25.4% | 28.5% | -79% | 2.1× | 14.6% | 0.79 | 0.006 | 100% | yes |
| ALL | HI52 | 11.0% | 11.8% | 8.3% | 12.8% | -66% | 8.3× | -0.7% | -0.05 | 0.618 | 95% | no |
| ALL | LOWVOL | 14.1% | 16.7% | 11.7% | 15.0% | -42% | 0.6× | -0.3% | -0.03 | 0.618 | 100% | no |
| ALL | COMBO | 19.4% | 22.7% | 16.4% | 20.7% | -60% | 1.6× | 5.1% | 0.49 | 0.031 | 100% | yes |
| LIQ | MOM | 16.6% | 9.2% | 24.6% | 18.1% | -76% | 2.0× | 6.1% | 0.35 | 0.121 | 100% | no |
| LIQ | MOMVOL | 21.3% | 17.6% | 25.0% | 22.9% | -73% | 2.1× | 9.3% | 0.59 | 0.029 | 100% | yes |
| LIQ | HI52 | 13.1% | 12.3% | 12.5% | 15.0% | -64% | 7.0× | 1.2% | 0.09 | 0.438 | 100% | no |
| LIQ | LOWVOL | 13.7% | 16.8% | 11.4% | 14.6% | -51% | 0.5× | -0.4% | -0.05 | 0.618 | 100% | no |
| LIQ | COMBO | 18.5% | 20.5% | 16.1% | 19.6% | -60% | 1.4× | 4.3% | 0.44 | 0.036 | 100% | yes |

Random portfolios under the same rules (after tax):

| universe | median | 95th percentile | turnover/yr |
|---|---|---|---|
| ALL | 8.1% | 11.0% | 2.8× |
| LIQ | 8.7% | 11.5% | 2.4× |

## Against indices with funds you can buy

| index (price only, no fund fee) | from | after tax | before tax | worst fall | COMBO LIQ, same dates, after tax | MOMVOL LIQ |
|---|---|---|---|---|---|---|
| NIFTY 500 | 2012-02-29 | 11.7% | 12.3% | -30% | 18.0% | 26.0% |
| NIFTY200 MOMENTUM 30 | 2020-08-31 | 15.0% | 16.3% | -29% | 21.3% | 37.4% |
| NIFTY MIDCAP150 MOMENTUM 50 | 2022-08-30 | 15.3% | 16.6% | -24% | 17.0% | 27.5% |

## How often the sleeve disappoints

- COMBO LIQ: behind the index in 26% of 12-month and 17% of 36-month windows; longest time below a previous peak 35 months.
- MOMVOL LIQ: behind the index in 34% of 12-month and 17% of 36-month windows; longest time below a previous peak 80 months.

## Stress (after-tax CAGR; descriptive)

| assumption | COMBO LIQ | MOMVOL LIQ |
|---|---|---|
| as registered | 18.5% | 21.3% |
| no fills at circuit limits | 18.4% | 21.1% |
| slippage doubled | 17.8% | 20.2% |
| delisted collapses worth zero | 18.5% | 21.3% |
| signal one month late | 17.6% | 16.4% |
| rebalanced quarterly | 17.4% | 18.2% |
| capital Rs 1 lakh | 18.1% | 21.0% |
| capital Rs 1 crore | 18.3% | 21.6% |
| 15 names | 18.5% | 20.5% |
| 50 names | 18.1% | 19.3% |
| without the 20 best trades' companies | 14.8% | 14.7% |

## Machine learning (LightGBM, walk-forward from 2008, no tuning)

| universe | model | after tax | before tax | turnover/yr | worst fall | mean rank IC | p (ML better) |
|---|---|---|---|---|---|---|---|
| ALL | ML | 15.0% | 17.7% | 7.3× | -63% | 0.104 | – |
| ALL | COMBO | 14.8% | 15.9% | 1.6× | -53% | 0.095 | 0.19 |
| ALL | MOMVOL | 19.4% | 21.0% | 2.1× | -72% | 0.061 | 0.93 |
| LIQ | ML | 12.3% | 14.3% | 7.2× | -57% | 0.086 | – |
| LIQ | COMBO | 14.7% | 15.8% | 1.4× | -52% | 0.086 | 0.60 |
| LIQ | MOMVOL | 16.8% | 18.3% | 2.1× | -69% | 0.052 | 0.92 |
