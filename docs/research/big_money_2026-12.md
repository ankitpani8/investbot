# Following bulk and block deals: results

Written 2026-12-26. Rules: `PREREG_big_money.md` and `PREREG_avoid_unknown.md`, committed first. Reproduce with `python -m scripts.study_big_money`.
Data: NSE's archive, 249,404 bulk and 13,825 block rows, 2004-01 to 2026-12, every year complete (block deals begin 2005-11). 43% of client-days end flat: day traders, dropped.

**0 of 8 tests pass, and 0 of 2 for the rule found on the way.** But this is the first signal that did better read weekly than monthly.

## How fast does it fade? Lead over all eligible companies, bought at the next open (t in brackets)
| after a day on which | days 1-5 | days 6-21 | days 22-63 | days 64-126 | events |
|---|---|---|---|---|---|
| known investors bought (10%+ of the day's shares) | -0.1% (-0.0) | +0.4% (0.7) | +1.3% (0.8) | 0.0% (-0.8) | 861 |
| known investors sold | +1.1% (0.7) | +1.8% (2.4) | +1.4% (1.0) | +0.5% (0.5) | 416 |
| unknown parties bought | +0.2% (0.9) | +0.1% (0.1) | -1.3% (-2.3) | -2.8% (-3.5) | 1,503 |
| unknown parties sold | +0.3% (3.0) | -0.1% (-0.1) | -1.6% (-2.4) | -2.5% (-4.0) | 2,761 |

**No rush is needed:** in the first week after a fund buys, nothing happens. Shares that funds *sold* did better afterwards, not worse: a large block goes at a discount and the price comes back.

## Acting on known investors' deals
| base | rule | after tax | Sharpe | 2005-15 | 2016-26 | p |
|---|---|---|---|---|---|---|
| COMBO | monthly list only | 17.6% | 0.66 | 21.1% | 16.0% | - |
| COMBO | out after a big sale | 18.6% | 0.71 | 21.4% | 15.9% | 0.03 |
| COMBO | in after a big purchase | 18.3% | 0.68 | 20.9% | 16.8% | 0.22 |
| COMBO | both | 18.6% | 0.70 | 21.1% | 16.4% | 0.13 |
| MOMVOL | monthly list only | 21.0% | 0.64 | 14.9% | 27.2% | - |
| MOMVOL | out after a big sale | 21.0% | 0.64 | 16.8% | 25.3% | 0.51 |
| MOMVOL | in after a big purchase | 22.5% | 0.68 | 16.2% | 28.6% | 0.10 |
| MOMVOL | both | 22.6% | 0.69 | 16.8% | 28.0% | 0.07 |

Net fund buying read once a month as a third of the score: COMBO 18.3% against 18.7%, MOMVOL 20.6% against 21.1% (average of five decision days).

**How to read it.** Reading the deals weekly added 0 to 1.6 points a year, and "both" was ahead in both halves on both books. With 8 tests the best q is 0.24, and changing only the starting week moves these books by up to 2.4 points a year
(`cadence_2026-12.md`), so this can be luck. One part doesn't fit either: selling after funds sold helped COMBO although such shares rose on average. Not used. The daily files go on being saved; look again when 12 new months exist.

## Avoiding companies that unknown parties trade in size
The lag of 2.5 to 2.8% looked like the strongest result here. As a rule it made both books worse: COMBO 18.2% against 18.7%, MOMVOL 19.5% against 21.1%. The idea was found on this same data, so that is the end of it.
