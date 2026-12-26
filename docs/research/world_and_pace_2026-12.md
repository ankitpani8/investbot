# Other countries, missing information, and a pace for each indicator: results

Written 2026-12-26. Rules: `PREREG_world_and_pace.md` and `PREREG_value_lite.md`, committed first. Code: `investbot/slow/{abroad,pace,extra,improve}.py`.

## Part A: the rule works in countries nobody here had looked at (4 of 4 pass)
JKP Global Factor Data (Jensen, Kelly and Pedersen 2023, CC BY-NC 4.0). Half momentum, half low volatility, long-short, before costs, 2005-2025.

| region | countries | a year | Sharpe | 2005-15 | 2016-25 | countries above zero | q |
|---|---|---|---|---|---|---|---|
| All (without India) | 21 | 4.4% | 0.56 | 0.54 | 0.61 | 100% | 0.007 |
| Europe | 10 | 5.3% | 0.59 | 0.51 | 0.70 | 100% | 0.006 |
| Asia-Pacific | 7 | 3.3% | 0.45 | 0.40 | 0.55 | 100% | 0.030 |
| Americas, Middle East, Africa | 4 | 4.2% | 0.42 | 0.60 | 0.18 | 100% | 0.044 |

Weakest: Japan 0.10, Thailand 0.18, United States 0.21 (India 0.21 in this data). Strongest: Norway 0.69, Denmark 0.66. This is the best evidence so far that the rule isn't an accident of Indian history. It is also a known effect: it says
"real and widespread", not "new". Long-short before costs is not what a long-only book earns.

**Several markets answer faster, but not that much faster.** Country leads correlate at 0.43 on average, so 8 markets are worth 2.0 separate ones, 13 worth 2.1. Waiting time falls by about half.

## Part B: which missing information has paid?
Gain in Sharpe when a theme gets a third beside momentum and low risk:

| theme | India 2005-15 | India 2016-25 | other countries, median | countries where it helps |
|---|---|---|---|---|
| **value** | +0.16 | +0.39 | +0.19 | 95% |
| investment (slow asset growth) | +0.13 | +0.25 | +0.04 | 71% |
| seasonality | +0.10 | +0.18 | +0.07 | 71% |
| profit growth | +0.15 | +0.05 | +0.12 | 81% |
| debt issuance | +0.23 | -0.15 | +0.14 | 81% |
| profitability | +0.04 | -0.24 | +0.08 | 76% |
| quality | +0.08 | -0.23 | +0.06 | 81% |
| size | +0.27 | +0.38 | -0.03 | 38% |
| accruals | -0.01 | +0.14 | +0.04 | 57% |
| short-term reversal | -0.29 | -0.13 | -0.04 | 43% |
| low leverage | +0.03 | -0.32 | -0.11 | 10% |

Four themes pass the registered bar (both Indian halves, 60% of countries): **value**, investment, seasonality, profit growth. Quality and profitability, the heart of the Buffett checklist, did not add to momentum plus low risk in India after 2015.

**What we can already compute is not enough** (`PREREG_value_lite.md`, 0 of 6 pass): against COMBO's 18.7% a year, long-run reversal made 18.8% and seasonality 15.5%; dividend yield 16.6% against 17.3% on its shorter window. Against MOMVOL all three lost 3 to 6 points.
Real value needs profits, sales and book values, dated by filing.

## Part C: a pace for each indicator (0 of 6 pass)
Average lead over all eligible companies after an event, bought at the next open (t-value in brackets, months as observations):

| event | days 1-5 | days 6-21 | days 22-63 | days 64-126 | events |
|---|---|---|---|---|---|
| SURGE-UP: 5x normal trading, price up 3%+ | -0.4% (-7.8) | +0.1% (0.6) | +0.4% (0.7) | +0.4% (1.6) | 53,941 |
| SURGE-DOWN | -0.2% (-2.3) | -0.3% (-1.5) | -0.4% (-1.0) | -0.6% (-1.1) | 14,442 |
| DELIVERED: 3x normal delivery, price up | -0.1% (-1.7) | +0.4% (2.5) | +0.8% (2.4) | +1.0% (2.7) | 47,051 |
| BREAKOUT: new 252-day high (resistance) | +0.1% (1.1) | +0.4% (0.8) | +0.9% (1.0) | +1.0% (2.4) | 5,971 |
| BREAKDOWN: below the 200-day average (support) | +0.1% (-0.5) | -0.4% (-4.2) | -0.4% (-1.9) | +0.1% (-2.2) | 6,690 |
| RESULTS-UP: best tenth of reactions | +0.2% (0.2) | +0.9% (1.1) | +0.9% (1.1) | +0.8% (-0.7) | 2,073 |
| RESULTS-DOWN: worst tenth | -0.9% (-3.3) | -0.6% (-0.7) | -1.0% (-0.7) | -1.4% (-2.5) | 2,044 |

A round trip costs about 0.7% before 20% tax. Only bad results move far enough in the first week to pay for acting fast. The day after a big buyer shows up is, if anything, a bad day to buy.

| base | rule | after tax | Sharpe | worst fall | turnover | charges |
|---|---|---|---|---|---|---|
| COMBO | monthly | 17.6% | 0.66 | -61% | 1.6x | 0.4% |
| COMBO | FASTOUT | 16.5% | 0.61 | -64% | 3.0x | 0.8% |
| COMBO | FASTIN | 14.2% | 0.46 | -71% | 6.7x | 2.0% |
| COMBO | OWNPACE | 13.8% | 0.45 | -69% | 8.0x | 2.4% |
| MOMVOL | monthly | 21.0% | 0.64 | -76% | 2.2x | 0.6% |
| MOMVOL | FASTOUT | 19.3% | 0.59 | -76% | 4.5x | 1.2% |
| MOMVOL | FASTIN | 14.3% | 0.42 | -77% | 7.1x | 2.2% |
| MOMVOL | OWNPACE | 13.2% | 0.39 | -77% | 9.3x | 3.0% |

A first run showed FASTIN losing 12% a year. That was a bug (a company with two events in one week was on the list twice, paid for twice and held once). Fixed, tested, and the simulator now refuses such lists; the table is the corrected run.

**Still open:** real bulk and block deals with the buyer's name. The registers found start in 2026. We save NSE's file every day from 2026-12-24 (`investbot/nse/deals.py`); history since 2004 sits behind NSE's website.
