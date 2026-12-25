# Pre-registration: a model that trades less, and how a model may replace the rule

Written 2026-12-25, after the first model's result (`slow_factors_2026-12.md`) and before any result of this one. The first
model is why this one exists: it ranked a little better than COMBO and lost the gain to turnover of 7 times a year.

## Part 1: one variant, one shot
Same panel, universes (ALL, LIQ), features (`features.ML`), LightGBM parameters, portfolio, costs and tax as
`PREREG_slow_factors.md`. Exactly two changes:
1. label = cross-sectional rank of the open-to-open return over the next **6** months, so the purge is **7** months;
2. score = mean of the predictions at the last **3** month-ends (those available, at least 1).

Refit each January, first prediction January 2008. **Passes** on a universe when it beats COMBO on the same dates after tax over the
full window and in both halves (split 2016-12), with a one-sided bootstrap p < 0.05 on the monthly after-cost difference.

## Part 2: champion and challengers (the self-updating part)
- **Champion:** COMBO on LIQ. It decides the sleeve.
- **Challengers**, logged every month beside it from 2026-12-31 on: MOMVOL on LIQ, and the model of part 1 on LIQ, **refitted
  every month** on everything known by then (7-month purge). Refitting is how the system follows the latest market.
- The model is logged even if part 1 fails: its paper record is the only test on data nobody has seen.
- **Which features matter now** is reported each month (share of the model's gain; rank IC over the last 36 months). For reading,
  never for dropping or adding features by hand.
- **Promotion** is looked at once a year, in January. A challenger may replace the champion only when it has 24 or more logged months,
  is ahead of the champion after tax on paper, **and** beats it in a walk-forward over the full history with p < 0.05. Ankit approves
  the change. At most one change in 12 months.
- Choosing whatever did best lately is not allowed: that is the mistake this section exists to prevent.
