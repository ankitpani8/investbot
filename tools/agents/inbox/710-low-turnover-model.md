---
id: 710-low-turnover-model
depends: [700-drawdown-overlay]
model: opus
---
# A model that trades less

The first model ranked companies a little better than COMBO (mean rank IC 0.104 against 0.095 on ALL) and lost the gain to turnover
of 7 times a year. One more pre-registered attempt, aimed at that.

## Requirements
- First commit: `docs/research/PREREG_ml_v2.md`. Fix in advance: a 6-month label (purge 7 months), the same `features.ML`, the same LightGBM
  parameters, predictions averaged over the last 3 month-ends, the same portfolio rules. Exactly one variant. Pass rule: beats COMBO on the
  same dates, after tax, bootstrap p < 0.05, in the full window and in both halves.
- Extend `investbot/slow/ml.py` with parameters, keep the defaults, and keep its current results unchanged (test it).
- Report `docs/research/ml_v2_<year-month>.md` with yearly rank IC, turnover, after-tax return and feature importance.

## Acceptance criteria
- A test shows that no training label ends on or after the first prediction date for the 6-month label.
- No parameter search anywhere in the code. Suite green. Blocked (not worked around) if the panel is missing.
