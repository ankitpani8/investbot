---
id: 730-panel-audit
depends: []
---
# A standing audit of the all-NSE panel

A wrong split factor looks like a brilliant or a terrible stock. Make the checks repeatable: `python main.py universe --audit`.

## Requirements
- `investbot/nse/audit.py`, read-only: sessions per year; companies per year; month returns above +100% or below -60% among companies
  trading over Rs 10 lakh a day, each with any adjustment event within 5 sessions; adjustments by source and year; correlation of the
  traded-value-weighted market with NIFTY 500; `study.external_check` against IIMA.
- Exit code 1 when a hard check fails: fewer than 235 sessions in a finished year, momentum correlation below 0.80, market correlation below 0.90,
  the newest session more than 7 days old, or a held or logged paper company without a price in the newest month.
- `python main.py slow decide` runs the hard checks first and refuses to log on failure.

## Acceptance criteria
- Tests on synthetic frames for each hard check, passing and failing. Suite green. No download.
