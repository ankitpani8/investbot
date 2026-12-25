---
id: 700-drawdown-overlay
depends: []
model: opus
---
# Can a simple rule cut the sleeve's 60% fall?

The sleeve (COMBO on LIQ) fell 60% in 2008. Test, once, whether scaling its exposure at month-ends reduces the worst
fall without giving up the after-tax advantage over the index. Read `docs/DIRECTION.md` and `docs/research/PREREG_slow_factors.md` first.

## Requirements
- First commit: `docs/research/PREREG_overlay.md`, before any result exists. At most three rules, for example (a) market above its
  10-month average, else cash; (b) exposure = 15% / the sleeve's 6-month volatility, capped at 1; (c) both. State costs, tax on
  the extra sales, cash at 0%, windows, the bootstrap and the pass rule: worst fall at least 15 points smaller **and** after-tax return
  no more than 1 point a year lower, in both halves.
- `investbot/slow/portfolio.py::simulate` gains `exposure: dict[Timestamp, float] | None`. `None` must reproduce today's results
  exactly (test it). Reductions sell pro rata through `sell_fifo`, so tax and charges are real. One company may then hold several lots.
- `investbot/slow/overlay.py`: pure functions that return the exposure series, using data up to each month-end only.
- Report `docs/research/overlay_<year-month>.md`, including a null result. Change nothing in `paper.py`.

## Acceptance criteria
- The PREREG commit is older than the code commit. Truncation-invariance test for every exposure rule. Suite green.
- Blocked with `RESULT: BLOCKED needs python main.py universe` if `~/investbot_data/nse/panel.parquet` is missing. Never download.
