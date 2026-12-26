# Pre-registration: stay away from companies with big trades by unknown parties

Written 2026-12-26, before the code. Committed first. **Not a clean test:** the idea comes from part A of `PREREG_big_money.md` on the same history (after OTHER-BUY and OTHER-SELL, a lag of 2.5 to 2.8% in sessions 64-126, t -3.5 and -4.0, both halves).
What is not known yet: whether our lists hold such companies often enough for it to matter, and what is left after costs and tax.

**Rule AVOID:** a company with an OTHER-BUY or OTHER-SELL event in the last 183 days can't be on the list (not bought; sold when held). COMBO and MOMVOL, 30 names, five decision days, everything else and the pass rule as in `PREREG_improve.md`.
2 tests, BH q < 0.10. **Because the idea was seen first, a pass only earns a watched paper line, and is reported as "found, then checked on the same data".** One look, no variants.
