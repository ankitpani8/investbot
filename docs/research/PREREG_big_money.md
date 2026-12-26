# Pre-registration: following bulk and block deals

Written 2026-12-26, **before** any return was computed from this data. Committed first. Ankit's idea: big buys and sells are public the same evening, so reading them monthly may miss them.

**Data:** NSE's own archive, downloaded 2026-12-26: 249,404 bulk rows (one client trades 0.5% or more of a company's shares in a day) from 2004-01 and 13,825 block rows from 2005-11, with client names. Published after the close: known that evening,
bought at the next open. **Looked at so far:** counts and client names only. 43% of client-days end flat (day traders) and are dropped; so is everything where the client's net is under 95% of what it traded.

**Who counts** (by name, fixed now, in `investbot/slow/bigmoney.py`):
- INVESTOR: mutual funds, insurers, pension and provident funds, sovereign funds, and foreign long-only funds recognisable by name;
- DESK: index funds, ETFs, arbitrage, banks' and brokers' derivative desks (ODI, swaps, "securities", "capital markets"): dropped, they trade for others or for an index;
- OTHER: everyone else (companies, promoters, individuals, hedge and unknown funds).

**Event:** on one day the class as a whole is a net buyer (or seller) of at least 10% of the shares traded in the company that day, blocks included in the traded total. Four events: INVESTOR-BUY, INVESTOR-SELL, OTHER-BUY, OTHER-SELL.

## Part A: how fast does it fade? (descriptive)
As in `PREREG_world_and_pace.md` part C: lead over all eligible companies from the next open, sessions 1-5, 6-21, 22-63, 64-126, months as observations; also for 2005-15 and 2016-26 apart.

## Part B: strategies (8 tests)
Weekly grid, monthly list, INVESTOR events only (GOOD = INVESTOR-BUY, BAD = INVESTOR-SELL), rules as registered there: FASTOUT, FASTIN, OWNPACE on COMBO and MOMVOL = 6 tests. And monthly, in the way the project's rule "confirmation only" means it:
- DEALS: score = 2/3 the base's percentile + 1/3 the percentile of (INVESTOR net bought value in the last 63 sessions / value traded in them), none = 0.5; five decision days as in `PREREG_improve.md`; on both bases = 2 tests.

**Pass:** weekly ones as in `PREREG_world_and_pace.md` part C, DEALS as in `PREREG_improve.md`, with BH q < 0.10 over all 8. A pass earns a watched paper book.

**Expectation:** a buyer that large has often moved the price already, and a disclosed block sale is often at a discount that rebounds. The registers name the trade, not the reason.
