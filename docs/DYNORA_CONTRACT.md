# The InvestBot → Dynora contract (version 1)

`python main.py slow dynora` prints one insert for Dynora's `signals` table (`--json` for the raw object). Built by
`investbot/slow/contract.py`, read by `src/engine/signal.ts` in Dynora.

| field | meaning |
|---|---|
| `status` | `research`, `paper` or `live`. Dynora acts only on `live`, at most 45 days old, for users who opted in |
| `views` | percentage-point tilts per bucket, at most ±10. Always 0 unless live |
| `payload.sleeve.holdings` | company symbols, no weights in rupees |
| `payload.sleeve.capacity_crore` | rupees (crore) that can follow the list in total before its own orders move prices; 0 while nothing is held |
| `payload.sleeve.max_share_of_equity` | 25: the rest of equity stays in an index fund |
| `payload.assumptions.equity` | return and volatility of the **index**, percent a year |

**Assumptions.** Return = the last 12 months' T-bill return + 4.8% (the market's geometric premium since 1994, IIMA
library). Volatility = the market's since 2005. The sleeve's backtested edge is never added, so a net-worth plan
does not depend on it.

**Division of labour.** Dynora never tells InvestBot what anyone owns or earns, and InvestBot never sends an amount of
money. Dynora works fully without a signal.
