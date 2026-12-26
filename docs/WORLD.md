# The same rule in 13 other countries, on paper

**Why:** one market gives one answer slowly. India's rule runs untouched in the United States, Canada, Brazil, the United Kingdom, Germany, France, Sweden, Saudi Arabia, Israel, Japan, South Korea, Taiwan and Australia.
Each market is judged against its own eligible companies, so a rising market doesn't count as skill.

| for | against |
|---|---|
| Evidence comes about twice as fast (13 markets move together enough to be worth about 2 separate ones) | Not 13 times as fast |
| A rule that only fits India would show itself | A rule that works abroad may still fail in India |
| Shows whether the code is ready for any market: a new one is a block in `config/world.yaml` and its companies | Free data (Yahoo): splits and units are sometimes wrong, no official closing auction, no delisting returns |
| No survivorship bias: the lists were frozen on 2026-12-26 and only the future counts | No honest backtest on this data, because it only knows companies that still exist |
| | Taxes, broker access and currency are left out: this tests the rule, not whether an Indian resident should buy there |

**Every month, days 1 to 10** (`tools/paper/monthly.sh`, after India's decision): prices of about 3,780 companies, then one line per market in `docs/paper/world/decisions.jsonl` (append-only, committed at once), then `REPORT.md`.
A market with fewer than 100 eligible companies, stale prices or a poor answer from Yahoo is not logged that month, and says so. Orders fill at the first open dated after the log entry.
Companies with a daily move above +150% or below -75% in the last 14 months are left out: nearly always a data error. No market is dropped later for doing badly.
Also out, by hand, before the first decision (`investbot/world/left_out.csv`): listed funds, preference shares and second share classes. A listed fund barely moves, so a low-volatility rule would buy a list of funds.
Judgement calls: holding companies that run what they own (Investor, Industrivärden, Soul Pattinson), asset managers and property trusts stay.

**By hand:** `python main.py world check` fetches and ranks everything and logs nothing. `--market JP` tries one.

**Before anyone else uses it:** Yahoo's data is for personal use; a product needs licensed prices. The factor data behind `docs/research/world_and_pace_2026-12.md` is licensed for non-commercial use.
**Law:** publishing the same list to everyone is treated differently from country to country. In the United States impersonal publications fall outside adviser registration (Lowe v. SEC, 1985), with limits. The EU, the UK and the others were not checked.
Take advice from a lawyer in the country before launching anywhere. Paper trading needs none of this.
