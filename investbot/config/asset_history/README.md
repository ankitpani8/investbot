Monthly returns in rupees, used only by the digital twins (`investbot/slow/twins.py`).

- `gold`: London price x USD/INR (monthly averages) to 2007-03, then GOLDBEES month-end prices.
- `intl`: S&P 500 with dividends x USD/INR, both monthly averages, so its volatility reads lower than month-end prices would show.

Built 2026-12-25 from github.com/datasets/{gold-prices, exchange-rates, s-and-p-500} and the eod2 GOLDBEES file.
