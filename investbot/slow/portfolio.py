"""
Monthly long-only portfolio with a rank buffer, dated costs, slippage and Indian capital-gains tax.

Timing: ranks use month-end *t*; orders fill at each stock's next open (``exec_open`` of the feature frame).
Tax reuses ``investbot.trading`` (FIFO lots, dated regimes, loss carry-forward, 31-Jan-2018 grandfathering).
Rules are those of docs/research/PREREG_slow_factors.md.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from types import SimpleNamespace

import numpy as np
import pandas as pd

from investbot.trading import tax_rules
from investbot.trading.lot_tracker import Lot, Realisation, sell_fifo
from investbot.trading.tax_ledger import CarryForward, compute_fiscal_year_tax
from investbot.trading.transaction_costs import estimate_costs
from investbot.slow.settings import S

_P, _C = S["portfolio"], S["costs"]
N_NAMES, KEEP_RANK, CAPITAL = _P["names"], _P["keep_rank"], float(_P["capital"])
BROKERAGE_CAP, BROKERAGE_RATE, DP_CHARGE, GST = _C["brokerage_cap"], _C["brokerage_rate"], _C["dp_charge"], _C["gst"]
SLIPPAGE = tuple((float(floor), rate) for floor, rate in _C["slippage"])  # daily value in 2026 rupees, one way
# DEFLATOR restates the liquidity floors over history (registered at 6%); it is not the inflation used for real returns
DEFLATOR, BASE_YEAR = 0.06, 2026
MIN_ORDER = float(_P["min_order"])
DELIST_HAIRCUT, DELIST_BELOW_HIGH = _C["delisting_haircut"], 0.5


def real_value(tv, when) -> np.ndarray | float:
    """Traded value restated in 2026 rupees."""
    return tv * (1 + DEFLATOR) ** (BASE_YEAR - pd.DatetimeIndex(np.atleast_1d(when)).year.to_numpy())


def slippage(tv_real: float) -> float:
    return next(rate for floor, rate in SLIPPAGE if not tv_real < floor)


@lru_cache(maxsize=None)
def _regime(day: date):
    return tax_rules.regime_for("equity", day)


@dataclass
class Market:
    """Month x company matrices, built once and shared by every run."""

    ends: pd.DatetimeIndex
    exec_day: list[date]
    roots: np.ndarray
    close: np.ndarray  # adjusted close at the month-end, NaN when not trading
    fill: np.ndarray  # next open, NaN when it cannot be traded
    slip: np.ndarray
    hi52: np.ndarray
    last_row: np.ndarray  # index of the last month in which the company still traded
    fmv: np.ndarray  # adjusted close on 31-Jan-2018
    locked: np.ndarray  # +1 / -1: the fill session was stuck at the upper / lower circuit

    @classmethod
    def from_months(cls, months: pd.DataFrame, sessions: pd.DatetimeIndex) -> Market:
        ends = pd.DatetimeIndex(np.sort(months["m"].unique()))
        roots = np.sort(months["root"].unique())
        i, j = ends.get_indexer(months["m"]), np.searchsorted(roots, months["root"].to_numpy(str))

        def grid(x):
            a = np.full((len(ends), len(roots)), np.nan)
            a[i, j] = x
            return a

        tv = real_value(months["tv_126"].fillna(0).to_numpy(), months["m"])
        nxt = np.minimum(sessions.get_indexer(ends) + 1, len(sessions) - 1)
        close = grid(months["c"].to_numpy(float))
        traded = np.isfinite(close)
        jan18 = ends.get_indexer([pd.Timestamp("2018-01-31")])[0]
        return cls(
            ends, [d.date() for d in sessions[nxt]], roots, close, grid(months["exec_open"].to_numpy(float)),
            grid([slippage(x) for x in tv]), grid(months["hi52"].to_numpy(float)),
            len(ends) - 1 - np.argmax(traded[::-1], axis=0), close[jan18] if jan18 >= 0 else np.full(len(roots), np.nan),
            np.nan_to_num(grid(months["locked"].to_numpy(float))),
        )


@dataclass
class Run:
    nav: pd.Series  # month-end value, after costs and after tax already paid
    final: float  # everything sold on the last month-end, all tax settled
    cagr: float
    turnover: float  # one-way, per year, share of average value
    costs: float
    tax: float
    trades: int
    holdings: dict = field(default_factory=dict)  # month-end -> names held after the rebalance
    realised: list = field(default_factory=list)
    orders: list = field(default_factory=list)  # rebalancing only: (day, side, column, quantity, price, cost)


def _order_cost(side: str, value: float, day: date):
    c = estimate_costs(side, value, _regime(day), brokerage_per_order=min(BROKERAGE_CAP, BROKERAGE_RATE * value))
    if side == "SELL":
        dp = DP_CHARGE * (1 + GST)
        c.brokerage += dp
        c.total += dp
    return c


def simulate(
    market: Market,
    ranks: dict[pd.Timestamp, np.ndarray],
    start: str,
    end: str | None = None,
    *,
    tax: bool = True,
    capital: float = CAPITAL,
    n_names: int = N_NAMES,
    keep_rank: int = KEEP_RANK,
    haircut: float = DELIST_HAIRCUT,
    every: int = 1,
    slip_multiple: float = 1.0,
    respect_circuits: bool = False,
    whole_shares: bool = False,
    exposure: dict | None = None,
    no_buy: set | None = None,
    weights: dict | None = None,
    fill_slots: bool = False,
    cash_rate: dict | None = None,
    count: dict | None = None,
    count_keep: int = 2,
    tax_aware: bool = False,
    income: np.ndarray | None = None,
    charges: bool = True,
) -> Run:
    """Run one strategy. ``ranks[m]``: column indices of the eligible companies, best first.

    A month without an entry in ``ranks`` is a month without a decision: everything is held.
    ``whole_shares``: buy whole shares and pass over a company whose share costs more than its slot. Only
    meaningful for recent months, where adjusted prices are still what a share costs.
    ``respect_circuits``: no buy in a session locked at the upper circuit, no sale in one locked at the lower.

    Optional rules (PREREG_risk_rules.md), all off by default, keyed by month-end: ``exposure``: share of ``n_names``
    to hold (the lowest-ranked go first; a new buy gets at most 1/``n_names`` of the book); ``no_buy``: months
    without new buys; ``weights``: per-company shares of the new money; ``fill_slots``: split the cash over all free
    slots, so unfilled ones stay cash; ``cash_rate``: after-tax interest earned on cash in the month that ends there.

    From PREREG_improve.md, also off by default: ``count``: names to hold per month, kept to ``count_keep`` times that rank, nothing sold only because
    the count fell; ``tax_aware``: a gain 9 to 12 months old waits for its first anniversary while the company ranks in the upper half;
    ``income``: month x company dividend per adjusted share paid in the month that ends there; ``charges``: False leaves out all charges.
    """
    free_order = lambda side, value, day: SimpleNamespace(brokerage=0.0, total=0.0, stt=0.0)  # noqa: E731
    order_cost = _order_cost if charges else free_order
    if any(len(np.unique(x)) != len(x) for x in ranks.values()):
        raise ValueError("a company appears twice on a list: it would be paid for twice and held once")
    slip = market.slip * slip_multiple
    can_sell = np.isfinite(market.fill) & ~(respect_circuits & (market.locked < 0))
    can_buy = np.isfinite(market.fill) & ~(respect_circuits & (market.locked > 0))
    t0 = market.ends.searchsorted(pd.Timestamp(start))
    t1 = len(market.ends) - 1 if end is None else market.ends.searchsorted(pd.Timestamp(end), "right") - 1
    cash, lots, last_px = capital, {}, {}
    realised: list[Realisation] = []
    carry, paid_fy, costs, traded_value, n_trades, tax_paid = CarryForward(), None, 0.0, 0.0, 0, 0.0
    nav, held_log, orders = {}, {}, []

    def sell(r: int, price: float, day: date, charged: bool = True) -> None:
        nonlocal cash, costs, traded_value, n_trades
        lot = lots.pop(r)
        value = lot.remaining_qty * price
        cost = order_cost("SELL", value, day) if charged else None
        fmv = market.fmv[r]
        done, _ = sell_fifo([lot], lot.remaining_qty, price, day, _regime(day), sell_costs=cost if charges else None,
                            fmv_2018_01_31=float(fmv) if np.isfinite(fmv) else None)
        realised.extend(done)
        orders.append((day, "SELL", r, lot.remaining_qty, price, cost.total if cost else 0.0))
        cash += value - (cost.total if cost else 0.0)
        costs += cost.total if cost else 0.0
        traded_value += value
        n_trades += 1

    def settle(fy: str) -> float:
        nonlocal carry
        out = compute_fiscal_year_tax([x for x in realised if tax_rules.fiscal_year(x.sell_date) == fy], fy, carry)
        carry = out.carry_forward_out
        return out.estimated_tax_liability

    for t in range(t0, t1 + 1):
        if cash_rate is not None and t > t0 and cash > 0:
            cash *= 1 + cash_rate.get(market.ends[t], 0.0)
        for r in lots:
            if np.isfinite(market.close[t, r]):
                last_px[r] = market.close[t, r]
        if income is not None and t > t0:
            cash += sum(x.remaining_qty * income[t, r] for r, x in lots.items() if np.isfinite(income[t, r]))
        nav[market.ends[t]] = cash + sum(x.remaining_qty * last_px[r] for r, x in lots.items())
        if t == t1:
            break
        day = market.exec_day[t]
        fy = tax_rules.fiscal_year(day)
        if tax and paid_fy is not None and fy != paid_fy:
            due = settle(paid_fy)
            cash, tax_paid = cash - due, tax_paid + due
        paid_fy = fy

        order = ranks.get(market.ends[t]) if (t - t0) % every == 0 else None
        # companies that never trade again: out at the last close, less a haircut when they had collapsed
        for r in [r for r in lots if market.last_row[r] <= t]:
            collapsed = market.hi52[market.last_row[r], r] < DELIST_BELOW_HIGH
            sell(r, last_px[r] * (1 - haircut if collapsed else 1.0), day, charged=False)
        if order is not None:
            keep = set(order[:keep_rank if count is None else count_keep * count[market.ends[t]]].tolist())
            if tax_aware:
                keep |= {r for r in order[:len(order) // 2].tolist() if r in lots and 270 <= (day - lots[r].buy_date).days <= 366
                         and np.isfinite(market.fill[t, r]) and market.fill[t, r] > lots[r].buy_price}
            for r in [r for r in lots if r not in keep and can_sell[t, r]]:
                sell(r, market.fill[t, r] * (1 - slip[t, r]), day)
        if cash < 0:  # the April tax bill: sell the lowest-ranked holdings until it is covered
            place = {r: i for i, r in enumerate(order)} if order is not None else {}
            for r in sorted(lots, key=lambda r: -place.get(r, 10**9)):
                if cash >= 0:
                    break
                if can_sell[t, r]:
                    sell(r, market.fill[t, r] * (1 - slip[t, r]), day)
        target = n_names if exposure is None else int(round(exposure.get(market.ends[t], 1.0) * n_names))
        if count is not None and order is not None:
            target = count[market.ends[t]]
        elif order is not None and len(lots) > target:
            place = {r: i for i, r in enumerate(order)}
            for r in sorted(lots, key=lambda r: -place.get(r, 10**9)):
                if len(lots) <= target:
                    break
                if can_sell[t, r]:
                    sell(r, market.fill[t, r] * (1 - slip[t, r]), day)
        if order is not None and not (no_buy and market.ends[t] in no_buy):
            free = max(target - len(lots), 0)
            new = [r for r in order.tolist() if r not in lots and can_buy[t, r]]
            if whole_shares and free:
                new = [r for r in new if market.fill[t, r] * (1 + slip[t, r]) * 1.002 <= cash / free]
            new = new[:free]
            if new and cash / len(new) >= MIN_ORDER:
                slot = cash / (free if fill_slots else len(new))
                if exposure is not None:
                    slot = min(slot, nav[market.ends[t]] / n_names)
                split = None
                if weights is not None:
                    w = weights[market.ends[t]][new]
                    split = dict(zip(new, cash * w / w.sum()))
                for r in new:
                    each = slot if split is None else split[r]
                    cost = order_cost("BUY", each / 1.002, day)  # sized so value + charges fit the budget
                    value = each - cost.total
                    price = market.fill[t, r] * (1 + slip[t, r])
                    if whole_shares:
                        value = np.floor(value / price) * price
                        cost = order_cost("BUY", value, day)
                    lots[r] = Lot(f"{r}-{day}", r, day, price, value / price, value / price, cost.total)
                    last_px[r] = market.fill[t, r]
                    cash -= value + cost.total
                    orders.append((day, "BUY", r, value / price, price, cost.total))
                    costs += cost.total
                    traded_value += value
                    n_trades += 1
        held_log[market.ends[t]] = sorted(lots)

    series = pd.Series(nav)
    placed = list(orders)  # without the closing sale below, which only values the book
    day = market.ends[t1].date()
    for r in list(lots):
        s = slip[t1, r]
        sell(r, last_px[r] * (1 - (s if np.isfinite(s) else SLIPPAGE[-1][1])), day)
    if tax:
        due = 0.0
        if paid_fy is not None and tax_rules.fiscal_year(day) != paid_fy:
            due += settle(paid_fy)
        due += settle(tax_rules.fiscal_year(day))
        cash, tax_paid = cash - due, tax_paid + due
    years = (market.ends[t1] - market.ends[t0]).days / 365.25
    # on the day a paper book opens no time has passed: no yearly figures yet
    return Run(series, cash, (max(cash, 0) / capital) ** (1 / years) - 1 if years else 0.0,
               traded_value / 2 / series.mean() / years if years else 0.0, costs, tax_paid, n_trades, held_log, realised, placed)


def index_buy_and_hold(level: pd.Series, *, tax: bool = True, capital: float = CAPITAL) -> tuple[float, float]:
    """(final value, CAGR) of one purchase of an index fund, sold and taxed on the last day."""
    level = level.dropna()
    first, last = level.index[0].date(), level.index[-1].date()
    buy = _order_cost("BUY", capital / 1.002, first)
    qty = (capital - buy.total) / level.iloc[0]
    value = qty * level.iloc[-1]
    cost = _order_cost("SELL", value, last)
    jan18 = level[level.index <= "2018-01-31"]
    lot = Lot("index", 0, first, float(level.iloc[0]), qty, qty, buy.total)
    done, _ = sell_fifo([lot], qty, float(level.iloc[-1]), last, _regime(last), sell_costs=cost,
                        fmv_2018_01_31=float(jan18.iloc[-1]) if len(jan18) and first < date(2018, 2, 1) else None)
    due = compute_fiscal_year_tax(done, tax_rules.fiscal_year(last)).estimated_tax_liability if tax else 0.0
    final = value - cost.total - due
    return final, (final / capital) ** (365.25 / (level.index[-1] - level.index[0]).days) - 1
