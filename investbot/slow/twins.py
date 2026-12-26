"""
Digital twins: invented households that follow Dynora's rule for new money through history (docs/research/PREREG_twins.md).

Pure and vectorised: arrays are households x settings. Every setting is lived by the same households on the same paths, so
settings can be compared; the number of twins says nothing about the strategy's edge, because all share one market history.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
import pandas as pd

SEED, HOUSEHOLDS = 20261225, 2000
BUCKETS = ("equity", "debt", "gold", "cash", "intl")  # Dynora's order
# Dynora's mixes when the study was registered. Its balanced default has had 15% gold (45% shares) since 2026-12-26.
TARGETS = {"conservative": (20, 60, 10, 10, 0), "balanced": (50, 30, 10, 5, 5), "growth": (65, 15, 7, 3, 10)}
BOOKS = ("COMBO", "MOMVOL", "MOMTREND")
BANDS = (50_000.0, 200_000.0, 1_000_000.0, 5_000_000.0)
EMERGENCY, SHARES, REBALANCE = (3, 6, 12), (25, 40, 60), ("new money only", "yearly")
BASELINE = dict(risk="balanced", emergency=6, book="INDEX", share=0, rebalance="new money only")
INFLATION, SPENDING_GROWTH, GAINS_TAX, REBALANCE_BAND, UNIT = 0.06, 0.06, 0.125, 0.05, 500.0
BLOCK, GOAL_HORIZON, NEAR = 12, 84, 36


@dataclass
class Returns:
    """Monthly returns, one row per month. ``books``: book x band x month. ``exit``: value kept when a book is sold for good."""

    months: list[str]
    index: np.ndarray
    debt: np.ndarray
    gold: np.ndarray
    cash: np.ndarray
    intl: np.ndarray
    books: np.ndarray
    exit: np.ndarray

    def with_edge(self, k: float) -> Returns:
        """Books at a share ``k`` of their lead over the index."""
        return Returns(self.months, self.index, self.debt, self.gold, self.cash, self.intl,
                       self.index + k * (self.books - self.index), self.exit)


def settings() -> pd.DataFrame:
    equity = [("INDEX", 0)] + list(product(BOOKS, SHARES))
    return pd.DataFrame([dict(risk=r, emergency=e, book=b, share=s, rebalance=how)
                         for r, e, (b, s), how in product(TARGETS, EMERGENCY, equity, REBALANCE)])


def households(n: int = HOUSEHOLDS, seed: int = SEED, longest: int = 132) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    income = np.exp(rng.uniform(np.log(25_000), np.log(500_000), n))
    spending = income * rng.uniform(0.45, 0.90, n)
    start = income * rng.uniform(0, 60, n)
    horizon = rng.integers(60, longest + 1, n)
    due = np.where(rng.random(n) < 0.6, np.minimum(rng.integers(24, 85, n), horizon), 0)
    goal = rng.uniform(0.05, 0.40, n) * (start + due * (income - spending))
    jobless = np.zeros((n, longest), bool)
    lost, spell = rng.random((n, longest)) < 0.025 / 12, rng.integers(3, 10, (n, longest))
    for h, t in zip(*np.nonzero(lost)):
        jobless[h, t:t + spell[h, t]] = True
    return dict(income=income, spending=spending, start=start, growth=rng.uniform(0.04, 0.10, n), horizon=horizon, due=due,
                goal=np.where(due > 0, goal, 0.0), jobless=jobless, where=rng.random(n))


def paths(homes: dict, first: int, last: int, resampled: bool, seed: int = SEED, longest: int = 132) -> np.ndarray:
    """households x step -> row of the return table, inside months ``first`` .. ``last`` (exclusive)."""
    n, span = len(homes["income"]), last - first
    if not resampled:
        begin = np.floor(homes["where"] * (span - np.minimum(homes["horizon"], span) + 1)).astype(int)
        return first + np.minimum(begin[:, None] + np.arange(longest), span - 1)
    rng = np.random.default_rng(seed + 1)
    blocks = rng.integers(0, span, (n, longest // BLOCK + 1))
    return first + ((blocks[:, :, None] + np.arange(BLOCK)) % span).reshape(n, -1)[:, :longest]


def _round(x: np.ndarray) -> np.ndarray:
    return np.floor(x / UNIT + 0.5) * UNIT


def allocate(free, have: list, goal_gap, goal_months, need, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Dynora's ``recommend()``: (to the emergency fund, to the goal, new money per bucket). ``have``: Dynora's five buckets."""
    liquid = have[3] + have[1]
    safety = np.where(need > liquid, _round(np.minimum(need - liquid, free * 0.5)), 0.0)
    free = free - safety
    wanted = np.where(goal_months > 0, goal_gap / np.maximum(goal_months, 1), goal_gap)
    goal = np.where((goal_gap > 0) & (goal_months <= GOAL_HORIZON), np.minimum(np.ceil(wanted / UNIT) * UNIT, free), 0.0)
    free = free - goal
    reserve = np.minimum(need, liquid)
    from_cash = np.minimum(have[3], reserve)
    current = [have[0], np.maximum(have[1] - (reserve - from_cash), 0), have[2], have[3] - from_cash, have[4]]
    total = sum(current) + free
    missing = np.stack([np.maximum(target[i] * total - current[i], 0) for i in range(5)])
    gap = missing.sum(0)
    raw = np.where(gap > 0, free * missing / np.where(gap > 0, gap, 1), free * target)
    biggest = raw.argmax(0)[None]
    small = raw.copy()
    np.put_along_axis(small, biggest, 0.0, 0)
    new = _round(small)
    new = np.where(new.sum(0) > free, np.floor(small / UNIT) * UNIT, new)
    rest = new.sum(0)
    np.put_along_axis(new, biggest, np.maximum(free - rest, 0)[None], 0)
    return safety, goal, new


def live(homes: dict, table: pd.DataFrame, ret: Returns, path: np.ndarray, steps: int | None = None) -> dict[str, np.ndarray]:
    """Run every household under every setting. Returns households x settings arrays (see the end of the function)."""
    n, s = len(homes["income"]), len(table)
    col = lambda x: np.asarray(x)[:, None]  # noqa: E731
    target = np.array([TARGETS[r] for r in table["risk"]], float).T[:, None, :] / 100
    months_kept, share = table["emergency"].to_numpy()[None], table["share"].to_numpy()[None] / 100
    book = np.array([BOOKS.index(b) if b in BOOKS else 0 for b in table["book"]])
    yearly = (table["rebalance"] == "yearly").to_numpy()[None]
    keep = ret.exit[book][None]
    horizon, due = col(homes["horizon"]), col(homes["due"])
    zero = np.zeros((n, s))
    mix = [col(homes["start"]) * target[i] + zero for i in range(5)]
    fund, sleeve, debt, gold, cash, intl = mix[0], zero.copy(), mix[1], mix[2], mix[3], mix[4]
    basis = {"fund": fund.copy(), "gold": gold.copy(), "intl": intl.copy()}
    pot = {"fund": fund, "sleeve": sleeve, "debt": debt, "gold": gold, "cash": cash, "intl": intl, "near": zero.copy(), "far": zero.copy()}
    put_in, paid_out = col(homes["start"]) + zero, zero.copy()  # in rupees of the first month
    ledger = {"in": put_in.copy(), "out": zero.copy()}  # the same in rupees of the day
    unit, peak, fall = np.ones((n, s)), np.ones((n, s)), zero.copy()
    broke, met, forced, taxed = np.zeros((n, s), bool), np.ones((n, s), bool), np.zeros((n, s), bool), zero.copy()
    worth, real = zero.copy(), zero.copy()
    monthly = (1 + INFLATION) ** (1 / 12)

    def rate(name):  # tax per rupee sold
        v = pot[name]
        return GAINS_TAX * np.where(v > 0, np.maximum(1 - basis[name] / np.where(v > 0, v, 1), 0), 0)

    def take(name, gross):
        """Sell ``gross`` of a pot; returns what is left after tax."""
        if name in basis:
            tax = gross * rate(name)
            v = pot[name]
            basis[name] = basis[name] * np.where(v > 0, 1 - gross / np.where(v > 0, v, 1), 1)
        else:
            tax = gross * (1 - keep) if name == "sleeve" else 0.0
        pot[name] = pot[name] - gross
        taxed[...] += tax
        return gross - tax

    def withdraw(amount, on, order):
        """Pay ``amount`` where ``on``; returns what could not be paid."""
        left = np.where(on, amount, 0.0) + zero
        for name in order:
            net = 1 - (rate(name) if name in basis else (1 - keep) if name == "sleeve" else 0.0)
            gross = np.minimum(pot[name], left / net)
            left = left - take(name, gross)
        return np.maximum(left, 0)

    safest = ("cash", "debt", "gold", "intl", "fund", "sleeve", "near", "far")
    steps = path.shape[1] if steps is None else steps
    for t in range(steps):
        on, row = horizon > t, path[:, t]
        before = sum(pot.values())
        band = np.clip(np.searchsorted(BANDS, pot["sleeve"], "right") - 1, 0, len(BANDS) - 1)
        r = {"fund": col(ret.index[row]), "debt": col(ret.debt[row]), "gold": col(ret.gold[row]), "cash": col(ret.cash[row]),
             "intl": col(ret.intl[row]), "near": col(ret.debt[row]), "far": col((ret.index[row] + ret.debt[row]) / 2),
             "sleeve": ret.books[np.broadcast_to(book, (n, s)), band, row[:, None]]}
        for k in pot:
            pot[k] = np.where(on, pot[k] * (1 + r[k]), pot[k])
        after = sum(pot.values())
        unit = np.where(on & (before > 0), unit * after / np.where(before > 0, before, 1) / monthly, unit)
        peak = np.maximum(peak, unit)
        fall = np.minimum(fall, unit / peak - 1)

        year, price = t // 12, monthly ** (t + 1)
        income = np.where(homes["jobless"][:, t], 0.0, homes["income"] * (1 + homes["growth"]) ** year)
        spending = homes["spending"] * (1 + SPENDING_GROWTH) ** year
        surplus = col(income - spending)
        short = on & (surplus < 0)
        shares_before = pot["fund"] + pot["sleeve"]
        unpaid = withdraw(-surplus, short, safest)
        paid_out += np.where(short, -surplus - unpaid, 0) / price
        ledger["out"] += np.where(short, -surplus - unpaid, 0)
        broke |= unpaid > 1
        forced |= short & (pot["fund"] + pot["sleeve"] < shares_before - 1)

        need = months_kept * col(spending)
        waiting = on & (due > t + 1)
        months_left = np.where(due > t + 1, due - t - 1, 0)
        saved = pot["near"] + pot["far"]
        free = np.where(on & (surplus > 0), surplus, 0.0) + zero
        have = [pot["fund"] + pot["sleeve"], pot["debt"], pot["gold"], pot["cash"], pot["intl"]]
        gap = np.where(waiting, np.maximum(col(homes["goal"]) - saved, 0), 0.0)
        safety, goal, new = allocate(free, have, gap, months_left, need, target)
        put_in += free / price
        ledger["in"] += free
        near = months_left <= NEAR
        pot["near"] += np.where(near, goal, 0)
        pot["far"] += np.where(near, 0, goal)
        pot["debt"] += new[1]
        pot["cash"] += safety + new[3] + np.maximum(free - safety - goal - new.sum(0), 0)
        for name, i in (("gold", 2), ("intl", 4)):
            pot[name] += new[i]
            basis[name] += new[i]
        equity = have[0] + new[0]
        opened = pot["sleeve"] > 0
        to_sleeve = np.where(opened & (pot["sleeve"] < share * equity), share * new[0], 0.0)
        pot["fund"] += new[0] - to_sleeve
        basis["fund"] += new[0] - to_sleeve
        pot["sleeve"] += to_sleeve
        start = on & ~opened & (share * equity >= BANDS[0])
        if start.any():
            pot["sleeve"] += take("fund", np.where(start, np.minimum(share * equity, pot["fund"]), 0.0))

        now = on & (due == t + 1)
        if now.any():
            from_pot = np.minimum(np.where(now, pot["near"] + pot["far"], 0), col(homes["goal"]))
            first = np.minimum(pot["near"], from_pot)
            pot["near"], pot["far"] = pot["near"] - first, pot["far"] - (from_pot - first)
            unpaid = withdraw(col(homes["goal"]) - from_pot, now, safest[:6])
            met &= ~(now & (unpaid > 1))
            paid_out += np.where(now, col(homes["goal"]) - unpaid, 0) / price
            ledger["out"] += np.where(now, col(homes["goal"]) - unpaid, 0)
            pot["cash"] += np.where(now, pot["near"] + pot["far"], 0)
            pot["near"], pot["far"] = np.where(now, 0, pot["near"]), np.where(now, 0, pot["far"])

        if t % 12 == 11 and yearly.any():
            _rebalance(pot, basis, take, target, share, need, on & yearly, unit)
        ends = horizon == t + 1
        if ends.any() or t == steps - 1:
            stop = ends if t < steps - 1 else on
            net = sum(pot[k] for k in ("debt", "cash", "near", "far")) + pot["sleeve"] * keep + sum(pot[k] * (1 - rate(k)) for k in basis)
            worth = np.where(stop, net, worth)
            real = np.where(stop, net / price, real)
    return {"multiple": (real + paid_out) / put_in, "fall": fall, "broke": broke, "met": met, "forced": forced,
            "has_goal": np.broadcast_to(due > 0, (n, s)), "worth": worth, "put_in_nominal": ledger["in"], "paid_out": ledger["out"], "sleeve": pot["sleeve"], "taxed": taxed}


def _rebalance(pot, basis, take, target, share, need, on, unit) -> None:
    """Bring the long-term money back to target where a slot is more than the band away. The emergency money stays put."""
    liquid = pot["cash"] + pot["debt"]
    reserve = np.minimum(need, liquid)
    held = np.minimum(pot["cash"], reserve)
    current = {"equity": pot["fund"] + pot["sleeve"], "debt": np.maximum(pot["debt"] - (reserve - held), 0), "gold": pot["gold"],
               "cash": pot["cash"] - held, "intl": pot["intl"]}
    total = sum(current.values())
    off = np.stack([current[b] - target[i] * total for i, b in enumerate(BUCKETS)])
    in_sleeve = np.where(current["equity"] > 0, pot["sleeve"] / np.where(current["equity"] > 0, current["equity"], 1), 0)
    drifted = (pot["sleeve"] > 0) & (np.abs(in_sleeve - share) > REBALANCE_BAND)
    go = on & (total > 0) & ((np.abs(off).max(0) > REBALANCE_BAND * total) | drifted)
    want_equity = target[0] * total
    sleeve_wanted = np.where(pot["sleeve"] > 0, share * want_equity, 0)
    want = {"fund": want_equity - sleeve_wanted, "sleeve": sleeve_wanted, "gold": target[2] * total, "intl": target[4] * total,
            "debt": target[1] * total + (reserve - held), "cash": target[3] * total + held}
    whole, raised = sum(pot[k] for k in want), 0.0
    for k in want:
        raised = raised + take(k, np.where(go, np.maximum(pot[k] - want[k], 0), 0.0))
    lacking = {k: np.where(go, np.maximum(want[k] - pot[k], 0), 0.0) for k in want}
    total_lacking = sum(lacking.values())
    part = np.where(total_lacking > 0, raised / np.where(total_lacking > 0, total_lacking, 1), 0)
    for k in want:
        add = lacking[k] * part
        pot[k] = pot[k] + add
        if k in basis:
            basis[k] = basis[k] + add
    now = sum(pot[k] for k in want)
    unit *= np.where(whole > 0, now / np.where(whole > 0, whole, 1), 1)


def score(runs: list[dict], table: pd.DataFrame) -> pd.DataFrame:
    """One row per setting; ``runs`` are pooled over households."""
    pool = lambda k: np.concatenate([r[k] for r in runs])  # noqa: E731
    multiple, fall, goal = pool("multiple"), pool("fall"), pool("has_goal")
    return table.assign(
        unlucky=np.quantile(multiple, 0.10, axis=0), middle=np.median(multiple, axis=0), lucky=np.quantile(multiple, 0.90, axis=0),
        lost_money=(multiple < 1).mean(0), fall=np.quantile(fall, 0.05, axis=0), usual_fall=np.median(fall, axis=0),
        goals_met=(pool("met") & goal).sum(0) / np.maximum(goal.sum(0), 1), broke=pool("broke").mean(0), forced=pool("forced").mean(0))


def eligible(t: pd.DataFrame, base: pd.Series) -> pd.Series:
    """The three limits of the registration, against the baseline row."""
    return (t["goals_met"] >= base["goals_met"] - 0.005) & (t["broke"] <= base["broke"] + 0.005) & (t["fall"] >= base["fall"] - 0.03)


def row_of(t: pd.DataFrame, wanted: dict) -> pd.Series:
    hit = np.logical_and.reduce([t[k] == v for k, v in wanted.items()])
    return t[hit].iloc[0]


def choose(early: pd.DataFrame, late: pd.DataFrame, risk: str) -> dict:
    """Pick on the first half, check on the second. ``confirmed`` False: the present default stays."""
    base = BASELINE | {"risk": risk}
    a, b = early[early["risk"] == risk], late[late["risk"] == risk]
    a0, b0 = row_of(a, base), row_of(b, base)
    best = a[eligible(a, a0)].sort_values("unlucky", ascending=False).iloc[0]
    pick = {k: best[k] for k in base}
    then = row_of(b, pick)
    ok = bool(eligible(b.loc[[then.name]], b0).iloc[0] and then["unlucky"] > b0["unlucky"])
    return {"pick": pick, "early": best, "late": then, "early_base": a0, "late_base": b0, "confirmed": ok, "eligible": int(eligible(a, a0).sum())}


def lump_sum(ret: Returns, amount: float = 1_000_000.0) -> pd.DataFrame:
    """One pot, nothing added or taken out, through every month of ``ret``: yearly return after tax and worst real fall."""
    n = len(ret.months)
    one = dict(income=np.zeros(1), spending=np.zeros(1), start=np.array([amount]), growth=np.zeros(1), horizon=np.array([n]),
               due=np.zeros(1, int), goal=np.zeros(1), jobless=np.zeros((1, n), bool))
    table = settings().query("emergency == 6").reset_index(drop=True)
    out = live(one, table, ret, np.arange(n)[None])
    cagr = (out["worth"][0] / amount) ** (12 / n) - 1
    return table.assign(cagr=cagr, real_cagr=(1 + cagr) / (1 + INFLATION) - 1, fall=out["fall"][0])


def since(homes: dict, table: pd.DataFrame, ret: Returns) -> dict[str, np.ndarray]:
    """The same households starting together in the first month of ``ret`` and living to its last (the paper twins)."""
    n = len(ret.months)
    now = {**homes, "horizon": np.full(len(homes["income"]), n)}
    path = np.broadcast_to(np.arange(n), (len(homes["income"]), n))
    return live(now, table, ret, path)
