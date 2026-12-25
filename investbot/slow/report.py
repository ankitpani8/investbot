"""Markdown report of the slow-factor study. Rendering only: no statistic is computed here."""

from __future__ import annotations

import pandas as pd


def _table(d: pd.DataFrame) -> str:
    head = "| " + " | ".join(d.columns) + " |\n|" + "---|" * len(d.columns)
    return head + "\n" + "\n".join("| " + " | ".join(str(x) for x in r) + " |" for r in d.itertuples(index=False))


def pct(x: float, digits: int = 1) -> str:
    return "–" if pd.isna(x) else f"{100 * x:.{digits}f}%"


def render(result: dict, purchasable: list[dict], stress: pd.DataFrame, lag: dict, ml: pd.DataFrame | None,
           check: pd.DataFrame, meta: dict) -> str:
    t, base = result["tests"], result["index"]
    main = pd.DataFrame({
        "universe": t["universe"], "signal": t["strategy"], "after tax": t["cagr_after_tax"].map(pct),
        "2005–15": t["cagr_2005_15"].map(pct), "2016–26": t["cagr_2016_26"].map(pct),
        "before tax": t["cagr_before_tax"].map(pct), "worst fall": t["max_drawdown"].map(lambda x: pct(x, 0)),
        "turnover/yr": t["turnover"].map("{:.1f}×".format), "excess/yr": t["excess_per_year"].map(pct),
        "info ratio": t["info_ratio"].map("{:.2f}".format), "q (BH)": t["q"].map("{:.3f}".format),
        "beats random": t["beats_random"].map(lambda x: pct(x, 0)), "passes": t["passes"].map({True: "yes", False: "no"}),
    })
    rnd = pd.DataFrame([
        {"universe": k, "median": pct(v["cagr"].median()), "95th percentile": pct(v["cagr"].quantile(0.95)),
         "turnover/yr": f"{v['turnover'].median():.1f}×"} for k, v in result["random"].items()])
    buy = pd.DataFrame([
        {"index (price only, no fund fee)": x["strategy"], "from": x["from"], "after tax": pct(x["cagr_after_tax"]),
         "before tax": pct(x["cagr_before_tax"]), "worst fall": pct(x["max_drawdown"], 0),
         "COMBO LIQ, same dates, after tax": pct(x["combo"]), "MOMVOL LIQ": pct(x["momvol"])} for x in purchasable])
    parts = [
        "# Slow factors on every NSE-listed company: results",
        f"Generated {meta['date']} from the all-NSE panel ({meta['companies']:,} companies, "
        f"{meta['first']} to {meta['last']}). Rules: `PREREG_slow_factors.md`, committed first. "
        "Reproduce with `python main.py slow study`.",
        "## Is the data right?",
        _table(check.assign(correlation=check["correlation"].map("{:.2f}".format), ours=check["ours"].map(pct),
                            IIMA=check["IIMA"].map(pct)).rename(columns={"ours": "ours/yr", "IIMA": "IIMA/yr"})),
        "Registered floor for the momentum correlation: 0.80. Weights are traded value, not market cap, so the means differ.",
        "## The ten registered tests",
        f"Index to beat (IIMA survivorship-adjusted market, bought once, taxed at the end): **{pct(base['cagr_after_tax'])}** "
        f"after tax, {pct(base['cagr_2005_15'])} and {pct(base['cagr_2016_26'])} in the halves, worst fall "
        f"{pct(base['max_drawdown'], 0)}. It includes dividends; the strategies do not.",
        _table(main), "Random portfolios under the same rules (after tax):", _table(rnd),
        "## Against indices with funds you can buy", _table(buy),
        "## How often the sleeve disappoints",
        "\n".join(f"- {k}: behind the index in {pct(v['w12'], 0)} of 12-month and {pct(v['w36'], 0)} of 36-month windows; "
                  f"longest time below a previous peak {v['under']} months." for k, v in lag.items()),
        "## Stress (after-tax CAGR; descriptive)",
        _table(stress.map(pct).reset_index().rename(columns={"index": "assumption"})),
    ]
    if ml is not None:
        parts += ["## Machine learning (LightGBM, walk-forward from 2008, no tuning)", _table(ml)]
    return "\n\n".join(parts) + "\n"


def paper(*, date: str, last: str, failures: list[str], log: list[dict], results: pd.DataFrame, orders: pd.DataFrame,
          hold: list[str], relevance: pd.DataFrame, capacity: float = 0.0, lives: pd.DataFrame | None = None) -> str:
    """The monthly paper report (docs/paper/REPORT.md)."""
    x = log[-1] if log else None
    parts = ["# Paper report", f"Written {date}, prices to {last}. Paper only: no order is placed anywhere. Not investment advice.",
             "**Data checks:** " + ("all passed." if not failures else "FAILED. " + "; ".join(failures) + ".")]
    if len({d.get("settings") for d in log}) > 1:
        parts.append("**The settings changed during this record:** months before and after a change are not one strategy.")
    if x is None:
        return "\n\n".join(parts + ["No decision logged yet."]) + "\n"
    parts += [
        f"## Results since the {log[0]['month_end']} month-end ({len(log)} decision{'s' * (len(log) != 1)})",
        _table(results), "Whole shares, dated charges, slippage by liquidity, tax paid each April, T-bill interest on idle cash. The index has no dividends or fund fee. "
        "A few months say nothing about skill.",
        f"## Champion's portfolio after the {x['month_end']} decision", ", ".join(hold),
        f"Room: about Rs {capacity / 1e7:,.0f} crore in total can follow this list before its own orders move the prices.", "### Orders", _table(orders) if len(orders) else
        "None filled yet: they fill at the first open after the decision was logged.",
        *_paper_lives(lives),
        "## What the model leans on now", ", ".join(f"{k} {100 * v:.0f}%" for k, v in x["model_leans_on"].items()),
        "## Which features have ranked next-month returns lately", _table(relevance),
        "Average monthly rank correlation. For reading, not for hand-picking features (PREREG_ml_v2.md).",
    ]
    return "\n\n".join(parts) + "\n"


def _changed(changed: dict) -> str:
    return ("Settings: the registered ones." if not changed else
            "**Settings that differ from the registered ones:** " + ", ".join(f"{k} = {v}" for k, v in changed.items()) + ".")


def risk(tests: pd.DataFrame, grid: pd.DataFrame, index: dict, meta: dict) -> str:
    """docs/research/risk_rules_<month>.md."""
    def verdict(x) -> str:
        if x["idea"] == "(base)":
            return "–"
        if not x["passes"]:
            return "no"
        return "higher return" if x["cagr"] > x["base_cagr"] else "calmer"

    t = pd.DataFrame({
        "base": tests["base"], "rule": tests["idea"], "after tax": tests["cagr"].map(pct), "real": tests["real_cagr"].map(pct),
        "volatility": tests["vol"].map(pct), "Sharpe": tests["sharpe"].map("{:.2f}".format),
        "2005–15": tests["sharpe 2005–15"].map("{:.2f}".format), "2016–26": tests["sharpe 2016–26"].map("{:.2f}".format),
        "Sortino": tests["sortino"].map("{:.2f}".format), "worst fall": tests["worst_fall"].map(lambda x: pct(x, 0)),
        "return / fall": tests["return_per_fall"].map("{:.2f}".format),
        "q (BH)": tests["q"].map(lambda x: "–" if pd.isna(x) else f"{x:.3f}"), "passes": tests.apply(verdict, axis=1),
    })
    g = grid.copy()
    for c in g.columns[1:]:
        g[c] = g[c].map("{:.2f}".format if c.endswith("Sharpe") else (lambda x: pct(x, 0)) if c.endswith("fall") else pct)
    parts = [
        "# Risk rules on the slow-factor sleeve: results",
        f"Generated {meta['date']}, prices to {meta['last']}. Rules: `PREREG_risk_rules.md`, committed first. "
        "Reproduce with `python main.py slow risk`.",
        _changed(meta["changed"]),
        f"All figures are after charges, slippage and capital-gains tax; idle cash earns the T-bill less tax. "
        f"Real = after {pct(meta['inflation'], 0)} inflation. Sharpe is over the T-bill.",
        f"The index fund over the same window: **{pct(index['cagr'])}** after tax, volatility {pct(index['vol'])}, "
        f"Sharpe {index['sharpe']:.2f} (before tax), worst fall {pct(index['worst_fall'], 0)}. It includes dividends; the strategies do not.",
        "## The twelve registered tests", _table(t),
        "## One setting changed at a time (descriptive; nothing is chosen from it)", _table(g),
    ]
    return "\n\n".join(parts) + "\n"


def _setting(x) -> str:
    equity = "index fund only" if x["book"] == "INDEX" else f"{x['share']}% of equity in {x['book']}"
    return f"{x['emergency']} months, {equity}, {x['rebalance']}"


def _lives(rows: list[tuple[str, pd.Series]]) -> str:
    times = "{:.2f}×".format
    return _table(pd.DataFrame([{
        "setting": name, "unlucky tenth": times(x["unlucky"]), "middle": times(x["middle"]), "lucky tenth": times(x["lucky"]),
        "lost buying power": pct(x["lost_money"], 0), "worst fall, middle": pct(x["usual_fall"], 0), "worst fall, 1 in 20": pct(x["fall"], 0),
        "goals met": pct(x["goals_met"]), "ran out of money": pct(x["broke"]), "sold shares when jobless": pct(x["forced"]),
    } for name, x in rows]))


def _paper_lives(lives: pd.DataFrame | None) -> list[str]:
    if lives is None:
        return []
    base = {"risk": "balanced", "emergency": 6, "book": "INDEX", "share": 0, "rebalance": "new money only"}
    rows = [("today's default", _row(lives, base))]
    rows += [(f"{s}% of equity in {b}", _row(lives, base | {"book": b, "share": s})) for b in ("COMBO", "MOMVOL", "MOMTREND") for s in (25, 40, 60)]
    return ["## Digital twins since the first decision (balanced; 360,000 in all)", _lives(rows),
            "No default is changed from this table before 24 months (PREREG_twins.md)."]


def twins(scores: dict, choice: dict, whole: dict, meta: dict) -> str:
    """docs/research/twins_<month>.md. ``scores``: (edge, half) -> table of ``twins.score``."""
    names = {"early": "2005–2015 (chosen on)", "late": "2016–2026 (checked on)"}
    parts = [
        "# Digital twins: which settings hold up for whom",
        f"Generated {meta['date']}, returns to {meta['last']}. Rules: `PREREG_twins.md`, committed first. Reproduce with `python main.py slow twins`.",
        f"{meta['households']:,} invented households x {meta['settings']} settings = {meta['households'] * meta['settings']:,} twins, each living four "
        "stretches of 5 to 11 years: a real one and a resampled one in each half. All of them share one market history, so the number of twins "
        "is not evidence for an edge.",
        "Figures are real final wealth plus what was paid out, per real rupee put in. Taxes and costs are paid. Books keep **half** their lead over the index unless stated.",
        "## What this test can't tell",
        "- **Emergency money.** Hardly any household ran out of money or missed its goal under *any* setting, because in this test everything a household "
        "owns can be sold to help. So it can't judge 3 against 6 or 12 months; it only sees that cash earns less. The rule's pick of 3 months is not evidence. "
        "**Six months stays.**\n"
        "- **The edge.** The three books were found on this same history. Halving their lead is a guess at the honest size, not a measurement.",
        "## One pot of Rs 10 lakh through all of it (2005 to today; nothing added, six months rule not needed)",
        _table(pd.DataFrame([{
            "risk": r, "equity in": "index fund" if b == "INDEX" else f"{s}% {b}", "rebalance": how,
            **{f"{label}": f"{pct(x['cagr'])} / {pct(x['fall'], 0)}" for k, label in ((0.0, "no lead: return / worst real fall"), (0.5, "half the lead"), (1.0, "the full lead"))
               for x in [_row(whole[k], {"risk": r, "book": b, "share": s, "rebalance": how})]},
        } for r in ("balanced", "growth") for b, s in (("INDEX", 0), ("COMBO", 60), ("MOMVOL", 60), ("MOMTREND", 25), ("MOMTREND", 60)) for how in ("new money only", "yearly")])),
        "Returns are nominal, after tax and costs.",
        "## The settings the registered rule picks",
    ]
    for risk, c in choice.items():
        verdict = "**confirmed on the second half**" if c["confirmed"] else "**not confirmed: the present default stays**"
        parts += [f"### {risk.capitalize()}: {_setting(c['pick'])}: {verdict}",
                  f"{c['eligible']} of 60 settings were within the limits on the first half.",
                  _lives([(f"{names[h]}: {who}", c[key]) for h, a, b in (("early", "early", "early_base"), ("late", "late", "late_base"))
                          for who, key in (("chosen", a), ("today's default", b))])]
    pick = choice["balanced"]["pick"]
    parts += ["## What if the books' lead disappears, or lasts in full? (balanced, the chosen setting)", _lives([
        (f"{names[h][:9]}, {label}", _row(scores[k, h], pick)) for h in names for k, label in ((0.0, "no lead"), (0.5, "half"), (1.0, "in full"))])]
    base = {"risk": "balanced", "emergency": 6, "book": "INDEX", "share": 0, "rebalance": "new money only"}
    late = scores[0.5, "late"]
    def change(**kw):
        return _row(late, base | kw)
    one = [("today's default", change())]
    one += [(f"emergency money {m} months", change(emergency=m)) for m in (3, 12)] + [("yearly rebalance", change(rebalance="yearly"))]
    one += [(f"{s}% of equity in {b}", change(book=b, share=s)) for b in ("COMBO", "MOMVOL", "MOMTREND") for s in (25, 40, 60)]
    parts += ["## One setting changed at a time (balanced, 2016–2026)", _lives(one)]
    parts += ["## The same table for 2005–2015, which holds 2008", _lives([(n, _row(scores[0.5, "early"], {k: x[k] for k in base})) for n, x in one])]
    return "\n\n".join(parts) + "\n"


def _row(t: pd.DataFrame, wanted: dict) -> pd.Series:
    for k, v in wanted.items():
        t = t[t[k] == v]
    return t.iloc[0]


def mix(tests: pd.DataFrame, gold: pd.DataFrame, placebo: pd.DataFrame, meta: dict) -> str:
    """docs/research/mix_<month>.md."""
    two, yes = "{:.2f}".format, lambda v: "–" if pd.isna(v) else "yes" if v else "no"
    t = pd.DataFrame({
        "stocks in": tests["book"], "mix (stocks/gold/T-bills)": tests["mix"], "return": tests["cagr"].map(pct), "volatility": tests["vol"].map(pct),
        "worst fall": tests["worst_fall"].map(lambda x: pct(x, 0)), "Sharpe": tests["sharpe all"].map(two),
        "2005–15": tests["sharpe 2005–15"].map(two), "2016–26": tests["sharpe 2016–26"].map(two),
        "Sharpe under stress": tests["stressed"].map(lambda v: "–" if pd.isna(v) else two(v)),
        "1 better in both halves": tests["halves"].map(yes), "2 q": tests["q"].map(lambda v: "–" if pd.isna(v) else f"{v:.3f}"),
        "3 beats the index-fund mix": tests["beats_index_mix"].map(yes), "4 holds under stress": tests["holds_stress"].map(yes),
        "passes": [("**yes**" if ok else "no") if pd.notna(p) else "–" for ok, p in zip(tests["passes"], tests["p"])],
    })
    real, shifted = placebo.iloc[0], placebo.iloc[1:]
    as_good = {k: (shifted[k] >= real[k]).mean() for k in ("sharpe all", "worst_fall", "cagr")}
    return "\n\n".join([
        "# Gold and T-bills beside the stock books",
        f"Generated {meta['date']}, returns to {meta['last']}. Rules: `PREREG_mix.md`, committed first. Reproduce with `python main.py slow mix`.",
        "After costs and tax, the tax on rebalancing included; the tax on selling everything at the end is not. Two of these mixes had been looked at "
        "before the plan was written, so a pass here is weaker evidence than it looks.",
        "## Part A: nine tests", _table(t),
        "Stress = the book keeps half its lead over the index and gold half its lead over the T-bill.",
        "## How much of this is a bet on gold? (added after the results; not part of the registered test)", _table(gold.assign(**{
            "average gold share": gold["average gold share"].map(lambda x: pct(x, 0)), "gold share now": gold["gold share now"].map(lambda x: pct(x, 0))})),
        "RISK splits the money by volatility, and gold is the calmer one, so it holds more gold than shares. Return / Sharpe / worst fall if gold had kept its whole "
        f"lead over T-bills ({pct(meta['gold_lead'])} a year here), half of it, or none. The smaller fall survives in every case; the higher Sharpe needs gold to go on earning.",
        "## Part B: is the move to cash more than luck?",
        f"The real 10-month rule on the momentum book: {pct(real['cagr'])} a year, Sharpe {two(real['sharpe all'])}, worst fall {pct(real['worst_fall'], 0)}. "
        f"The same spells in cash at {len(shifted)} other times: middle result {pct(shifted['cagr'].median())}, Sharpe {two(shifted['sharpe all'].median())}, "
        f"worst fall {pct(shifted['worst_fall'].median(), 0)}.",
        _table(pd.DataFrame([{"measure": label, "wrong timing did at least as well": pct(as_good[k])} for k, label in
                             (("sharpe all", "Sharpe"), ("worst_fall", "worst fall"), ("cagr", "return"))])),
        "This says the signal was well timed on this history. It doesn't say it will be next time: the rule was known before, and 2008 counts for much of it.",
    ]) + "\n"
