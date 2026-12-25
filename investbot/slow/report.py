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
          hold: list[str], relevance: pd.DataFrame, capacity: float = 0.0) -> str:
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
        _table(results), "Whole shares, dated charges, slippage by liquidity, tax paid each April. The index has no dividends or fund fee. "
        "A few months say nothing about skill.",
        f"## Champion's portfolio after the {x['month_end']} decision", ", ".join(hold),
        f"Room: about Rs {capacity / 1e7:,.0f} crore in total can follow this list before its own orders move the prices.", "### Orders", _table(orders) if len(orders) else
        "None filled yet: they fill at the first open after the decision was logged.",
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
