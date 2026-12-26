# InvestBot (Medallion 2.0)

An automated portfolio allocation and rebalancing system for Indian retail investors.
It answers one continuous question: *given the capital available right now, where should it be?*
It covers every NSE-listed company, paper trading only. The data model is asset-class agnostic from day one.

Ankit is the project manager and domain expert. He decides when there are real options.
You are the lead developer. When a design choice is open and the plan doesn't settle it,
write the options in `docs/DECISIONS_PENDING.md` and move to other work. Don't guess on
anything that changes the architecture.

## Source of truth

- `docs/investbot_master_plan_v3.md` is the canonical plan for schema, scoring, the control
  loop, tax handling and backtesting KPIs.
- **This file wins over the plan where they conflict.** The plan predates these decisions:
  - **TA-Lib replaced pandas-ta** (pandas-ta is abandoned and has lookahead bias in DPO and
    Ichimoku). Wherever the plan says pandas-ta, read TA-Lib plus our `_extensions.py`.
    The future ML pipeline also uses TA-Lib features, not pandas-ta.
  - Institutional flow: FII and DII net flow are **always combined, never used alone**.
    The combined signal activates only after 3 consecutive days with z-score > 1.5.
    Bulk/block deals are confirmation-only. Shareholding change is a slow independent signal.
    SEBI LODR shareholding filings lag **21 days**, not 45.
  - A **top-level cross-asset-class allocation layer** sits above the per-asset-class
    control loops. It runs daily or when the regime changes.

## Layout

```
main.py                         CLI: setup | ingest | run | status | gaps | dq | score | evaluate | constituents | coverage | backtest | universe | slow
investbot/nse/                  survivorship-free panel of all NSE companies (python main.py universe)
investbot/slow/                 monthly slow-factor sleeve: features, simulator, study, ML, paper log, Dynora contract
investbot/world/                the same rule on paper in 13 countries (python main.py world), docs/WORLD.md
investbot/config/               settings (.env), tickers, tax regimes
investbot/data/                 SQLAlchemy models, db session, seed, ingestion (yfinance)
investbot/scheduler/            APScheduler jobs
investbot/scoring/technical/    indicators.py (public API), _talib_core.py, _extensions.py
investbot/scoring/fundamental/  stub, returns 100% pass-through for MVP
investbot/scoring/sentiment/    stub (FinBERT later)
investbot/evaluation/           walk-forward forward-return harness (python main.py evaluate)
scripts/smoke_indicators.py     end-to-end indicator smoke test against the real DB
tests/                          pytest, no network or DB needed
docs/                           master plan and decision logs
```

The database is at `~/investbot_data/investbot.db`, outside the repo. Never commit `*.db` or `.env`.
**The GitHub repo is public.** Treat every commit as published.

## Commands (run from repo root with `.venv` active)

```bash
source .venv/bin/activate
python -m pytest -q                  # must pass before every commit
python -m scripts.smoke_indicators   # needs an ingested DB
python main.py status                # DB row counts
python main.py ingest                # incremental ingest, hits yfinance (--full: full history; --members: past index members)
python main.py universe              # rebuild the all-NSE panel (git downloads, human step; --no-fetch is offline)
python main.py slow study            # the pre-registered study, about 3 minutes, read-only on the panel
python main.py slow decide --dry-run # this month's ranking and the data checks; logs nothing
python main.py slow risk             # the 12 risk-rule tests and the settings grid
python main.py slow twins            # 360,000 digital twins under every setting, about 6 minutes
python main.py slow mix              # gold and T-bills beside the books, about 5 minutes
python main.py slow cadence          # weekly against monthly, decision days, gold purchases, borrowing, about 7 minutes
python main.py slow improve          # leaks, number of companies, improvement tests (needs extra/ files)
python main.py slow filings          # collect NSE results filings, about 8 hours, resumable; --status, --figures (a human step)
python main.py world check           # 13 countries: fetch and rank, log nothing (a human step, hits Yahoo)
python main.py slow try              # backtest the settings you have now; keeps count of what was tried
bash tools/start.sh                  # laptop: update, test, build data, start clerk and agents
```

## Build order (Phase 2 and on)

Each step goes in its own module under `investbot/scoring/technical/` with tests:

1. `candle_patterns.py`: TA-Lib CDL* functions, normalised to -1/0/+1 plus a strength score
2. `support_resistance.py`: swing pivots, volume profile (deferred here from indicators), Fibonacci
3. `regime.py`: Hurst exponent, largest Lyapunov exponent, trend/range/chaotic labels with a regime_confidence
4. `multi_timeframe.py`: 15m / 1h / daily alignment
5. `confluence.py`: group-normalised within indicator families (correlation is handled here, not at the indicator layer)
6. `scorer.py`: `score(ticker)` returns technical score, regime confidence and reasons, and owns caching and DB I/O

Then: fundamental scoring, sentiment (FinBERT, `ProsusAI/finbert`, never bag-of-words),
the allocation layer (Black-Litterman ↔ risk parity blended by regime_confidence, PID execution),
tax layer, backtesting, Streamlit dashboard.
Open tasks are tracked in `docs/BACKLOG.md`. If it doesn't exist yet, create it from this list.

## Current priorities (updated 2026-12-25; the planner must follow these)

Ankit decided the direction: **monthly decisions (weekly at most), slow factors, every NSE-listed company, survivorship
bias fixed, a model with indicators as features.** Read `docs/DIRECTION.md` first; it overrides the build order above
and the master plan. The research runs on the panel in `~/investbot_data/nse`, not on the SQLite DB.

1. **Paper log.** The clerk (`tools/paper/monthly.sh`) logs one decision in the first 10 days of each month.
   Agents never write, edit or back-fill `docs/paper/decisions.jsonl`, `docs/paper/world`, `docs/paper/reviews` or `docs/paper/proposals`, and never start work from a proposal.
2. **Pre-register before testing.** New rule, feature set or model: commit `docs/research/PREREG_<name>.md` (universe,
   costs, tax, benchmark, pass rule, number of tests) *before* the code that computes a result. One shot, null results are kept.
   Never edit an existing PREREG file above its last line.
3. **The judge is fixed:** `investbot/slow/portfolio.py` (after slippage, charges and tax) against an index fund. Don't loosen
   it to make something pass. A model replaces the simple rule only by beating it there.
4. **Allowed research now:** the smallest workable capital, a point-in-time fundamentals source. The fall-reducing rules were tested once
   (`docs/research/risk_rules_2026-12.md`, none passes), and so were weekly decisions (`cadence_2026-12.md`): don't retest them on the same history.
   Same for the rules in `improve_2026-12.md`, `world_and_pace_2026-12.md` and `big_money_2026-12.md`. Report any new monthly rule over several decision days, not month-end alone. No third model on
   the same price features: two have failed. A new model needs new information first.
   Settings live in `config/sleeve.yaml` (registered values in `investbot/slow/settings.py`). Agents never edit the yaml:
   only Ankit changes what the paper book runs on.
5. **Parked, don't schedule:** intraday or daily technical scoring, regime labels, multi-timeframe, sentiment, Black-Litterman,
   PID execution, any tuning of TECH_SCORE. Also blocked tasks 080, 090, 100-technical-batch-scoring, 370 and 380.
6. **Fundamentals must be point-in-time**: a filing counts only from its publication date, or period end + 45 days (quarterly) /
   + 60 days (annual), SEBI LODR Reg. 33. Balance-sheet and cash-flow rules follow Ankit's notes. Don't invent them.
7. **Dynora** (the family finance app, in its own repo) is the consumer, kept apart until the strategy has proven itself: no household goals in designs, tests or reports here. Change `investbot/slow/contract.py` only together with
   `docs/DYNORA_CONTRACT.md`, and never put household amounts anywhere in this repo.

## Non-negotiable engineering rules

- **No lookahead bias.** A value at bar *t* may only use data up to *t*. Every new
  indicator, pattern or feature gets a truncation-invariance test (see `tests/test_indicators.py`).
  Ichimoku's Chikou Span stays out.
- **Never call `dropna()` inside compute functions.** Warmup NaNs are kept. Each consumer picks its own cutoff.
- **Compute modules are pure.** They take a DataFrame and return dicts or DataFrames. No DB I/O. Only `scorer.py` touches the DB.
- **Dict-return pattern.** Collect columns in `dict[str, np.ndarray]` and assemble with one `pd.concat`. No repeated single-column assignment.
- **Column names are a contract.** Don't rename existing indicator columns. Downstream code depends on them.
- **Schema-first.** Add complete columns and tables up front even when the logic is stubbed. Exposing them in the UI is a separate decision.
- **Tax is a first-class constraint.** STCG 20%, LTCG 12.5% above ₹1.25L per year, crypto 30% flat with no loss offset.
  The 365-day cliff is modelled. India has no wash-sale rule.
- One correct long-term choice beats optionality. Don't add fallback libraries "just in case".
- Paper trading only. Nothing in this repo places real orders or touches a broker account.

## Working as an autonomous agent

- Work on a branch named `agent/<short-task>`, never directly on `main`. Keep commits small with clear messages.
- Before committing, run `python -m pytest -q`. A red test suite is never committed.
- Don't run `python main.py ingest` or anything else that hammers yfinance in a loop. Use existing DB data or synthetic fixtures.
- Only add dependencies to `requirements.txt` when a module needs them, pinned with a lower bound.
- When you finish a task, update `docs/BACKLOG.md` (mark it done, add follow-ups) and append a
  one-line entry to `docs/CHANGELOG.md`.
- The machine has 8 GB of RAM. Avoid loading all 54 assets' intraday history into memory at once.
