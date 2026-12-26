"""
InvestBot — Main entry point.

Usage:
    python main.py setup      # Create tables + seed reference data
    python main.py ingest     # Prices (incremental for assets with history) + financials
    python main.py ingest --full
                              # ...forcing the full-period price download for every active asset
                              # (backfills corporate actions and old bars; history stays insert-only)
    python main.py ingest --members [INDEX] [--full]
                              # Daily prices + corporate actions only, for past members of INDEX
                              # (default NIFTY50): inactive assets in index_membership. No intraday,
                              # no financials, is_active is never changed. Exits 1, no download,
                              # when index_membership is empty or differs from the change list
    python main.py run        # Start scheduler (background jobs)
    python main.py status     # Show database statistics (and whether index_membership is in sync)
    python main.py gaps       # Detect price data gaps
    python main.py dq         # Audit stored price rows (exit 1 if any are bad)
    python main.py dq --purge # ...and delete the bad rows (next ingest re-fetches them)
    python main.py dq --anomalies-csv PATH
                              # ...and write every price anomaly (report-only section, never changes
                              # the exit code, never purged) to PATH
    python main.py score [TICKER] [--timeframe 1d|15m] [--as-of YYYY-MM-DD] [--no-cache]
                              # Technical scores, ranked (one asset in detail with TICKER)
    python main.py coverage [--index NIFTY50] [--csv PATH]
                              # Price coverage of every membership stint and per year (read-only,
                              # local, no network); --csv writes the per-stint frame. Always exits 0
    python main.py constituents
                              # Compare NIFTY50_TICKERS with NSE's ind_nifty50list.csv (read-only);
                              # exit 0 match, 1 mismatch, 2 fetch/parse error
    python main.py evaluate [--horizons 1,5,20] [--start YYYY-MM-DD] [--end YYYY-MM-DD]
                            [--universe index|active] [--allow-stale-membership]
                              # index (default when index_membership has NIFTY50 rows): point-in-time
                              # members, plus the active universe on the same splits for comparison
                              # Walk-forward forward-return evaluation → docs/reports/eval_<date>.md
                              # Exits 1 when index_membership rows differ from the change list
                              # (see `status`); --allow-stale-membership warns and continues
    python main.py backtest --signal COLUMN --freq D|W|M|<n>D [--start YYYY-MM-DD] [--end YYYY-MM-DD]
                            [--universe index|active] [--quantile 0.2] [--capital 500000]
                            [--lower-is-better] [--out PATH]
                              # After-tax backtest of one harness signal (e.g. BASE_MOM_12_1, TECH_SCORE,
                              # SIG_*) vs the equal-weight universe and vs the same run with tax=False;
                              # markdown report to PATH or stdout. Read-only, no network. Exits 1 when
                              # index_membership differs from the change list (see `status`)
    python main.py universe [--no-fetch]
                              # Build the survivorship-free panel of all NSE companies since 1994 in
                              # ~/investbot_data/nse (git downloads, about 3 GB the first time)
    python main.py slow study | decide | paper | risk | try | dynora
                              # Monthly slow-factor sleeve on that panel: the pre-registered study, this
                              # month's paper decision, paper results, the row for Dynora. Paper only
"""
import math
import sys
import logging
import signal
from datetime import datetime

from investbot.config.settings import LOG_LEVEL
from investbot.data.db import init_db, SessionLocal
from investbot.data.index_membership import INDEXES, membership_summary
from investbot.data.membership_coverage import (
    coverage_by_year, format_coverage, load_bar_dates, load_stints, session_calendar, stint_coverage,
)
from investbot.data.membership_check import (
    check_membership_sync, format_sync, require_membership_sync,
)
from investbot.data.seed import run_seed
from investbot.data.models import (
    AssetClass, Exchange, Asset, PriceDaily, PriceIntraday,
    Financial, FinancialDataAvailability,
)

# ── Logging setup ─────────────────────────────────────────
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL, logging.INFO),
    format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("investbot")


def cmd_setup():
    """Create all database tables and seed reference data."""
    logger.info("Creating database tables...")
    init_db()
    logger.info("All tables created.")

    logger.info("Seeding reference data...")
    session = SessionLocal()
    try:
        run_seed(session)
    finally:
        session.close()
    logger.info("Setup complete.")


def _ingest_args(argv: list[str]):
    import argparse

    parser = argparse.ArgumentParser(prog="main.py ingest", description="Price and financials ingestion")
    parser.add_argument("--full", action="store_true",
                        help="force the full-period price download instead of the incremental overlap")
    parser.add_argument("--members", nargs="?", const="NIFTY50", default=None, metavar="INDEX",
                        help="only daily prices and corporate actions for past members of INDEX "
                             "(default NIFTY50); no intraday, no financials, is_active unchanged")
    return parser.parse_args(argv)


def cmd_ingest(argv: list[str] | None = None):
    """Ingest prices + financials for the active stocks; `--members` ingests past index members' daily prices."""
    from investbot.data.ingestion.prices import ingest_all_prices, member_assets
    from investbot.data.ingestion.financials import ingest_all_financials

    args = _ingest_args(argv or [])
    members = args.members is not None

    session = SessionLocal()
    try:
        logger.info("=" * 60)
        title = f"MEMBER PRICE INGESTION ({args.members})" if members else "DATA INGESTION"
        logger.info(f"STARTING {title}" + (" [FULL]" if args.full else ""))
        logger.info("=" * 60)

        start = datetime.now()

        if members:
            sync = check_membership_sync(session, args.members)
            if not sync.in_sync:
                print("\n".join(format_sync(sync)))
                print("Not downloading: past members come from index_membership, which is stale.")
                sys.exit(1)
            assets = member_assets(session, args.members)
            logger.info(f"{len(assets)} inactive {args.members} member(s) to ingest "
                        f"(daily prices and corporate actions only)")
            price_stats = ingest_all_prices(
                session, asset_type="stock", full=args.full, assets=assets, intervals=("daily",))
            fin_stats = None
        else:
            logger.info("\n--- Phase 1/2: Price Data ---")
            price_stats = ingest_all_prices(session, asset_type="stock", full=args.full)

            logger.info("\n--- Phase 2/2: Financial Statements ---")
            fin_stats = ingest_all_financials(session, asset_type="stock")

        elapsed = (datetime.now() - start).total_seconds()
        logger.info("=" * 60)
        logger.info(f"INGESTION COMPLETE in {elapsed:.0f}s")
        for label, key in (("Daily prices:   ", "daily"), ("Intraday prices:", "intraday")):
            if members and key == "intraday":
                continue
            logger.info(
                f"  {label} inserted {price_stats[key + '_inserted']}, "
                f"updated {price_stats[key + '_updated']}, "
                f"rejected {price_stats[key + '_rejected']}"
            )
        logger.info(
            f"  Corporate actions: inserted {price_stats['actions_inserted']}, "
            f"updated {price_stats['actions_updated']}"
        )
        logger.info(
            f"  Price downloads: {price_stats['full_downloads']} full, "
            f"{price_stats['incremental_downloads']} incremental"
        )
        if fin_stats is not None:
            logger.info(f"  Annual financials:    {fin_stats['annual']} records")
            logger.info(f"  Quarterly financials: {fin_stats['quarterly']} records")
        no_data = price_stats.get("no_data") or []
        if no_data:
            logger.warning(
                f"  No price data for {len(no_data)} ticker(s): {', '.join(no_data)}. The Yahoo symbol "
                f"may be renamed or delisted (e.g. HDFC merged Jul 2023, INFRATEL is now INDUSTOWER); "
                f"check each symbol by hand."
            )
        errors = price_stats['errors'] + (fin_stats['errors'] if fin_stats else [])
        if errors:
            logger.warning(f"  Errors: {errors}")
        logger.info("=" * 60)
    finally:
        session.close()


def cmd_run():
    """Start the scheduler for continuous data refresh."""
    from investbot.scheduler.jobs import create_scheduler

    scheduler = create_scheduler()
    scheduler.start()
    logger.info("Scheduler started. Press Ctrl+C to stop.")

    # Print upcoming jobs
    for job in scheduler.get_jobs():
        logger.info(f"  Job: {job.name} | Next run: {job.next_run_time}")

    # Keep main thread alive, handle graceful shutdown
    def shutdown(signum, frame):
        logger.info("Shutting down scheduler...")
        scheduler.shutdown(wait=False)
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)
    signal.signal(signal.SIGTERM, shutdown)

    try:
        while True:
            import time
            time.sleep(60)
    except (KeyboardInterrupt, SystemExit):
        scheduler.shutdown(wait=False)
        logger.info("Scheduler stopped.")


def _coverage_inputs(session, index_code: str = "NIFTY50"):
    """Stints, stored bar dates and the session calendar for the coverage report (read-only)."""
    stints = load_stints(session, index_code)
    bar_dates = load_bar_dates(session)
    return stints, bar_dates, session_calendar(bar_dates)


def cmd_status():
    """Print database statistics."""
    session = SessionLocal()
    try:
        n_classes = session.query(AssetClass).count()
        n_exchanges = session.query(Exchange).count()
        n_assets = session.query(Asset).count()
        n_active = session.query(Asset).filter_by(is_active=True).count()
        n_daily = session.query(PriceDaily).count()
        n_intraday = session.query(PriceIntraday).count()
        n_financials = session.query(Financial).count()
        n_availability = session.query(FinancialDataAvailability).count()

        print("\n" + "=" * 50)
        print("  InvestBot — Database Status")
        print("=" * 50)
        print(f"  Asset classes:       {n_classes}")
        print(f"  Exchanges:           {n_exchanges}")
        print(f"  Assets (total):      {n_assets}")
        print(f"  Assets (active):     {n_active}")
        print(f"  Daily price rows:    {n_daily:,}")
        print(f"  Intraday price rows: {n_intraday:,}")
        print(f"  Financial records:   {n_financials}")
        print(f"  Data availability:   {n_availability}")
        ms = membership_summary(session)
        print(f"  Index membership:    {ms['rows']} rows, {ms['members_without_prices']} members without prices")
        sync = check_membership_sync(session)
        print(f"  in sync with nifty50_changes.csv: {'yes' if sync.in_sync else 'no'}")
        if not sync.in_sync:
            print("\n".join(format_sync(sync)))
        stints, bar_dates, calendar = _coverage_inputs(session)
        if len(stints):
            cov = stint_coverage(stints, bar_dates, calendar)
            print(f"  Stints not fully priced: {int((cov['status'] != 'ok').sum())} of {len(cov)} "
                  f"(python main.py coverage)")
        print("=" * 50 + "\n")

        # Show per-asset breakdown for first 5
        assets = session.query(Asset).filter_by(is_active=True, asset_type="stock").limit(5).all()
        if assets:
            print("  Sample asset data coverage:")
            for a in assets:
                daily_count = session.query(PriceDaily).filter_by(asset_id=a.id).count()
                intra_count = session.query(PriceIntraday).filter_by(asset_id=a.id).count()
                fin_count = session.query(Financial).filter_by(asset_id=a.id).count()
                print(f"    {a.ticker:<20s}  daily={daily_count:<6}  intraday={intra_count:<6}  financials={fin_count}")
            print()
    finally:
        session.close()


def cmd_coverage(argv: list[str] | None = None):
    """Price coverage per membership stint and per year. Read-only, local, always exits 0."""
    import argparse

    parser = argparse.ArgumentParser(prog="main.py coverage",
                                     description="Price coverage of index membership stints")
    parser.add_argument("--index", default="NIFTY50", help="index code (default NIFTY50)")
    parser.add_argument("--csv", default=None, metavar="PATH", help="write the per-stint frame to PATH")
    args = parser.parse_args(argv or [])

    session = SessionLocal()
    try:
        if args.index in INDEXES:
            sync = check_membership_sync(session, args.index)
            if not sync.in_sync:
                print("\nWARNING: index_membership is stale; coverage below is for the stored table.")
                print("\n".join(format_sync(sync)))
        stints, bar_dates, calendar = _coverage_inputs(session, args.index)
        cov = stint_coverage(stints, bar_dates, calendar)
        years = coverage_by_year(stints, bar_dates, calendar)
        print("\n" + "\n".join(format_coverage(cov, years)) + "\n")
        if args.csv:
            cov.to_csv(args.csv, index=False)
            print(f"  Per-stint coverage written to {args.csv}\n")
    finally:
        session.close()


def cmd_gaps():
    """Detect and report price data gaps."""
    from investbot.data.ingestion.prices import detect_gaps

    session = SessionLocal()
    try:
        assets = session.query(Asset).filter_by(is_active=True, asset_type="stock").all()
        any_gaps = False
        for asset in assets:
            gaps = detect_gaps(session, asset)
            if gaps:
                any_gaps = True
                print(f"\n  {asset.ticker} — {len(gaps)} gap(s):")
                for start, end, bdays in gaps:
                    print(f"    {start} → {end} ({bdays} business days)")
        if not any_gaps:
            print("\n  No significant gaps detected in any asset.\n")
    finally:
        session.close()


def _print_price_anomalies(session, csv_path: str | None) -> None:
    """The `dq` section "Price anomalies (report-only)". Never changes the exit code, never purges."""
    import pandas as pd
    from investbot.data.price_anomalies import (
        ANOMALY_KINDS, MARKET_MOVE_ABS_LOG_RET, MARKET_WIDE_MIN_SHARE,
        audit_price_anomalies, largest_anomalies, summarise_anomalies,
    )

    anomalies = audit_price_anomalies(session)
    print("  Price anomalies (report-only): nothing is purged or masked; `spike_reversal` uses the next bar,")
    print("  so this is offline inspection, not a feature or a backtest mask.")
    if not anomalies:
        print("    none found.\n")
    else:
        summary = summarise_anomalies(anomalies)
        counts = ", ".join(f"{k} {int(summary.loc['total', k])} ({int(summary.loc['tickers', k])} tickers)"
                           for k in ANOMALY_KINDS)
        print(f"\n  {len(anomalies)} anomaly(ies): {counts}")
        returns = [a for a in anomalies if a.kind in ("spike_reversal", "extreme_move")]
        print(f"  {sum(a.market_wide for a in returns)} of {len(returns)} return anomalies are market-wide "
              f"(>={MARKET_WIDE_MIN_SHARE:.0%} of other priced tickers moved >={MARKET_MOVE_ABS_LOG_RET:.0%} "
              "the same way that day)")
        print("\n  By year of the first bar (last rows: total, distinct tickers):")
        print("\n".join("    " + line for line in summary.to_string().splitlines()))
        top = largest_anomalies(anomalies, 30)
        print(f"\n  Largest {len(top)} (returns by |log return|, then stale runs by length):")
        for a in top:
            span = f"{a.start}" if a.start == a.end else f"{a.start} → {a.end}"
            what = f"close {a.value:g}" if a.kind == "stale_run" else f"log ret {a.value:+.3f}"
            mkt = "-" if a.kind == "stale_run" or math.isnan(a.market_share) else (
                f"{'mkt' if a.market_wide else 'own'} {a.market_share:.0%}")
            print(f"    {a.ticker:<16s} {a.kind:<15s} {span:<25s} {a.sessions:>3} bar(s)  {what:<16s} {mkt}")
        print()
    if csv_path:
        pd.DataFrame(
            [(a.ticker, a.kind, a.start, a.end, a.sessions, a.value, a.market_share, a.market_wide)
             for a in anomalies],
            columns=["ticker", "kind", "start", "end", "sessions", "value", "market_share", "market_wide"],
        ).to_csv(csv_path, index=False)
        print(f"  Price anomalies written to {csv_path}\n")


def cmd_dq():
    """Audit stored price rows against the ingestion rules (optionally delete the bad ones) and check splits."""
    from collections import Counter, defaultdict
    from investbot.data.models import Base
    from investbot.data.quality import audit_prices, audit_splits, purge_bad_rows

    import argparse
    parser = argparse.ArgumentParser(prog="main.py dq", add_help=False)
    parser.add_argument("--purge", action="store_true")
    parser.add_argument("--anomalies-csv", default=None, metavar="PATH")
    args, _ = parser.parse_known_args(sys.argv[2:])
    purge = args.purge
    session = SessionLocal()
    try:
        Base.metadata.create_all(session.get_bind())   # corporate_actions may be missing on an existing DB
        bad = audit_prices(session)
        split_issues = audit_splits(session)
        failed = False

        if not bad:
            print("\n  Data quality OK: no bad price rows.")
        else:
            by_key = defaultdict(list)
            for b in bad:
                by_key[(b.table, b.ticker)].append(b)

            print(f"\n  {len(bad)} bad price row(s) in {len(by_key)} (table, asset) group(s):")
            for (table, ticker), rows in sorted(by_key.items()):
                reasons = dict(Counter(r.reason for r in rows))
                first, last = rows[0].when, rows[-1].when
                print(f"    {table:<15s} {ticker:<16s} {len(rows):>3}  {reasons}  {first} → {last}")

            print("\n  By table and reason:")
            for (table, reason), n in sorted(Counter((b.table, b.reason) for b in bad).items()):
                dates = sorted({str(b.when) for b in bad if b.table == table and b.reason == reason})
                shown = ", ".join(dates[:8]) + (f" (+{len(dates) - 8} more)" if len(dates) > 8 else "")
                print(f"    {table:<15s} {reason:<20s} {n:>4} row(s) on {len(dates)} date(s): {shown}")

            if purge:
                deleted = purge_bad_rows(session, bad)
                print(f"\n  Purged {deleted} row(s). Run `python main.py ingest` to re-fetch them.")
            else:
                print("\n  Re-run with --purge to delete these rows.")
                failed = True

        if not split_issues:
            print("\n  Split check OK: no unadjusted splits.\n")
        else:
            print(f"\n  {len(split_issues)} unadjusted split(s): history before the ex-date is not re-adjusted:")
            for i in split_issues:
                print(f"    {i.ticker:<16s} ex {i.ex_date}  factor {i.factor:g}  prev close / ex open = {i.observed_ratio:.3f}")
            print("\n  --purge does not touch these. Re-adjusting history is a human decision.\n")
            failed = True

        _print_price_anomalies(session, args.anomalies_csv)     # report-only: never sets `failed`

        if failed:
            sys.exit(1)
    finally:
        session.close()


def cmd_score():
    """Score one asset (detail) or every active stock (ranked table) and persist the results."""
    import pandas as pd
    from investbot.scoring.technical.scorer import score, score_universe

    args = sys.argv[2:]
    opts = {"--timeframe": "1d", "--as-of": None}
    positional = []
    i = 0
    while i < len(args):
        if args[i] in opts and i + 1 < len(args):
            opts[args[i]] = args[i + 1]
            i += 2
        elif args[i] == "--no-cache":
            opts["--no-cache"] = True
            i += 1
        else:
            positional.append(args[i])
            i += 1
    timeframe = opts["--timeframe"]
    as_of = datetime.strptime(opts["--as-of"], "%Y-%m-%d").date() if opts["--as-of"] else None
    use_cache = not opts.get("--no-cache", False)

    init_db()   # creates technical_scores on an existing DB
    logging.getLogger("investbot.scoring").setLevel(logging.WARNING)
    session = SessionLocal()
    try:
        if positional:
            ticker = positional[0]
            if session.query(Asset).filter_by(ticker=ticker).first() is None and "." not in ticker:
                ticker += ".NS"
            s = score(ticker, timeframe, as_of, session=session, use_cache=use_cache)
            print(f"\n  {s.ticker} [{s.timeframe}] bar {s.as_of}  status={s.status}"
                  f"{'  (cached)' if s.cached else ''}{'  STALE' if s.is_stale else ''}")
            if s.message:
                print(f"  {s.message}")
            print(f"  TECH_SCORE {s.tech_score:+.3f}   regime {s.regime} "
                  f"(confidence {s.regime_confidence:.2f})")
            print(f"  bars {s.bars_available}  warmup ok {s.warmup_satisfied}  "
                  f"staleness {s.staleness_days} business day(s)")
            print("  families: " + "  ".join(f"{k} {v:+.2f}" for k, v in s.family_scores.items()))
            for r in s.reasons:
                print(f"    - {r}")
            print()
            return

        df = score_universe("stock", timeframe, as_of, session=session, use_cache=use_cache)
        cols = ["rank", "ticker", "as_of", "tech_score", "score_trend", "score_momentum",
                "score_volume", "score_sr", "score_mtf", "regime", "regime_confidence",
                "status", "is_stale", "cached", "top_reason"]
        out = df[cols].copy()
        width = 10 if timeframe == "1d" else 16
        out["as_of"] = out["as_of"].map(lambda t: "" if t is None or pd.isna(t) else str(t)[:width])
        with pd.option_context("display.width", 250, "display.max_rows", None,
                               "display.max_colwidth", 60, "display.float_format", "{:+.3f}".format):
            print(out.to_string(index=False))
        n_ok = int((df["status"] == "ok").sum())
        print(f"\n  {n_ok}/{len(df)} scored, {int(df['cached'].sum())} from cache, "
              f"{int(df['is_stale'].sum())} stale.\n")
    finally:
        session.close()


def cmd_evaluate():
    """Walk-forward forward-return evaluation of every technical signal and the baselines."""
    from investbot.evaluation.evaluate import headline
    from investbot.evaluation.report import dividend_warning, run_evaluation, universe_note

    index_code = "NIFTY50"
    args = sys.argv[2:]
    opts = {"--horizons": "1,5,20", "--start": None, "--end": None, "--universe": None}
    allow_stale = False
    i = 0
    while i < len(args):
        if args[i] == "--allow-stale-membership":
            allow_stale = True
            i += 1
        elif args[i] in opts and i + 1 < len(args):
            opts[args[i]] = args[i + 1]
            i += 2
        else:
            print(f"unknown argument {args[i]!r}\n{__doc__}")
            sys.exit(1)
    horizons = tuple(int(h) for h in opts["--horizons"].split(",") if h.strip())
    start = datetime.strptime(opts["--start"], "%Y-%m-%d").date() if opts["--start"] else None
    end = datetime.strptime(opts["--end"], "%Y-%m-%d").date() if opts["--end"] else None
    universe = opts["--universe"]
    if universe not in (None, "index", "active"):
        print(f"--universe must be index or active, not {universe!r}")
        sys.exit(1)

    logging.getLogger("investbot.scoring").setLevel(logging.WARNING)
    session = SessionLocal()
    try:
        has_members = require_membership_sync(
            session, index_code, allow_stale=allow_stale, what="evaluate") is not None
        if universe is None:
            universe = "index" if has_members else "active"
            if not has_members:
                print(f"\n  WARNING: index_membership has no {index_code} rows (run "
                      "`python main.py setup`); evaluating today's active stocks instead, "
                      "with survivorship bias.\n")
        elif universe == "index" and not has_members:
            print(f"index_membership has no {index_code} rows; run `python main.py setup` first")
            sys.exit(1)
        logger.info("Evaluating horizons %s, universe %s (one asset at a time)...",
                    horizons, universe)
        report, csv, table, info = run_evaluation(horizons, start, end, session=session,
                                                  universe=universe, index_code=index_code)
    finally:
        session.close()
    n_prom = int(headline(table)["promising"].sum())
    print(f"\n  {universe_note(info).replace('**', '')}\n")
    if dividend_warning(info):
        print(f"  {dividend_warning(info).replace('**', '')}\n")
    print(f"  Report:  {report}")
    print(f"  Metrics: {csv}")
    print(f"  Promising signal × horizon tests: {n_prom}\n")


UPKEEP_REMINDER = (
    "To apply a change: append the rows to investbot/config/index_history/nifty50_changes.csv "
    "(with the NSE press-release source), update NIFTY50_TICKERS in investbot/config/tickers.py, "
    "and bump CURRENT_AS_OF in investbot/data/index_membership.py."
)


def cmd_constituents(fetcher=None):
    """Compare NIFTY50_TICKERS with NSE's current list. Read-only. Exit 0 match, 1 mismatch, 2 error."""
    from investbot.data.constituents_check import (
        ConstituentFetchError, ConstituentParseError, NIFTY50_LIST_URL, check_nifty50,
    )
    from investbot.data.index_membership import current_tickers

    try:
        diff = check_nifty50(fetcher=fetcher)
    except (ConstituentFetchError, ConstituentParseError) as e:
        print(f"\n  Constituent check failed ({type(e).__name__}): {e}\n")
        sys.exit(2)

    ours = len(current_tickers())
    print(f"\n  Source:        {NIFTY50_LIST_URL}")
    print(f"  NSE count:     {ours + len(diff.added) - len(diff.removed)}")
    print(f"  Our count:     {ours}")
    print(f"  added   (in NSE, not in NIFTY50_TICKERS): {', '.join(diff.added) or '-'}")
    print(f"  removed (in NIFTY50_TICKERS, not in NSE): {', '.join(diff.removed) or '-'}")
    if diff.members_disagree:
        print(f"  index_membership chain disagrees with NIFTY50_TICKERS on: "
              f"{', '.join(diff.members_disagree)}")
    if diff.matches and not diff.members_disagree:
        print("\n  OK: NIFTY50_TICKERS matches NSE's list.\n")
        return
    print(f"\n  MISMATCH. {UPKEEP_REMINDER}\n")
    sys.exit(1)


def cmd_backtest(argv: list[str] | None = None):
    """After-tax backtest of one harness signal vs the equal-weight universe. Read-only."""
    import argparse

    parser = argparse.ArgumentParser(
        prog="main.py backtest",
        description="After-tax backtest of one harness signal at one rebalance frequency, "
                    "next to the equal-weight universe and the same strategy with tax=False")
    parser.add_argument("--signal", required=True,
                        help="harness column: SIG_*, TECH_SCORE, TECH_SCORE_<FAMILY>, BASE_*")
    parser.add_argument("--freq", required=True, help="rebalance frequency: D, W, M or <n>D")
    parser.add_argument("--start", default=None, metavar="YYYY-MM-DD")
    parser.add_argument("--end", default=None, metavar="YYYY-MM-DD")
    parser.add_argument("--universe", choices=("index", "active"), default="index")
    parser.add_argument("--quantile", type=float, default=None,
                        help="share of eligible names held (default 0.2)")
    parser.add_argument("--capital", type=float, default=500_000.0, help="initial capital in rupees")
    parser.add_argument("--lower-is-better", action="store_true",
                        help="hold the lowest signal values instead of the highest")
    parser.add_argument("--out", default=None, metavar="PATH",
                        help="write the markdown report to PATH instead of stdout")
    args = parser.parse_args(argv or [])

    from investbot.backtest.runner import render_report, run_backtest
    from investbot.backtest.strategies import DEFAULT_QUANTILE

    def _date(text):
        return datetime.strptime(text, "%Y-%m-%d").date() if text else None

    try:
        start, end = _date(args.start), _date(args.end)
    except ValueError as e:
        parser.error(str(e))
    logging.getLogger("investbot.scoring").setLevel(logging.WARNING)
    session = SessionLocal()
    try:
        run = run_backtest(
            session, signal=args.signal, freq=args.freq, start=start, end=end,
            universe=args.universe,
            quantile=DEFAULT_QUANTILE if args.quantile is None else args.quantile,
            initial_capital=args.capital, higher_is_better=not args.lower_is_better)
    except ValueError as e:
        print(f"backtest: {e}", file=sys.stderr)
        sys.exit(1)
    finally:
        session.close()
    report = render_report(run)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(report)
        print(f"  Report written to {args.out}")
    else:
        print(report)


# ── CLI dispatch ──────────────────────────────────────────
COMMANDS = {
    "setup": cmd_setup,
    "ingest": cmd_ingest,
    "run": cmd_run,
    "status": cmd_status,
    "gaps": cmd_gaps,
    "dq": cmd_dq,
    "score": cmd_score,
    "evaluate": cmd_evaluate,
    "constituents": cmd_constituents,
    "coverage": cmd_coverage,
    "backtest": cmd_backtest,
}

if __name__ == "__main__":
    if len(sys.argv) < 2 or sys.argv[1] not in (*COMMANDS, "universe", "slow", "world"):
        print(__doc__)
        sys.exit(1)

    if sys.argv[1] in ("universe", "slow"):
        from investbot.slow import cli

        (cli.cmd_universe if sys.argv[1] == "universe" else cli.cmd_slow)(sys.argv[2:])
    elif sys.argv[1] == "world":
        from investbot.world.cli import cmd_world

        cmd_world(sys.argv[2:])
    elif sys.argv[1] == "ingest":
        cmd_ingest(sys.argv[2:])
    elif sys.argv[1] == "coverage":
        cmd_coverage(sys.argv[2:])
    elif sys.argv[1] == "backtest":
        cmd_backtest(sys.argv[2:])
    else:
        COMMANDS[sys.argv[1]]()
