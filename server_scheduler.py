"""Independent server-side end-of-day paper-trading snapshot service.

Run this as a separate long-lived process (or a cron/Task Scheduler job) alongside
Streamlit. It is deliberately independent of browser sessions, so users receive an
official daily P&L row even when nobody has the web page open at market close.

At 15:35 Asia/Kolkata on trading days:
  * confirms that the NSE session has a current daily index bar;
  * values equity positions using the latest daily close from yfinance;
  * values option positions using the latest mark persisted by the app; these are
    labelled stale when they were not observed recently, rather than invented;
  * writes exactly one immutable EOD row per user/day.

For a fully broker-grade options close, configure SERVER_KITE_API_KEY and
SERVER_KITE_ACCESS_TOKEN and extend _server_option_marks() to source the exact
contract close from Kite. The fallback never pretends an unavailable option close
is live.
"""
from __future__ import annotations

import logging
import os
import time
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import yfinance as yf

from config import yf_ticker
from modules import paper_trading as pt

IST = ZoneInfo("Asia/Kolkata")
EOD_HOUR = int(os.getenv("EOD_SNAPSHOT_HOUR", "15"))
EOD_MINUTE = int(os.getenv("EOD_SNAPSHOT_MINUTE", "35"))
POLL_SECONDS = int(os.getenv("EOD_SCHEDULER_POLL_SECONDS", "30"))
MARK_MAX_AGE_MINUTES = int(os.getenv("EOD_OPTION_MARK_MAX_AGE_MINUTES", "45"))

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("eod_scheduler")


def _session_has_closed_today(today) -> bool:
    """Use NIFTY's daily bar as a market-session sanity check.

    This avoids creating fake 'daily' records on weekends and exchange holidays.
    """
    try:
        hist = yf.Ticker("^NSEI").history(period="5d", interval="1d", auto_adjust=False)
        if hist.empty:
            return False
        idx = pd.to_datetime(hist.index)
        if getattr(idx, "tz", None) is not None:
            idx = idx.tz_convert(IST).tz_localize(None)
        return idx.date[-1] == today
    except Exception as exc:  # noqa: BLE001
        log.warning("Could not verify NSE session close: %s", exc)
        return False


def _equity_close(symbol: str) -> float | None:
    try:
        hist = yf.Ticker(yf_ticker(symbol)).history(period="5d", interval="1d", auto_adjust=False)
        if hist.empty:
            return None
        return float(hist["Close"].dropna().iloc[-1])
    except Exception as exc:  # noqa: BLE001
        log.warning("Equity close failed for %s: %s", symbol, exc)
        return None


def _build_server_price_lookup(user_id: str, positions: pd.DataFrame, today) -> tuple[dict, str]:
    lookup = {}
    quality = "live"
    if positions.empty:
        return lookup, quality

    marks = pt.get_latest_position_marks(user_id)
    now = datetime.now(IST)
    for _, pos in positions.iterrows():
        strike = None if pd.isna(pos["strike"]) else float(pos["strike"])
        expiry = None if pd.isna(pos["expiry"]) else str(pos["expiry"])
        key = (pos["symbol"], pos["instrument_type"], strike, expiry)

        if pos["instrument_type"] == "EQ":
            px = _equity_close(str(pos["symbol"]))
            if px is not None and px > 0:
                lookup[key] = px
                continue
            quality = "stale"

        mark = marks.get(key)
        if mark:
            try:
                observed = pd.Timestamp(mark["observed_at"])
                if observed.tzinfo is None:
                    observed = observed.tz_localize(IST)
                else:
                    observed = observed.tz_convert(IST)
                age = now - observed.to_pydatetime()
                if age.total_seconds() <= MARK_MAX_AGE_MINUTES * 60 and observed.date() == today:
                    lookup[key] = float(mark["price"])
                else:
                    # Last observed price is still useful, but explicitly degraded.
                    lookup[key] = float(mark["price"])
                    quality = "stale"
            except Exception:
                lookup[key] = float(mark["price"])
                quality = "stale"
        else:
            quality = "incomplete"

    return lookup, quality


def run_eod_once(now: datetime | None = None) -> int:
    now = now or datetime.now(IST)
    today = now.date()
    if now.weekday() >= 5:
        return 0
    if not _session_has_closed_today(today):
        log.info("No confirmed NSE session close for %s; no EOD rows written.", today)
        return 0

    written = 0
    for user_id in pt.list_user_ids():
        try:
            positions = pt.get_positions(user_id)
            account = pt.get_account(user_id)
            lookup, quality = _build_server_price_lookup(user_id, positions, today)
            summary = pt.portfolio_summary(user_id, lookup)

            # Never silently claim incomplete data is live. If an option has no mark,
            # portfolio_summary falls back to average price; the quality flag exposes that.
            previous = pt.get_daily_pnl_history(user_id, limit=1)
            if not previous.empty:
                prior_value = float(previous.iloc[-1]["close_value"])
            else:
                prior_value = float(account["initial_capital"])
            daily_pnl = float(summary["total_portfolio_value"]) - prior_value
            daily_pct = (daily_pnl / prior_value * 100.0) if prior_value else 0.0

            if pt.record_eod_snapshot(
                user_id, today.isoformat(), summary["total_portfolio_value"], summary["cash_balance"],
                summary["market_value"], daily_pnl, daily_pct, quality, source="server_scheduler",
            ):
                written += 1
                log.info("EOD %s: value=%.2f pnl=%.2f quality=%s", user_id, summary["total_portfolio_value"], daily_pnl, quality)
        except Exception:
            log.exception("EOD snapshot failed for user %s", user_id)
    return written


def _next_run(now: datetime) -> datetime:
    target = now.replace(hour=EOD_HOUR, minute=EOD_MINUTE, second=0, microsecond=0)
    if now >= target:
        target += timedelta(days=1)
    while target.weekday() >= 5:
        target += timedelta(days=1)
    return target


def main() -> None:
    pt.init_db()
    log.info("EOD scheduler started; target=%02d:%02d IST", EOD_HOUR, EOD_MINUTE)
    last_attempted_date = None
    while True:
        now = datetime.now(IST)
        # Catch-up behavior: if the process starts after the scheduled time on a
        # trading day, it runs once immediately, but INSERT OR IGNORE prevents duplicates.
        if now.weekday() < 5 and (now.hour > EOD_HOUR or (now.hour == EOD_HOUR and now.minute >= EOD_MINUTE)):
            if last_attempted_date != now.date():
                run_eod_once(now)
                last_attempted_date = now.date()
            time.sleep(POLL_SECONDS)
            continue
        target = _next_run(now)
        time.sleep(max(1, min(POLL_SECONDS, int((target - now).total_seconds()))))


if __name__ == "__main__":
    main()
