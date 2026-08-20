"""
modules/earnings_straddle_screener.py
=======================================
Screens the F&O universe for stocks reporting results/concall exactly 1
trading day away, and for each one compares:

    Expected Move  = (ATM Call LTP + ATM Put LTP) / Spot x 100
                      -- what the OPTIONS MARKET is currently pricing in
                      for the move around results, via the classic
                      "ATM straddle = market's expected move" approximation.

    Historical Move = average absolute close-to-close price reaction
                       around the last few actually-reported earnings
                       dates for that stock -- what has ACTUALLY happened
                       historically.

If Expected Move is already >= Historical Move (with a margin), the
options market has already priced in at least a typical reaction --
buying a straddle here is a worse bet (you're overpaying for realized
vol you're unlikely to get). If Expected Move is meaningfully BELOW the
historical average, that's the "not yet fully reflected in price" setup
this screener flags as a candidate.

This is a transparent, well-established quantitative comparison (this is
literally the standard pre-earnings IV-vs-realized-vol check professional
options desks run), not a trained black-box ML classifier -- deliberately
so: it's interpretable, and doesn't need a labeled training set this app
doesn't have. modules/ai_model.py's RandomForest remains available
separately for the general technical/momentum screening use case.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import streamlit as st

from config import SETTINGS, FNO_STOCKS, yf_ticker
from modules import data_fetcher as df_fetch
from modules import options_chain as oc

logger = logging.getLogger("earnings_straddle_screener")

# How far below the historical average move the current IV-implied move
# needs to be to count as "not yet fully reflected" (a candidate), vs.
# "fair/overpriced" (skip). E.g. 0.85 = expected move must be at most 85%
# of the historical average to flag as a candidate.
UNDERPRICED_THRESHOLD = 0.85
# Above this ratio (expected / historical), flag as clearly overpriced/skip.
OVERPRICED_THRESHOLD = 1.15


@st.cache_data(ttl=3600, show_spinner=False)
def _historical_earnings_moves(symbol: str, n_events: int = 6) -> list:
    """
    Absolute % close-to-close price moves around the last `n_events`
    actually-reported earnings dates for `symbol` (yfinance 'Reported EPS'
    populated = confirmed already reported, not just estimated). Uses the
    close on the trading day immediately before the report vs. the close
    2 trading days after, to capture the market's full reaction whether
    the company reports before, during, or after market hours. Returns an
    empty list if there isn't enough history to compute anything (new
    listing, thinly covered stock, etc) -- callers must treat that as
    "no historical baseline available", not a green light.
    """
    try:
        import yfinance as yf
        ticker = yf.Ticker(yf_ticker(symbol))
        dates_df = ticker.get_earnings_dates(limit=20)
        if dates_df is None or dates_df.empty:
            return []
        dates_df = dates_df.copy()
        dates_df.index = [pd.Timestamp(d).tz_localize(None) for d in dates_df.index]
        now = pd.Timestamp.now()
        reported = dates_df[(dates_df.index <= now) & dates_df.get("Reported EPS", pd.Series(dtype=float)).notna()]
        if reported.empty:
            return []
        reported = reported.sort_index(ascending=False).head(n_events)

        hist = yf.Ticker(yf_ticker(symbol)).history(period="2y", interval="1d", auto_adjust=False)
        if hist.empty:
            return []
        hist.index = hist.index.tz_localize(None) if hist.index.tz is not None else hist.index

        moves = []
        for report_date in reported.index:
            before = hist[hist.index < report_date.normalize()]
            after = hist[hist.index >= report_date.normalize() + pd.Timedelta(days=1)]
            if before.empty or after.empty:
                continue
            close_before = float(before.iloc[-1]["Close"])
            close_after = float(after.iloc[0]["Close"])
            if close_before > 0:
                moves.append(abs((close_after - close_before) / close_before * 100))
        return moves
    except Exception as e:  # noqa: BLE001 -- any data-source hiccup just means "no baseline", not a crash
        logger.info(f"Historical earnings-move fetch failed for {symbol}: {e}")
        return []


def _atm_straddle_expected_move(symbol: str, use_kite: bool) -> dict | None:
    """
    Fetches the nearest option-chain expiry for `symbol` and computes the
    ATM straddle's implied expected move %. Returns None if options aren't
    available for this symbol right now (no live Kite F&O session,
    illiquid chain, etc) -- the screener excludes such symbols rather than
    guessing.
    """
    if not oc.is_options_available():
        return None
    expiries = oc.get_available_expiries(symbol)
    if not expiries:
        return None
    nearest_expiry = expiries[0]
    chain_df = oc.get_option_chain(symbol, nearest_expiry, use_kite)
    if chain_df.empty:
        return None

    spot_quote = df_fetch.get_live_quote(symbol, use_kite)
    spot = spot_quote.get("cmp")
    if not spot or spot <= 0:
        return None

    atm_idx = (chain_df["strike"] - spot).abs().idxmin()
    atm_row = chain_df.loc[[atm_idx]]
    if atm_row.empty:
        return None
    ce_ltp = atm_row.iloc[0].get("CE_ltp")
    pe_ltp = atm_row.iloc[0].get("PE_ltp")
    if ce_ltp is None or pe_ltp is None or pd.isna(ce_ltp) or pd.isna(pe_ltp):
        return None

    expected_move_pct = (float(ce_ltp) + float(pe_ltp)) / spot * 100
    return {
        "spot": spot, "expiry": nearest_expiry, "atm_strike": float(atm_row.iloc[0]["strike"]),
        "ce_ltp": float(ce_ltp), "pe_ltp": float(pe_ltp), "expected_move_pct": expected_move_pct,
    }


def screen_earnings_straddle_candidates(use_kite: bool, min_days_ahead: int = 1, max_days_ahead: int = 3,
                                         progress_callback=None) -> pd.DataFrame:
    """
    Scans the full F&O universe for stocks whose next earnings/results
    date falls within [min_days_ahead, max_days_ahead] calendar days from
    now (inclusive on both ends -- e.g. the default 1-3 catches results
    tomorrow, the day after, or in 3 days), computes each one's
    options-implied expected move vs. its historical average earnings-day
    move, and classifies each as:
        "Not Yet Reflected"  -- expected move < historical average x UNDERPRICED_THRESHOLD
        "Fairly Priced"      -- in between
        "Already Reflected"  -- expected move > historical average x OVERPRICED_THRESHOLD
    Only symbols with BOTH a live options chain AND at least 2 historical
    earnings-move data points are included -- everything else is silently
    excluded rather than shown with a guessed/incomplete verdict.

    `progress_callback(done: int, total: int, symbol: str)`, if given, is
    called after each symbol is checked -- this scans the whole ~180-stock
    F&O universe with live network calls per symbol, so a UI caller should
    use this to show a progress bar rather than leave the page looking
    frozen for the ~1-2 minutes a full scan can take.
    """
    import yfinance as yf

    today = datetime.now().date()
    window_start = today + timedelta(days=min_days_ahead)
    window_end = today + timedelta(days=max_days_ahead)
    candidates = []
    symbols = list(FNO_STOCKS)

    for i, symbol in enumerate(symbols):
        if progress_callback is not None:
            progress_callback(i, len(symbols), symbol)
        try:
            ticker = yf.Ticker(yf_ticker(symbol))
            dates_df = ticker.get_earnings_dates(limit=6)
        except Exception:  # noqa: BLE001
            continue
        if dates_df is None or dates_df.empty:
            continue
        dates_df = dates_df.copy()
        dates_df.index = [pd.Timestamp(d).tz_localize(None) for d in dates_df.index]
        upcoming = dates_df[[window_start <= d.date() <= window_end for d in dates_df.index]]
        if upcoming.empty:
            continue
        # If a stock has more than one date in the window (rare), use the nearest one.
        upcoming = upcoming.sort_index()

        straddle = _atm_straddle_expected_move(symbol, use_kite)
        if straddle is None:
            continue

        hist_moves = _historical_earnings_moves(symbol)
        if len(hist_moves) < 2:
            continue
        hist_avg_move = float(np.mean(hist_moves))

        ratio = straddle["expected_move_pct"] / hist_avg_move if hist_avg_move > 0 else np.nan
        if pd.isna(ratio):
            continue
        if ratio < UNDERPRICED_THRESHOLD:
            verdict = "🟢 Not Yet Reflected"
        elif ratio > OVERPRICED_THRESHOLD:
            verdict = "🔴 Already Reflected"
        else:
            verdict = "🟡 Fairly Priced"

        candidates.append({
            "symbol": symbol, "results_date": upcoming.index[0].date(),
            "days_to_results": (upcoming.index[0].date() - today).days,
            "spot": straddle["spot"], "expiry": straddle["expiry"], "atm_strike": straddle["atm_strike"],
            "ce_ltp": straddle["ce_ltp"], "pe_ltp": straddle["pe_ltp"],
            "expected_move_pct": straddle["expected_move_pct"],
            "historical_avg_move_pct": hist_avg_move, "n_historical_events": len(hist_moves),
            "mispricing_ratio": ratio, "verdict": verdict,
        })

    if not candidates:
        return pd.DataFrame()

    result_df = pd.DataFrame(candidates).sort_values(["days_to_results", "mispricing_ratio"])
    return result_df.reset_index(drop=True)
