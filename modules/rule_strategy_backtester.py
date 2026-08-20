"""
modules/rule_strategy_backtester.py
=====================================
Walk-forward backtest of the RULE-BASED score component
(`ai_screener.compute_stock_score`) -- answers "if I'd followed this
score's buy/sell signal historically, what would my P&L have been?"

SCOPE, STATED UP FRONT: this backtests the rule-based score ONLY, not the
full 4-component Decision Snapshot blend (rule + ML + multi-timeframe
consensus + news sentiment). The other three components can't be honestly
backtested with point-in-time-correct historical data in this app:
    - Multi-timeframe consensus needs live intraday data at several
      granularities for every historical date, which isn't stored.
    - News sentiment has no historical archive here.
    - The ML model would need retraining AT EACH historical point to
      avoid using information from the model's own training set that
      postdates that point -- expensive and out of scope for now.
The rule-based score has none of these problems: it's a deterministic
function of OHLCV + indicators up to and including the day in question,
which is exactly what's available historically.

UNIVERSE LIMITATION:
    - The caller supplies today's/current constituent universe. Historical index
      membership changes are not reconstructed, so results have survivorship bias.
      The backtest is therefore a strategy diagnostic, not an index-level historical
      performance claim.

NO-LOOKAHEAD METHODOLOGY:
    - On day T, the score is computed using ONLY `daily_df.iloc[:T+1]`
      (data through day T's close) -- day T+1 onward is never visible to
      the scoring function at that point in the walk.
    - A BUY signal on day T executes at day T+1's OPEN (the next
      realistically tradable price once T's close/score is known).
    - Position exits after a fixed holding horizon (`forward_days`,
      matching the ML model's own forward-return convention) at that
      day's open, or when a fresh SELL signal fires, whichever is first.
    - Only one open position at a time (no pyramiding) for a clean,
      single-strategy read.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from modules import ai_screener as ai
from modules import indicators as ind


def backtest_rule_strategy(symbol: str, sector: str, daily_df: pd.DataFrame,
                            forward_days: int = 5, buy_threshold: float = 65.0,
                            sell_threshold: float = 35.0, min_warmup_days: int = 60) -> dict:
    """
    Returns a dict with `trades` (DataFrame, one row per closed trade),
    `equity_curve` (DataFrame: date, score, in_position, cumulative_return_pct),
    and summary stats (win_rate_pct, total_trades, avg_return_pct,
    total_return_pct, max_drawdown_pct, buy_hold_return_pct for comparison).
    `daily_df` must already be `indicators.compute_all_indicators` output
    (OHLCV + all derived columns) -- NOT re-computed per-slice here for
    speed, since every indicator in this codebase is causal (uses only
    data up to and including each row, verified by design in
    `indicators.py` -- no centered/future-looking rolling windows).
    """
    if daily_df.empty or len(daily_df) < min_warmup_days + forward_days + 5:
        return {"error": f"Not enough history ({len(daily_df)} rows) -- need at least "
                          f"{min_warmup_days + forward_days + 5} for a meaningful backtest."}

    daily_df = daily_df.reset_index(drop=True)
    scores = []
    for i in range(min_warmup_days, len(daily_df)):
        window = daily_df.iloc[:i + 1]   # ONLY data through day i -- no lookahead
        result = ai.compute_stock_score(symbol, sector, window)
        scores.append(result["score"] if result else np.nan)
    score_series = pd.Series(scores, index=range(min_warmup_days, len(daily_df)))

    trades = []
    in_position = False
    entry_idx = entry_price = None
    equity_rows = []
    cumulative_return_pct = 0.0
    peak_cumulative = 0.0
    max_drawdown_pct = 0.0

    for i in range(min_warmup_days, len(daily_df) - 1):   # -1: need a next-day open to execute on
        score = score_series.get(i, np.nan)
        next_open = daily_df["open"].iloc[i + 1]

        if not in_position:
            if pd.notna(score) and score >= buy_threshold and pd.notna(next_open):
                in_position = True
                entry_idx = i + 1
                entry_price = next_open
        else:
            held_days = i + 1 - entry_idx
            sell_signal = pd.notna(score) and score <= sell_threshold
            horizon_hit = held_days >= forward_days
            if (sell_signal or horizon_hit) and pd.notna(next_open):
                exit_price = next_open
                trade_return_pct = (exit_price - entry_price) / entry_price * 100
                trades.append({
                    "entry_date": daily_df["date"].iloc[entry_idx] if "date" in daily_df.columns else entry_idx,
                    "exit_date": daily_df["date"].iloc[i + 1] if "date" in daily_df.columns else i + 1,
                    "entry_price": entry_price, "exit_price": exit_price,
                    "held_days": held_days, "return_pct": trade_return_pct,
                    "exit_reason": "Sell Signal" if sell_signal else "Horizon Reached",
                })
                cumulative_return_pct = (1 + cumulative_return_pct / 100) * (1 + trade_return_pct / 100) * 100 - 100
                in_position = False
                entry_idx = entry_price = None

        peak_cumulative = max(peak_cumulative, cumulative_return_pct)
        drawdown = cumulative_return_pct - peak_cumulative
        max_drawdown_pct = min(max_drawdown_pct, drawdown)
        equity_rows.append({
            "index": i, "date": daily_df["date"].iloc[i] if "date" in daily_df.columns else i,
            "score": score, "in_position": in_position, "cumulative_return_pct": cumulative_return_pct,
        })

    trades_df = pd.DataFrame(trades)
    equity_df = pd.DataFrame(equity_rows)

    buy_hold_return_pct = (daily_df["close"].iloc[-1] / daily_df["close"].iloc[min_warmup_days] - 1) * 100

    if trades_df.empty:
        return {
            "trades": trades_df, "equity_curve": equity_df, "total_trades": 0,
            "win_rate_pct": np.nan, "avg_return_pct": np.nan, "total_return_pct": 0.0,
            "max_drawdown_pct": 0.0, "buy_hold_return_pct": buy_hold_return_pct,
            "note": "No BUY signals fired at this threshold over this history -- try a lower buy_threshold.",
        }

    win_rate_pct = (trades_df["return_pct"] > 0).mean() * 100
    return {
        "trades": trades_df, "equity_curve": equity_df, "total_trades": len(trades_df),
        "win_rate_pct": win_rate_pct, "avg_return_pct": trades_df["return_pct"].mean(),
        "total_return_pct": cumulative_return_pct, "max_drawdown_pct": max_drawdown_pct,
        "buy_hold_return_pct": buy_hold_return_pct,
    }
