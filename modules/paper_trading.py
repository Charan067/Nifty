"""
modules/paper_trading.py
=========================
Simulated ("paper") trading engine backed by a local SQLite database, so
positions/orders/cash balance persist across app restarts (unlike
`st.session_state`, which resets on every browser reload).

Supports both:
    - Equity positions  (instrument_type = 'EQ')
    - Option positions   (instrument_type = 'CE' / 'PE', with strike + expiry)

v2 additions (realism upgrades):
    - MARKET and LIMIT order types. LIMIT orders sit PENDING and are
      checked/executed on every call to `process_pending_orders()` (the UI
      calls this on every rerun, including autorefresh ticks) -- BUY LIMIT
      fills when the live price drops to/below the limit, SELL LIMIT fills
      when it rises to/at or above it. This is a polling-based simulation,
      not true tick-by-tick matching -- a fill can only happen as of the
      next time the app checks, not the exact instant the price crosses.
    - Approximate brokerage/STT/exchange/GST/stamp-duty charges applied to
      every execution (see `config.CHARGE_RATES`), so paper P&L reflects
      real trading friction instead of a frictionless fantasy.
    - `square_off_all()` -- closes every open position at the given live
      prices in one call, like a real broker's "Square Off All" button.
    - Portfolio value snapshots (`record_snapshot` / `get_snapshot_history`)
      for a live-updating equity curve.

v3 additions (short-selling / option-writing):
    - `place_order(..., allow_short=True)`: a SELL with nothing held OPENS
      a short/written position instead of being rejected -- an explicit
      safety gate so a typo'd SELL never accidentally starts writing an
      option. `positions.quantity` is now SIGNED (negative = short).
    - Margin (not cash outlay) is blocked against a short position, priced
      via `modules.margin_engine`'s payoff-scan approximation. The premium
      received is credited to cash net of margin blocked and charges, in
      the same transaction -- see `_execute_fill`'s "OPEN SHORT" branch.
    - `place_multi_leg_order(..., spot_price=...)` now supports mixed
      BUY/SELL combos (Iron Condor, Bull Call Spread, Short Strangle, etc)
      with COMBO-LEVEL margin: a defined-risk spread blocks margin close
      to its actual max loss, not the far larger sum of each short leg's
      naked margin computed in isolation.
    - Equity short-selling is still NOT supported (only option writing).
    - A single order can COVER a short (or close a long) but never FLIP
      short-to-long or vice versa in one order -- covering is capped at
      the existing position's size.

Design decisions carried over from v1/v2 (still true):
    - Starts with a configurable virtual capital (default ₹1,00,000,
      user-adjustable ₹1,00,000-₹10,00,00,000 via `reset_account`).
    - Average price is recomputed as a running weighted average on each BUY
      (or, for a short, each additional SELL-to-open).
    - Realized P&L is booked (and logged) on each closing trade, net of
      that trade's own charges.
    - All monetary values are plain floats in INR.
"""

from __future__ import annotations

import os
import sqlite3
import uuid
from pathlib import Path
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Optional

import pandas as pd

from modules import margin_engine as margin_mod

from config import SETTINGS, CHARGE_RATES

_DB_CONFIG = os.getenv("PAPER_TRADING_DB_PATH", SETTINGS.PAPER_TRADING_DB_PATH)
DB_PATH = str(Path(_DB_CONFIG).expanduser().resolve())
Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)


class OrderRejectedError(Exception):
    """Raised when a simulated order cannot be placed (insufficient funds/holdings)."""


@contextmanager
def _get_conn():
    conn = sqlite3.connect(DB_PATH, timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA busy_timeout=30000")
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db() -> None:
    """
    Create tables if they don't exist yet, and seed starting capital for
    a given user_id (called lazily by every other function, keyed by
    user_id -- see MULTI-USER note below).

    MULTI-USER ISOLATION (v4): every table now has a `user_id TEXT NOT
    NULL` column, and every function in this module takes `user_id` as
    its first parameter, filtering all reads/writes by it. This is what
    makes a shared deployment link (e.g. Streamlit Community Cloud) safe
    for multiple simultaneous visitors -- each `user_id` gets its own
    fully isolated capital, positions, orders, alerts, everything. See
    app.py for how `user_id` is resolved (a per-browser ID persisted via
    URL query param, optionally overridden with a memorable custom ID a
    person can type to access their account from another device).

    SCHEMA NOTE: this rebuilds tables with `user_id` in the PRIMARY
    KEY/UNIQUE constraints from scratch (SQLite can't ALTER an existing
    table's constraints in place) -- a `paper_trading.db` file created by
    a pre-multi-user version of this app needs to be deleted once when
    upgrading; there is no automatic migration path for old single-shared
    data into the new per-user schema.
    """
    with _get_conn() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS account (
                user_id TEXT PRIMARY KEY,
                cash_balance REAL NOT NULL,
                initial_capital REAL NOT NULL,
                created_at TEXT NOT NULL,
                margin_used REAL NOT NULL DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS positions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                instrument_type TEXT NOT NULL,   -- 'EQ', 'CE', 'PE'
                strike REAL,
                expiry TEXT,
                quantity INTEGER NOT NULL,       -- SIGNED: negative = short/written (options only)
                avg_price REAL NOT NULL,
                lot_size INTEGER NOT NULL DEFAULT 1,
                strategy_tag TEXT,                -- optional user-assigned book/strategy label
                margin_blocked REAL NOT NULL DEFAULT 0,   -- margin reserved against a short position
                UNIQUE(user_id, symbol, instrument_type, strike, expiry)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                instrument_type TEXT NOT NULL,
                strike REAL,
                expiry TEXT,
                transaction_type TEXT NOT NULL,  -- 'BUY', 'SELL'
                order_type TEXT NOT NULL DEFAULT 'MARKET',  -- 'MARKET', 'LIMIT'
                quantity INTEGER NOT NULL,
                limit_price REAL,                -- set only for LIMIT orders
                price REAL,                       -- fill price (NULL until filled)
                lot_size INTEGER NOT NULL DEFAULT 1,
                charges REAL NOT NULL DEFAULT 0,
                status TEXT NOT NULL DEFAULT 'COMPLETE',  -- 'COMPLETE', 'PENDING', 'CANCELLED'
                filled_at TEXT,
                strategy_tag TEXT                 -- optional user-assigned book/strategy label
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS realized_pnl_log (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                symbol TEXT NOT NULL,
                instrument_type TEXT NOT NULL,
                strike REAL,
                expiry TEXT,
                quantity INTEGER NOT NULL,
                buy_price REAL NOT NULL,
                sell_price REAL NOT NULL,
                charges REAL NOT NULL DEFAULT 0,
                pnl REAL NOT NULL,
                side TEXT NOT NULL DEFAULT 'LONG'   -- 'LONG' (bought then sold) or 'SHORT' (sold/wrote then bought to cover)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS portfolio_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                total_portfolio_value REAL NOT NULL,
                cash_balance REAL NOT NULL,
                market_value REAL NOT NULL
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS eod_snapshots (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                trade_date TEXT NOT NULL,
                timestamp TEXT NOT NULL,
                total_portfolio_value REAL NOT NULL,
                cash_balance REAL NOT NULL,
                market_value REAL NOT NULL,
                daily_pnl REAL NOT NULL,
                daily_pnl_pct REAL NOT NULL,
                mark_quality TEXT NOT NULL DEFAULT 'live',
                source TEXT NOT NULL DEFAULT 'server_scheduler',
                UNIQUE(user_id, trade_date)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS position_marks (
                user_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                instrument_type TEXT NOT NULL,
                strike REAL,
                expiry TEXT,
                price REAL NOT NULL,
                observed_at TEXT NOT NULL,
                source TEXT NOT NULL,
                PRIMARY KEY(user_id, symbol, instrument_type, strike, expiry)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS symbol_exposure_limits (
                user_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                limit_inr REAL NOT NULL,
                PRIMARY KEY (user_id, symbol)
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS sl_target_orders (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                position_id INTEGER NOT NULL,
                symbol TEXT NOT NULL,
                instrument_type TEXT NOT NULL,
                strike REAL,
                expiry TEXT,
                quantity INTEGER NOT NULL,        -- SIGNED, snapshot of the position's quantity when SL/target was set
                sl_price REAL,                     -- NULL if only a target is set
                target_price REAL,                 -- NULL if only a SL is set
                status TEXT NOT NULL DEFAULT 'ACTIVE',   -- 'ACTIVE', 'TRIGGERED_SL', 'TRIGGERED_TARGET', 'CANCELLED'
                created_at TEXT NOT NULL,
                triggered_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS price_alerts (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                symbol TEXT NOT NULL,
                condition TEXT NOT NULL,     -- 'ABOVE' or 'BELOW'
                target_price REAL NOT NULL,
                status TEXT NOT NULL DEFAULT 'ACTIVE',   -- 'ACTIVE', 'TRIGGERED', 'CANCELLED'
                created_at TEXT NOT NULL,
                triggered_at TEXT
            )
        """)


def _ensure_account(conn, user_id: str) -> None:
    """Seeds a fresh account row for `user_id` if one doesn't exist yet. Called by get_account()."""
    existing = conn.execute("SELECT user_id FROM account WHERE user_id = ?", (user_id,)).fetchone()
    if existing is None:
        conn.execute(
            "INSERT INTO account (user_id, cash_balance, initial_capital, created_at) VALUES (?, ?, ?, ?)",
            (user_id, SETTINGS.PAPER_TRADING_STARTING_CAPITAL, SETTINGS.PAPER_TRADING_STARTING_CAPITAL,
             datetime.now().isoformat()),
        )


def get_lot_size(symbol: str, instrument_type: str) -> int:
    """Return the safe default for equity; option lot sizes must come from live Kite."""
    if instrument_type.upper() == "EQ":
        return 1
    # Never silently use a stale hard-coded exchange lot size for an option.
    # The caller must provide the lot_size from the live NFO instrument dump.
    raise OrderRejectedError(
        "Current option lot size is unavailable. Authenticate Kite Connect and "
        "use the live NFO instrument dump; stale hard-coded lot sizes are disabled."
    )


def compute_charges(order_value: float, instrument_type: str, transaction_type: str) -> float:
    """
    Estimate current Indian trading charges using the configured Zerodha
    schedule snapshot. The simulator is not a tax ledger: rates can change,
    and some charges depend on exchange/product/order details.
    """
    r = CHARGE_RATES
    value = max(float(order_value), 0.0)
    tx = transaction_type.upper()
    is_option = instrument_type.upper() in ("CE", "PE")

    if is_option:
        brokerage = r.OPTION_BROKERAGE_PER_ORDER
        exchange_txn = value * r.OPTION_TRANSACTION_PCT
        sebi = value * r.OPTION_SEBI_PCT
        stt = value * r.OPTION_STT_SELL_PCT if tx == "SELL" else 0.0
        stamp = value * r.OPTION_STAMP_DUTY_BUY_PCT if tx == "BUY" else 0.0
    else:
        brokerage = value * r.EQUITY_DELIVERY_BROKERAGE_PCT
        exchange_txn = value * r.EQUITY_TRANSACTION_PCT
        sebi = value * r.EQUITY_SEBI_PCT
        # Equity delivery STT is charged on both buy and sell.
        stt = value * (r.EQUITY_DELIVERY_STT_BUY_PCT if tx == "BUY" else r.EQUITY_DELIVERY_STT_SELL_PCT)
        stamp = value * r.EQUITY_STAMP_DUTY_BUY_PCT if tx == "BUY" else 0.0

    gst = (brokerage + exchange_txn + sebi) * r.GST_PCT
    return round(brokerage + exchange_txn + sebi + gst + stt + stamp, 2)


def get_account(user_id: str) -> dict:
    init_db()
    with _get_conn() as conn:
        _ensure_account(conn, user_id)
        row = conn.execute("SELECT * FROM account WHERE user_id = ?", (user_id,)).fetchone()
        return {"cash_balance": row["cash_balance"], "initial_capital": row["initial_capital"],
                "created_at": row["created_at"], "margin_used": row["margin_used"] or 0.0}


def reset_account(user_id: str, new_capital: float) -> None:
    """
    Wipes ALL paper-trading state FOR THIS user_id ONLY (positions,
    pending/filled orders, realized P&L log, equity-curve snapshots) and
    starts fresh with `new_capital` as both the cash balance and the
    initial_capital baseline (which P&L %, VaR-vs-capital, and
    exposure-limit checks are all measured against). This is destructive
    and irreversible for this user's data, but never touches any other
    user_id's data -- callers (the UI) must get explicit confirmation
    before calling this.
    """
    if new_capital < SETTINGS.PAPER_TRADING_MIN_CAPITAL or new_capital > SETTINGS.PAPER_TRADING_MAX_CAPITAL:
        raise OrderRejectedError(
            f"Starting capital must be between ₹{SETTINGS.PAPER_TRADING_MIN_CAPITAL:,.0f} and "
            f"₹{SETTINGS.PAPER_TRADING_MAX_CAPITAL:,.0f}."
        )
    init_db()
    with _get_conn() as conn:
        _ensure_account(conn, user_id)
        conn.execute("DELETE FROM positions WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM orders WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM realized_pnl_log WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM portfolio_snapshots WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM eod_snapshots WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM position_marks WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM sl_target_orders WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM price_alerts WHERE user_id = ?", (user_id,))
        conn.execute("DELETE FROM symbol_exposure_limits WHERE user_id = ?", (user_id,))
        conn.execute(
            "UPDATE account SET cash_balance = ?, initial_capital = ?, created_at = ?, margin_used = 0 "
            "WHERE user_id = ?",
            (new_capital, new_capital, datetime.now().isoformat(), user_id),
        )


def get_positions(user_id: str) -> pd.DataFrame:
    """Returns every open position for this user, long AND short. `quantity` is signed: negative = short/written."""
    init_db()
    with _get_conn() as conn:
        rows = conn.execute("SELECT * FROM positions WHERE user_id = ? AND quantity != 0 ORDER BY symbol",
                             (user_id,)).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def get_order_history(user_id: str, limit: int = 100) -> pd.DataFrame:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute("SELECT * FROM orders WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                             (user_id, limit)).fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def get_pending_orders(user_id: str) -> pd.DataFrame:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute("SELECT * FROM orders WHERE user_id = ? AND status = 'PENDING' ORDER BY id DESC",
                             (user_id,)).fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def get_realized_pnl_log(user_id: str, limit: int = 100) -> pd.DataFrame:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute("SELECT * FROM realized_pnl_log WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                             (user_id, limit)).fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
    return df


def _execute_fill(conn, user_id, symbol, instrument_type, strike, expiry, transaction_type,
                   total_units, price, lot_size, strategy_tag=None,
                   spot_price=None, allow_short=False, margin_override=None) -> tuple[float, float]:
    """
    Core position/cash mutation shared by market fills and triggered limit
    fills. Returns (order_value, charges). Raises OrderRejectedError if
    funds/margin/holdings are insufficient at the moment of execution.

    `strategy_tag`: only applied when OPENING a brand-new position row (or
    explicitly passed on a top-up); an existing position keeps its
    original tag on a top-up unless a non-None tag is explicitly given.

    SHORT-SELLING (writing options): `positions.quantity` is SIGNED --
    negative means short. Four cases, driven entirely by the sign of any
    EXISTING position for this exact symbol/type/strike/expiry:
        BUY,  existing >= 0  -> normal open/add-to-LONG (pay cash)
        BUY,  existing <  0  -> COVER a short (release margin, realize P&L).
                                 Capped at covering exactly the short size --
                                 a single order can't flip short-to-long.
        SELL, existing >  0  -> normal close/reduce LONG (receive proceeds)
        SELL, existing <= 0  -> OPEN/ADD TO a SHORT (write). Requires
                                 `allow_short=True` explicitly -- an accidental
                                 SELL with nothing held should fail loudly,
                                 not silently start writing options. Blocks
                                 margin instead of receiving "free" cash
                                 (the premium is implicitly reflected in
                                 unrealized P&L via avg_price, not credited
                                 up front as spendable cash).
    `spot_price`/`margin_override`: at least one is needed to open a short
    (to price its margin) -- `margin_override` lets a caller (e.g. a
    multi-leg strategy execution) pass in a pre-computed COMBO-level margin
    for this leg instead of this function pricing it naively in isolation.
    """
    order_value = total_units * price
    charges = compute_charges(order_value, instrument_type, transaction_type)
    now = datetime.now().isoformat()

    _ensure_account(conn, user_id)
    account = conn.execute("SELECT * FROM account WHERE user_id = ?", (user_id,)).fetchone()
    cash_balance = account["cash_balance"]

    existing = conn.execute(
        "SELECT * FROM positions WHERE user_id=? AND symbol=? AND instrument_type=? "
        "AND (strike IS ? OR strike = ?) AND (expiry IS ? OR expiry = ?)",
        (user_id, symbol, instrument_type, strike, strike, expiry, expiry),
    ).fetchone()
    existing_qty = existing["quantity"] if existing else 0

    if transaction_type == "BUY" and existing_qty < 0:
        # --- COVER a short position ---
        if total_units > abs(existing_qty):
            raise OrderRejectedError(
                f"Cannot buy {total_units} unit(s) to cover a short of only {abs(existing_qty)} "
                f"unit(s) of {symbol} {instrument_type}. Cover at most {abs(existing_qty)} in this "
                f"order, then place a separate BUY to go long if you want to."
            )
        if order_value + charges > cash_balance + 1e-6:
            raise OrderRejectedError(
                f"Insufficient cash to cover. Cost + charges ₹{order_value + charges:,.2f} exceeds "
                f"available cash ₹{cash_balance:,.2f}."
            )
        short_avg_price = existing["avg_price"]
        # Short P&L: you sold (wrote) at short_avg_price, buy back at `price` -- profit if price fell.
        realized_pnl = (short_avg_price - price) * total_units - charges
        margin_per_unit = (existing["margin_blocked"] / abs(existing_qty)) if existing["margin_blocked"] else 0.0
        margin_release = margin_per_unit * total_units
        new_qty = existing_qty + total_units  # moves toward zero
        new_margin_blocked = max(0.0, existing["margin_blocked"] - margin_release)
        if new_qty == 0:
            conn.execute("DELETE FROM positions WHERE id = ?", (existing["id"],))
        else:
            conn.execute("UPDATE positions SET quantity=?, margin_blocked=? WHERE id=?",
                         (new_qty, new_margin_blocked, existing["id"]))
        # Net cash effect: the blocked margin comes back, you pay market price + charges to buy
        # back the written option. (Symmetric with the "open short" branch below, which credits
        # the premium received net of charges and blocks margin -- see that branch's comment for
        # why premium is credited/paid explicitly rather than folded into `realized_pnl`.)
        conn.execute(
            "UPDATE account SET cash_balance = cash_balance + ?, margin_used = margin_used - ? WHERE user_id = ?",
            (margin_release - order_value - charges, margin_release, user_id),
        )
        conn.execute(
            "INSERT INTO realized_pnl_log (user_id, timestamp, symbol, instrument_type, strike, expiry, "
            "quantity, buy_price, sell_price, charges, pnl, side) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'SHORT')",
            (user_id, now, symbol, instrument_type, strike, expiry, total_units, price, short_avg_price,
             charges, realized_pnl),
        )
        return order_value, charges

    if transaction_type == "BUY":
        # --- Normal open/add-to-LONG ---
        total_cost = order_value + charges
        if total_cost > cash_balance + 1e-6:
            raise OrderRejectedError(
                f"Insufficient paper-trading balance. Order value + charges "
                f"₹{total_cost:,.2f} exceeds available cash ₹{cash_balance:,.2f}."
            )
        if existing:
            old_qty, old_avg = existing["quantity"], existing["avg_price"]
            new_qty = old_qty + total_units
            new_avg = ((old_qty * old_avg) + (total_units * price)) / new_qty
            if strategy_tag is not None:
                conn.execute("UPDATE positions SET quantity=?, avg_price=?, strategy_tag=? WHERE id=?",
                             (new_qty, new_avg, strategy_tag, existing["id"]))
            else:
                conn.execute("UPDATE positions SET quantity=?, avg_price=? WHERE id=?",
                             (new_qty, new_avg, existing["id"]))
        else:
            conn.execute(
                "INSERT INTO positions (user_id, symbol, instrument_type, strike, expiry, quantity, avg_price, "
                "lot_size, strategy_tag) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (user_id, symbol, instrument_type, strike, expiry, total_units, price, lot_size, strategy_tag),
            )
        conn.execute("UPDATE account SET cash_balance = cash_balance - ? WHERE user_id = ?", (total_cost, user_id))
        return order_value, charges

    if existing_qty > 0:
        # --- Normal close/reduce LONG ---
        if total_units > existing_qty:
            raise OrderRejectedError(
                f"Cannot sell {total_units} unit(s) of {symbol} {instrument_type} -- you only hold "
                f"{existing_qty} unit(s) long. Use allow_short to write NEW options instead of closing."
            )
        buy_avg_price = existing["avg_price"]
        proceeds = order_value - charges
        realized_pnl = (price - buy_avg_price) * total_units - charges
        new_qty = existing_qty - total_units
        if new_qty == 0:
            conn.execute("DELETE FROM positions WHERE id = ?", (existing["id"],))
        else:
            conn.execute("UPDATE positions SET quantity=? WHERE id=?", (new_qty, existing["id"]))
        conn.execute("UPDATE account SET cash_balance = cash_balance + ? WHERE user_id = ?", (proceeds, user_id))
        conn.execute(
            "INSERT INTO realized_pnl_log (user_id, timestamp, symbol, instrument_type, strike, expiry, "
            "quantity, buy_price, sell_price, charges, pnl, side) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'LONG')",
            (user_id, now, symbol, instrument_type, strike, expiry, total_units, buy_avg_price, price,
             charges, realized_pnl),
        )
        return order_value, charges

    # --- OPEN / ADD TO a SHORT (write) ---
    if not allow_short:
        raise OrderRejectedError(
            f"You don't hold {symbol} {instrument_type} to sell, and short-selling/writing wasn't "
            f"explicitly enabled for this order. No position was created."
        )
    if instrument_type == "EQ":
        raise OrderRejectedError("Short-selling equity isn't supported here -- only option writing (CE/PE).")
    if margin_override is not None:
        margin_required = margin_override
    else:
        if spot_price is None or spot_price <= 0:
            raise OrderRejectedError(
                "Cannot compute the margin required to write this option -- spot price unavailable."
            )
        leg = {"option_type": instrument_type, "action": "SELL", "strike": strike, "ltp": price}
        margin_result = margin_mod.compute_strategy_margin(
            [leg], spot_price, lot_size, lots=total_units / lot_size if lot_size else 0
        )
        margin_required = margin_result["margin_required"]
    # Net cash effect: you RECEIVE the premium immediately (net of this order's charges) --
    # same as a real broker crediting your ledger on a sell -- while margin_required is
    # SEPARATELY blocked from spendable cash against the position's risk. Both happen in the
    # same transaction: cash_balance += order_value - charges - margin_required. This is
    # deliberately NOT "premium credited, full stop" (that would let you use collected premium
    # as fresh buying power while still carrying the risk that premium was collected FOR) and
    # NOT "only margin blocked, premium never credited" either (that would understate your cash
    # by the premium amount, and break P&L conservation on the later cover -- verified with a
    # worked numerical example against the cover branch above during testing).
    net_cash_effect = order_value - charges - margin_required
    if cash_balance + net_cash_effect < -1e-6:
        raise OrderRejectedError(
            f"Insufficient margin to write this option. Blocking ₹{margin_required:,.2f} margin "
            f"(net of ₹{order_value:,.2f} premium received and ₹{charges:,.2f} charges) would take "
            f"cash balance to ₹{cash_balance + net_cash_effect:,.2f}. Available cash: ₹{cash_balance:,.2f}."
        )
    if existing:
        old_qty, old_avg, old_margin = existing["quantity"], existing["avg_price"], existing["margin_blocked"]
        new_qty = old_qty - total_units  # more negative
        new_avg = ((abs(old_qty) * old_avg) + (total_units * price)) / abs(new_qty)
        new_margin_blocked = old_margin + margin_required
        if strategy_tag is not None:
            conn.execute("UPDATE positions SET quantity=?, avg_price=?, margin_blocked=?, strategy_tag=? WHERE id=?",
                         (new_qty, new_avg, new_margin_blocked, strategy_tag, existing["id"]))
        else:
            conn.execute("UPDATE positions SET quantity=?, avg_price=?, margin_blocked=? WHERE id=?",
                         (new_qty, new_avg, new_margin_blocked, existing["id"]))
    else:
        conn.execute(
            "INSERT INTO positions (user_id, symbol, instrument_type, strike, expiry, quantity, avg_price, "
            "lot_size, strategy_tag, margin_blocked) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (user_id, symbol, instrument_type, strike, expiry, -total_units, price, lot_size, strategy_tag,
             margin_required),
        )
    conn.execute("UPDATE account SET cash_balance = cash_balance + ?, margin_used = margin_used + ? "
                 "WHERE user_id = ?", (net_cash_effect, margin_required, user_id))
    return order_value, charges


def place_order(
    symbol: str,
    user_id: str,
    transaction_type: str,          # 'BUY' or 'SELL'
    quantity: int,                  # number of LOTS for options, number of SHARES for equity
    price: float,                   # current market price (used to fill MARKET orders immediately)
    instrument_type: str = "EQ",    # 'EQ', 'CE', 'PE'
    strike: Optional[float] = None,
    expiry: Optional[str] = None,   # ISO date string, options only
    order_type: str = "MARKET",     # 'MARKET' or 'LIMIT'
    limit_price: Optional[float] = None,   # required if order_type == 'LIMIT'
    lot_size_override: Optional[int] = None,   # exact exchange lot size, if the caller has one
    strategy_tag: Optional[str] = None,   # optional user label, e.g. "Iron Condor #1" -- see _execute_fill
    allow_short: bool = False,      # must be explicitly True to WRITE a new option (SELL with nothing held)
    spot_price: Optional[float] = None,   # required to price margin when writing, unless margin_override given
    margin_override: Optional[float] = None,   # pre-computed combo-level margin (see place_multi_leg_order)
) -> dict:
    """
    Place a simulated order FOR `user_id` (every user gets fully isolated
    capital/positions/orders -- see init_db docstring). MARKET orders
    execute immediately at `price`. LIMIT orders are recorded as PENDING
    and only execute later, when `process_pending_orders()` observes the
    live price crossing `limit_price` favorably. Raises OrderRejectedError
    with a clear reason on invalid input or (for MARKET orders)
    insufficient funds/holdings.

    SHORT-SELLING / OPTION WRITING: a SELL with nothing currently held
    OPENS a short position instead of being rejected, but ONLY if
    `allow_short=True` is explicitly passed -- this is a deliberate safety
    gate so a typo'd SELL order can never accidentally start writing a
    naked option. Writing requires margin instead of cash outlay; pass
    `spot_price` (needed to price that margin via modules.margin_engine)
    or a pre-computed `margin_override` if the caller already has one
    (e.g. a multi-leg strategy pricing the whole combo's margin at once
    rather than this single leg naively in isolation).

    `lot_size_override`: for options, callers with a live Kite session
    should pass the REAL exchange lot size here (from
    `options_chain.get_live_lot_size()`), not rely on the approximate
    `get_lot_size()` fallback table. If omitted, falls back to the
    approximate table (equity always uses 1 regardless).
    """
    init_db()
    if quantity <= 0:
        raise OrderRejectedError("Quantity must be greater than zero.")
    transaction_type = transaction_type.upper()
    if transaction_type not in ("BUY", "SELL"):
        raise OrderRejectedError("transaction_type must be 'BUY' or 'SELL'.")
    instrument_type = instrument_type.upper()
    if instrument_type not in ("EQ", "CE", "PE"):
        raise OrderRejectedError("instrument_type must be 'EQ', 'CE', or 'PE'.")
    order_type = order_type.upper()
    if order_type not in ("MARKET", "LIMIT"):
        raise OrderRejectedError("order_type must be 'MARKET' or 'LIMIT'.")

    if instrument_type == "EQ":
        lot_size = 1
    elif lot_size_override is not None and lot_size_override > 0:
        lot_size = int(lot_size_override)
    else:
        lot_size = get_lot_size(symbol, instrument_type)
    total_units = quantity * lot_size
    now = datetime.now().isoformat()

    if order_type == "LIMIT":
        if limit_price is None or limit_price <= 0:
            raise OrderRejectedError("Limit price must be greater than zero for a LIMIT order.")
        if transaction_type == "SELL" and allow_short:
            with _get_conn() as conn:
                existing = conn.execute(
                    "SELECT quantity FROM positions WHERE user_id=? AND symbol=? AND instrument_type=? "
                    "AND (strike IS ? OR strike = ?) AND (expiry IS ? OR expiry = ?)",
                    (user_id, symbol, instrument_type, strike, strike, expiry, expiry),
                ).fetchone()
            if existing is None or existing["quantity"] <= 0:
                raise OrderRejectedError(
                    "Writing a new option (SELL to open) is only supported via MARKET orders right "
                    "now, not LIMIT -- pending-order triggering doesn't yet re-check margin at fill "
                    "time. Place this as a MARKET order instead."
                )
        with _get_conn() as conn:
            conn.execute(
                "INSERT INTO orders (user_id, timestamp, symbol, instrument_type, strike, expiry, transaction_type, "
                "order_type, quantity, limit_price, price, lot_size, charges, status, strategy_tag) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, 'LIMIT', ?, ?, NULL, ?, 0, 'PENDING', ?)",
                (user_id, now, symbol, instrument_type, strike, expiry, transaction_type, quantity, limit_price,
                 lot_size, strategy_tag),
            )
        return {
            "symbol": symbol, "instrument_type": instrument_type, "strike": strike, "expiry": expiry,
            "transaction_type": transaction_type, "order_type": "LIMIT", "quantity": quantity,
            "lot_size": lot_size, "total_units": total_units, "limit_price": limit_price,
            "status": "PENDING", "timestamp": now, "strategy_tag": strategy_tag,
        }

    # MARKET order: fill immediately at `price`.
    if price <= 0:
        raise OrderRejectedError("Price must be greater than zero.")
    with _get_conn() as conn:
        order_value, charges = _execute_fill(
            conn, user_id, symbol, instrument_type, strike, expiry, transaction_type, total_units, price, lot_size,
            strategy_tag=strategy_tag, allow_short=allow_short, spot_price=spot_price,
            margin_override=margin_override,
        )
        conn.execute(
            "INSERT INTO orders (user_id, timestamp, symbol, instrument_type, strike, expiry, transaction_type, "
            "order_type, quantity, limit_price, price, lot_size, charges, status, filled_at, strategy_tag) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, 'MARKET', ?, NULL, ?, ?, ?, 'COMPLETE', ?, ?)",
            (user_id, now, symbol, instrument_type, strike, expiry, transaction_type, quantity, price, lot_size,
             charges, now, strategy_tag),
        )

    return {
        "symbol": symbol, "instrument_type": instrument_type, "strike": strike, "expiry": expiry,
        "transaction_type": transaction_type, "order_type": "MARKET", "quantity": quantity,
        "lot_size": lot_size, "total_units": total_units, "price": price,
        "order_value": order_value, "charges": charges, "timestamp": now, "strategy_tag": strategy_tag,
    }


def set_sl_target(user_id: str, position_id: int, sl_price: Optional[float] = None,
                   target_price: Optional[float] = None) -> dict:
    """
    Attaches a Stop-Loss and/or Target auto-close level to an existing
    open position. At least one of `sl_price`/`target_price` must be
    given. Direction-aware: for a LONG position, SL must be below the
    current price and target above it (and vice versa for a SHORT) --
    validated against the position's own avg_price as a sanity check
    (not live spot, which the caller may not have handy), so an
    obviously-backwards level is rejected before it can silently never
    trigger. Replaces any existing ACTIVE SL/target on this position
    (only one active bracket per position at a time).
    """
    if sl_price is None and target_price is None:
        raise OrderRejectedError("Set at least one of Stop-Loss or Target.")
    init_db()
    with _get_conn() as conn:
        pos = conn.execute("SELECT * FROM positions WHERE id = ? AND user_id = ? AND quantity != 0",
                            (position_id, user_id)).fetchone()
        if pos is None:
            raise OrderRejectedError(f"Position #{position_id} not found or already closed.")
        is_long = pos["quantity"] > 0
        avg_price = pos["avg_price"]
        if sl_price is not None:
            if is_long and sl_price >= avg_price:
                raise OrderRejectedError(
                    f"Stop-Loss (₹{sl_price:.2f}) must be BELOW the entry price (₹{avg_price:.2f}) "
                    f"for a long position -- it's meant to trigger on an adverse move."
                )
            if not is_long and sl_price <= avg_price:
                raise OrderRejectedError(
                    f"Stop-Loss (₹{sl_price:.2f}) must be ABOVE the entry price (₹{avg_price:.2f}) "
                    f"for a short position -- it's meant to trigger on an adverse move."
                )
        if target_price is not None:
            if is_long and target_price <= avg_price:
                raise OrderRejectedError(
                    f"Target (₹{target_price:.2f}) must be ABOVE the entry price (₹{avg_price:.2f}) "
                    f"for a long position."
                )
            if not is_long and target_price >= avg_price:
                raise OrderRejectedError(
                    f"Target (₹{target_price:.2f}) must be BELOW the entry price (₹{avg_price:.2f}) "
                    f"for a short position."
                )
        # Cancel any existing active bracket on this position before setting a new one.
        conn.execute(
            "UPDATE sl_target_orders SET status='CANCELLED' WHERE position_id=? AND user_id=? AND status='ACTIVE'",
            (position_id, user_id),
        )
        now = datetime.now().isoformat()
        conn.execute(
            "INSERT INTO sl_target_orders (user_id, position_id, symbol, instrument_type, strike, expiry, "
            "quantity, sl_price, target_price, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'ACTIVE', ?)",
            (user_id, position_id, pos["symbol"], pos["instrument_type"], pos["strike"], pos["expiry"],
             pos["quantity"], sl_price, target_price, now),
        )
    return {"position_id": position_id, "sl_price": sl_price, "target_price": target_price}


def cancel_sl_target(user_id: str, sl_target_id: int) -> None:
    init_db()
    with _get_conn() as conn:
        conn.execute("UPDATE sl_target_orders SET status='CANCELLED' WHERE id=? AND user_id=? AND status='ACTIVE'",
                     (sl_target_id, user_id))


def get_active_sl_targets(user_id: str) -> pd.DataFrame:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute("SELECT * FROM sl_target_orders WHERE user_id=? AND status='ACTIVE' ORDER BY id",
                             (user_id,)).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def check_sl_target_triggers(user_id: str, price_lookup: dict) -> list:
    """
    Checks every ACTIVE SL/target bracket FOR THIS USER against
    `price_lookup` and auto-closes the ENTIRE underlying position (SELL to
    close a long, BUY to cover a short) the instant either level is
    crossed -- direction-aware, so a "Stop-Loss" always means "the adverse
    side" for that position regardless of long/short. Like
    `process_pending_orders`, this is POLLING-based (checked whenever the
    UI calls it, e.g. on autorefresh), not tick-by-tick -- a fill can only
    happen as of the next check, not the exact instant the price crosses.
    A position missing from `price_lookup` this round is simply skipped
    (checked again next call). Returns a list of trigger-result dicts.
    """
    init_db()
    results = []
    with _get_conn() as conn:
        active = conn.execute("SELECT * FROM sl_target_orders WHERE user_id=? AND status='ACTIVE'",
                               (user_id,)).fetchall()
    for bracket in active:
        key = (bracket["symbol"], bracket["instrument_type"], bracket["strike"], bracket["expiry"])
        current_price = price_lookup.get(key)
        if current_price is None:
            continue
        is_long = bracket["quantity"] > 0
        sl_hit = bracket["sl_price"] is not None and (
            (is_long and current_price <= bracket["sl_price"]) or
            (not is_long and current_price >= bracket["sl_price"])
        )
        target_hit = bracket["target_price"] is not None and (
            (is_long and current_price >= bracket["target_price"]) or
            (not is_long and current_price <= bracket["target_price"])
        )
        if not sl_hit and not target_hit:
            continue

        trigger_type = "TRIGGERED_SL" if sl_hit else "TRIGGERED_TARGET"
        try:
            close_result = square_off_position(user_id, bracket["position_id"], current_price)
        except OrderRejectedError as e:
            # Position may have already been manually closed since the bracket was set.
            with _get_conn() as conn:
                conn.execute("UPDATE sl_target_orders SET status='CANCELLED' WHERE id=?", (bracket["id"],))
            results.append({"id": bracket["id"], "symbol": bracket["symbol"], "status": "error", "error": str(e)})
            continue

        now = datetime.now().isoformat()
        with _get_conn() as conn:
            conn.execute("UPDATE sl_target_orders SET status=?, triggered_at=? WHERE id=?",
                         (trigger_type, now, bracket["id"]))
        results.append({
            "id": bracket["id"], "symbol": bracket["symbol"], "instrument_type": bracket["instrument_type"],
            "trigger": "Stop-Loss" if sl_hit else "Target", "fill_price": current_price,
            "close_result": close_result,
        })
    return results


def add_price_alert(user_id: str, symbol: str, condition: str, target_price: float) -> dict:
    """`condition`: 'ABOVE' or 'BELOW'. Standalone alert -- independent of any paper-trading position."""
    if condition not in ("ABOVE", "BELOW"):
        raise OrderRejectedError("Condition must be 'ABOVE' or 'BELOW'.")
    if target_price <= 0:
        raise OrderRejectedError("Target price must be greater than zero.")
    init_db()
    now = datetime.now().isoformat()
    with _get_conn() as conn:
        cursor = conn.execute(
            "INSERT INTO price_alerts (user_id, symbol, condition, target_price, status, created_at) "
            "VALUES (?, ?, ?, ?, 'ACTIVE', ?)",
            (user_id, symbol, condition, target_price, now),
        )
        alert_id = cursor.lastrowid
    return {"id": alert_id, "symbol": symbol, "condition": condition, "target_price": target_price}


def cancel_price_alert(user_id: str, alert_id: int) -> None:
    init_db()
    with _get_conn() as conn:
        conn.execute("UPDATE price_alerts SET status='CANCELLED' WHERE id=? AND user_id=? AND status='ACTIVE'",
                     (alert_id, user_id))


def get_active_price_alerts(user_id: str) -> pd.DataFrame:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute("SELECT * FROM price_alerts WHERE user_id=? AND status='ACTIVE' ORDER BY id",
                             (user_id,)).fetchall()
    return pd.DataFrame([dict(r) for r in rows])


def check_price_alerts(user_id: str, spot_lookup: dict) -> list:
    """
    Checks every ACTIVE price alert FOR THIS USER against `spot_lookup`
    ({symbol: price}). Polling-based, same caveat as
    `check_sl_target_triggers`. Returns a list of triggered-alert dicts
    (does NOT send any notification itself -- see modules/alerts.py for
    that; this function only detects and marks triggers, keeping
    notification delivery a separate concern).
    """
    init_db()
    results = []
    with _get_conn() as conn:
        active = conn.execute("SELECT * FROM price_alerts WHERE user_id=? AND status='ACTIVE'",
                               (user_id,)).fetchall()
    for alert in active:
        current_price = spot_lookup.get(alert["symbol"])
        if current_price is None:
            continue
        hit = (alert["condition"] == "ABOVE" and current_price >= alert["target_price"]) or \
              (alert["condition"] == "BELOW" and current_price <= alert["target_price"])
        if not hit:
            continue
        now = datetime.now().isoformat()
        with _get_conn() as conn:
            conn.execute("UPDATE price_alerts SET status='TRIGGERED', triggered_at=? WHERE id=?",
                         (now, alert["id"]))
        results.append({
            "id": alert["id"], "symbol": alert["symbol"], "condition": alert["condition"],
            "target_price": alert["target_price"], "current_price": current_price,
        })
    return results


def process_pending_orders(user_id: str, price_lookup: dict) -> list:
    """
    Check every PENDING limit order against current prices in
    `price_lookup` (same key format as `portfolio_summary`:
    (symbol, instrument_type, strike, expiry) -> current price) and execute
    any whose trigger condition is met:
        - BUY LIMIT fills when current price <= limit_price
        - SELL LIMIT fills when current price >= limit_price
    A contract missing from `price_lookup` is simply skipped this round
    (checked again on the next call) rather than treated as an error.
    Returns a list of fill-result dicts for orders executed this call.
    """
    init_db()
    filled = []
    with _get_conn() as conn:
        pending = conn.execute("SELECT * FROM orders WHERE user_id = ? AND status = 'PENDING'",
                                (user_id,)).fetchall()
        for order in pending:
            key = (order["symbol"], order["instrument_type"], order["strike"], order["expiry"])
            current_price = price_lookup.get(key)
            if current_price is None:
                continue

            triggered = (
                (order["transaction_type"] == "BUY" and current_price <= order["limit_price"])
                or (order["transaction_type"] == "SELL" and current_price >= order["limit_price"])
            )
            if not triggered:
                continue

            total_units = order["quantity"] * order["lot_size"]
            try:
                order_value, charges = _execute_fill(
                    conn, user_id, order["symbol"], order["instrument_type"], order["strike"], order["expiry"],
                    order["transaction_type"], total_units, current_price, order["lot_size"],
                    strategy_tag=order["strategy_tag"] if "strategy_tag" in order.keys() else None,
                )
            except OrderRejectedError:
                # e.g. funds became insufficient since the limit order was placed -- leave PENDING.
                continue

            now = datetime.now().isoformat()
            conn.execute(
                "UPDATE orders SET status='COMPLETE', price=?, charges=?, filled_at=? WHERE id=?",
                (current_price, charges, now, order["id"]),
            )
            filled.append({
                "symbol": order["symbol"], "instrument_type": order["instrument_type"],
                "transaction_type": order["transaction_type"], "fill_price": current_price,
                "quantity": order["quantity"],
            })
    return filled


def cancel_order(user_id: str, order_id: int) -> bool:
    """Cancel a PENDING limit order. Returns False if it was already filled/cancelled."""
    init_db()
    with _get_conn() as conn:
        row = conn.execute("SELECT status FROM orders WHERE id = ? AND user_id = ?", (order_id, user_id)).fetchone()
        if row is None or row["status"] != "PENDING":
            return False
        conn.execute("UPDATE orders SET status = 'CANCELLED' WHERE id = ? AND user_id = ?", (order_id, user_id))
    return True


def place_multi_leg_order(user_id: str, symbol: str, expiry: str, legs: list, lots: int, lot_size: int,
                           strategy_label: str, spot_price: Optional[float] = None) -> dict:
    """
    Atomically places every leg of a multi-leg options strategy (each leg:
    {option_type, action, strike, ltp}) as MARKET orders, all sharing one
    auto-generated strategy_tag so they show up grouped in the Strategy
    Book. Supports mixed BUY/SELL combos (e.g. an Iron Condor, Bull Call
    Spread, or Short Strangle) now that the engine supports writing --
    `spot_price` is REQUIRED whenever any leg is SELL, to price the
    combo's margin.

    MARGIN ALLOCATION: the combo's TRUE margin (via
    `margin_engine.compute_strategy_margin` on ALL legs together, which
    correctly nets a defined-risk spread's protective long leg against its
    short leg) is split across just the SHORT legs, proportional to each
    short leg's own standalone naked-margin weight -- an approximation
    (there's no single "correct" way to attribute one combo-level number
    back to individual legs when they later might close independently),
    but it means a defined-risk combo like an Iron Condor blocks margin
    close to its real max loss, NOT the (far larger) sum of each short
    leg's naked margin computed in isolation.

    ATOMICITY: pre-flight cash/margin check before placing anything (fails
    fast in the common case). If a leg still fails mid-batch, every
    already-filled leg from THIS batch is immediately reversed -- a BUY
    leg via an offsetting SELL, a SELL(write) leg via an offsetting BUY
    (cover) -- not a full square-off, so a leg that topped up an
    already-existing position only has its newly-added units reversed.
    """
    if any(leg.get("ltp") is None or leg.get("strike") is None for leg in legs):
        raise OrderRejectedError(
            "One or more legs has no live strike/price available right now -- refresh the "
            "option chain and try again."
        )
    short_legs = [leg for leg in legs if leg["action"] == "SELL"]
    if short_legs and (spot_price is None or spot_price <= 0):
        raise OrderRejectedError(
            "This strategy includes a SELL/write leg -- spot_price is required to price its margin."
        )

    # Combo-level margin, and its proportional allocation across just the short legs.
    per_leg_margin_override = {}
    combo_margin_required = 0.0
    if short_legs:
        combo_result = margin_mod.compute_strategy_margin(legs, spot_price, lot_size, lots)
        combo_margin_required = combo_result["margin_required"]
        naive_margins = []
        for leg in short_legs:
            naive = margin_mod.compute_strategy_margin([leg], spot_price, lot_size, lots)["margin_required"]
            naive_margins.append(naive)
        total_naive = sum(naive_margins) or 1.0
        for leg, naive in zip(short_legs, naive_margins):
            key = (leg["option_type"], leg["strike"])
            per_leg_margin_override[key] = combo_margin_required * (naive / total_naive)

    # Pre-flight check -- deliberately conservative (ignores the premium credit from short
    # legs as an offset) so it fails fast in the common "clearly not enough capital" case;
    # each leg's own place_order call is still the authoritative, precise check.
    est_buy_cost = sum(
        leg["ltp"] * lots * lot_size + compute_charges(leg["ltp"] * lots * lot_size, leg["option_type"], "BUY")
        for leg in legs if leg["action"] == "BUY"
    )
    account = get_account(user_id)
    if est_buy_cost + combo_margin_required > account["cash_balance"] + 1e-6:
        raise OrderRejectedError(
            f"Estimated strategy requirement (₹{est_buy_cost + combo_margin_required:,.2f} -- long-leg "
            f"cost + combo margin) exceeds available cash (₹{account['cash_balance']:,.2f}). "
            f"No legs were placed."
        )

    strategy_tag = f"{strategy_label} #{datetime.now().strftime('%H%M%S')}-{uuid.uuid4().hex[:6]}"
    filled_legs = []
    try:
        for leg in legs:
            key = (leg["option_type"], leg["strike"])
            r = place_order(
                symbol, user_id, leg["action"], lots, leg["ltp"], instrument_type=leg["option_type"],
                strike=leg["strike"], expiry=expiry, order_type="MARKET",
                lot_size_override=lot_size, strategy_tag=strategy_tag,
                allow_short=(leg["action"] == "SELL"), spot_price=spot_price,
                margin_override=per_leg_margin_override.get(key),
            )
            filled_legs.append((leg, r))
    except OrderRejectedError as original_error:
        rollback_failures = []
        for leg, _ in filled_legs:
            reverse_action = "SELL" if leg["action"] == "BUY" else "BUY"
            try:
                place_order(
                    symbol, user_id, reverse_action, lots, leg["ltp"], instrument_type=leg["option_type"],
                    strike=leg["strike"], expiry=expiry, order_type="MARKET", lot_size_override=lot_size,
                )
            except Exception as rollback_error:  # noqa: BLE001 -- best-effort; surface the original error either way
                rollback_failures.append(f"{leg['option_type']} {leg['strike']}: {rollback_error}")
        rollback_note = (" All filled legs were reversed." if not rollback_failures else
                          f" WARNING: could not fully reverse: {'; '.join(rollback_failures)} "
                          f"-- check Open Positions manually.")
        raise OrderRejectedError(
            f"Strategy execution failed after {len(filled_legs)}/{len(legs)} leg(s) filled: "
            f"{original_error}.{rollback_note}"
        ) from original_error

    total_cost = sum(
        (r["order_value"] + r["charges"]) if leg["action"] == "BUY" else -(r["order_value"] - r["charges"])
        for leg, r in filled_legs
    )
    return {
        "strategy_tag": strategy_tag, "legs_filled": len(filled_legs), "total_cost": total_cost,
        "combo_margin_required": combo_margin_required,
        "legs": [{"option_type": leg["option_type"], "strike": leg["strike"], "action": leg["action"],
                  "price": leg["ltp"]} for leg, _ in filled_legs],
    }


def square_off_position(user_id: str, position_id: int, price: float) -> dict:
    """
    Close a single open position by its `positions.id`, at the given live
    price -- the per-position equivalent of `square_off_all`. Works for
    BOTH long (SELL to close) and short/written (BUY to cover) positions --
    direction is inferred from the sign of the stored quantity, not
    hardcoded. Raises OrderRejectedError (via place_order) if the position
    is missing or the price is invalid; callers should catch that the same
    way they already do for square_off_all's per-item "error" status.
    """
    init_db()
    with _get_conn() as conn:
        row = conn.execute("SELECT * FROM positions WHERE id = ? AND user_id = ? AND quantity != 0",
                            (position_id, user_id)).fetchone()
    if row is None:
        raise OrderRejectedError(f"Position #{position_id} not found or already closed.")
    pos = dict(row)
    stored_lot_size = int(pos["lot_size"]) if pos["lot_size"] else 1
    lots_or_shares = int(abs(pos["quantity"]) / stored_lot_size) if stored_lot_size else int(abs(pos["quantity"]))
    strike_key = None if pos["strike"] is None or pd.isna(pos["strike"]) else pos["strike"]
    expiry_key = pos["expiry"] if pos["expiry"] else None
    closing_side = "BUY" if pos["quantity"] < 0 else "SELL"   # cover a short, or sell a long
    return place_order(
        pos["symbol"], user_id, closing_side, lots_or_shares, price, instrument_type=pos["instrument_type"],
        strike=strike_key, expiry=expiry_key, order_type="MARKET",
        # CRITICAL: reuse the exact lot_size the position was opened with (see
        # the same note in square_off_all) so total_units matches the held quantity.
        lot_size_override=stored_lot_size,
    )


def square_off_all(user_id: str, price_lookup: dict) -> list:
    """
    Close every open position (long AND short) FOR THIS USER at the price
    supplied in `price_lookup` (same key format as elsewhere) -- SELL to
    close a long, BUY to cover a short, direction inferred per-position.
    Positions with no available price are skipped (not force-closed at a
    stale/avg price) and reported back so the UI can tell the user which
    ones couldn't be squared off this round. Returns a list of
    per-position result dicts.
    """
    positions_df = get_positions(user_id)
    results = []
    for _, pos in positions_df.iterrows():
        strike_key = None if pd.isna(pos["strike"]) else pos["strike"]
        expiry_key = None if pd.isna(pos["expiry"]) else pos["expiry"]
        key = (pos["symbol"], pos["instrument_type"], strike_key, expiry_key)
        price = price_lookup.get(key)
        if price is None:
            results.append({"symbol": pos["symbol"], "instrument_type": pos["instrument_type"],
                             "status": "skipped_no_price"})
            continue
        stored_lot_size = int(pos["lot_size"]) if pos["lot_size"] else 1
        lots_or_shares = int(abs(pos["quantity"]) / stored_lot_size) if stored_lot_size else int(abs(pos["quantity"]))
        closing_side = "BUY" if pos["quantity"] < 0 else "SELL"
        try:
            r = place_order(
                pos["symbol"], user_id, closing_side, lots_or_shares, price, instrument_type=pos["instrument_type"],
                strike=strike_key, expiry=expiry_key, order_type="MARKET",
                # CRITICAL: must reuse the exact lot_size the position was opened
                # with (not re-derive it), or total_units won't match the held
                # quantity and the close will fail or be sized wrong.
                lot_size_override=stored_lot_size,
            )
            results.append({**r, "status": "closed"})
        except OrderRejectedError as e:
            results.append({"symbol": pos["symbol"], "instrument_type": pos["instrument_type"],
                             "status": "error", "error": str(e)})
    return results


def portfolio_summary(user_id: str, price_lookup: dict) -> dict:
    """
    Compute mark-to-market portfolio value and P&L.

    `price_lookup` maps a position key -> current price:
        key = (symbol, instrument_type, strike, expiry)
    Positions not found in `price_lookup` fall back to their average price
    (i.e. assumed flat / zero unrealized P&L) rather than crashing, since
    live prices may be temporarily unavailable (market closed, API hiccup).
    """
    account = get_account(user_id)
    positions_df = get_positions(user_id)
    realized_df = get_realized_pnl_log(user_id, limit=10_000)

    total_realized_pnl = float(realized_df["pnl"].sum()) if not realized_df.empty else 0.0

    market_value = 0.0
    total_unrealized_pnl = 0.0
    enriched_positions = []
    if not positions_df.empty:
        for _, pos in positions_df.iterrows():
            # pandas reads SQL NULL back as NaN (not None), so normalize before
            # building the lookup key -- otherwise equity positions (which store
            # NULL strike/expiry) never match a caller's `(symbol, 'EQ', None, None)` key.
            strike_key = None if pd.isna(pos["strike"]) else pos["strike"]
            expiry_key = None if pd.isna(pos["expiry"]) else pos["expiry"]
            key = (pos["symbol"], pos["instrument_type"], strike_key, expiry_key)
            current_price = price_lookup.get(key, pos["avg_price"])
            # market_value: for a LONG (margin_blocked=0, qty>0) this is just current_price*qty,
            # same as always. For a SHORT (qty<0), current_price*qty alone is NOT what the position
            # is worth to the trader -- margin_blocked is real collateral that comes back on closing,
            # and the "notional" current_price*qty term correctly nets against that margin only when
            # summed together. Verified against a direct cash-if-closed-right-now simulation during
            # testing: cash_balance + sum(current_price*qty + margin_blocked) == what cash_balance
            # would actually become if every position were closed at these prices right now. For
            # margin_blocked=0 (every long, and any short with no margin recorded), this reduces
            # exactly to the original current_price*qty formula, so nothing changes for longs.
            margin_blocked = pos.get("margin_blocked", 0.0) or 0.0
            pos_market_value = current_price * pos["quantity"] + margin_blocked
            pos_unrealized = (current_price - pos["avg_price"]) * pos["quantity"]
            market_value += pos_market_value
            total_unrealized_pnl += pos_unrealized
            enriched_positions.append({
                **pos.to_dict(),
                "current_price": current_price,
                "market_value": pos_market_value,
                "unrealized_pnl": pos_unrealized,
                "unrealized_pnl_pct": (pos_unrealized / abs(pos["avg_price"] * pos["quantity"]) * 100)
                if pos["avg_price"] * pos["quantity"] else 0.0,
            })

    total_portfolio_value = account["cash_balance"] + market_value
    total_pnl = total_portfolio_value - account["initial_capital"]
    total_pnl_pct = (total_pnl / account["initial_capital"] * 100) if account["initial_capital"] else 0.0

    return {
        "cash_balance": account["cash_balance"],
        "initial_capital": account["initial_capital"],
        "market_value": market_value,
        "total_portfolio_value": total_portfolio_value,
        "total_realized_pnl": total_realized_pnl,
        "total_unrealized_pnl": total_unrealized_pnl,
        "total_pnl": total_pnl,
        "total_pnl_pct": total_pnl_pct,
        "positions": pd.DataFrame(enriched_positions) if enriched_positions else pd.DataFrame(),
    }


def strategy_book(user_id: str, price_lookup: dict) -> pd.DataFrame:
    """
    Groups open positions by `strategy_tag` (positions with no tag are
    grouped under "Untagged") and returns one row per strategy with combined
    leg count, net market value, and net unrealized P&L -- e.g. all four
    legs of an Iron Condor tagged "IC-NIFTY-27AUG" roll up into a single
    strategy-level P&L instead of four disconnected position rows.
    """
    positions_df = get_positions(user_id)
    if positions_df.empty:
        return pd.DataFrame(columns=["strategy_tag", "n_legs", "market_value", "unrealized_pnl"])

    rows = []
    for _, pos in positions_df.iterrows():
        strike_key = None if pd.isna(pos["strike"]) else pos["strike"]
        expiry_key = None if pd.isna(pos["expiry"]) else pos["expiry"]
        key = (pos["symbol"], pos["instrument_type"], strike_key, expiry_key)
        current_price = price_lookup.get(key, pos["avg_price"])
        rows.append({
            "strategy_tag": pos["strategy_tag"] if pos.get("strategy_tag") else "Untagged",
            "symbol": pos["symbol"], "instrument_type": pos["instrument_type"],
            "market_value": current_price * pos["quantity"],
            "unrealized_pnl": (current_price - pos["avg_price"]) * pos["quantity"],
        })
    legs_df = pd.DataFrame(rows)
    grouped = legs_df.groupby("strategy_tag").agg(
        n_legs=("symbol", "count"),
        market_value=("market_value", "sum"),
        unrealized_pnl=("unrealized_pnl", "sum"),
    ).reset_index().sort_values("strategy_tag")
    return grouped


def get_symbol_exposure_limits(user_id: str) -> dict:
    """Returns {symbol: limit_inr} for every symbol this user has set a custom notional exposure limit for."""
    init_db()
    with _get_conn() as conn:
        rows = conn.execute("SELECT symbol, limit_inr FROM symbol_exposure_limits WHERE user_id = ?",
                             (user_id,)).fetchall()
    return {r["symbol"]: r["limit_inr"] for r in rows}


def set_symbol_exposure_limit(user_id: str, symbol: str, limit_inr: float) -> None:
    """Sets (or updates) a custom per-symbol notional exposure limit, in rupees, for this user."""
    init_db()
    with _get_conn() as conn:
        conn.execute(
            "INSERT INTO symbol_exposure_limits (user_id, symbol, limit_inr) VALUES (?, ?, ?) "
            "ON CONFLICT(user_id, symbol) DO UPDATE SET limit_inr = excluded.limit_inr",
            (user_id, symbol, limit_inr),
        )


def delete_symbol_exposure_limit(user_id: str, symbol: str) -> None:
    init_db()
    with _get_conn() as conn:
        conn.execute("DELETE FROM symbol_exposure_limits WHERE user_id = ? AND symbol = ?", (user_id, symbol))


def record_snapshot(user_id: str, total_portfolio_value: float, cash_balance: float, market_value: float) -> None:
    """Append one point to this user's portfolio equity curve. Called on each live paper-trading render."""
    init_db()
    with _get_conn() as conn:
        conn.execute(
            "INSERT INTO portfolio_snapshots (user_id, timestamp, total_portfolio_value, cash_balance, market_value) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, datetime.now().isoformat(), total_portfolio_value, cash_balance, market_value),
        )


def record_position_marks(user_id: str, price_lookup: dict, source: str = "app_live") -> None:
    """Persist the latest mark for every open position so a server-side EOD job can
    value accounts even when the user is not logged in at market close.
    Only valid positive prices are stored."""
    positions = get_positions(user_id)
    if positions.empty:
        return
    now = datetime.now().isoformat()
    with _get_conn() as conn:
        for _, pos in positions.iterrows():
            strike = None if pd.isna(pos["strike"]) else float(pos["strike"])
            expiry = None if pd.isna(pos["expiry"]) else str(pos["expiry"])
            key = (pos["symbol"], pos["instrument_type"], strike, expiry)
            price = price_lookup.get(key)
            if price is None or float(price) <= 0:
                continue
            conn.execute(
                "DELETE FROM position_marks WHERE user_id=? AND symbol=? AND instrument_type=? "
                "AND ((strike IS NULL AND ? IS NULL) OR strike=?) "
                "AND ((expiry IS NULL AND ? IS NULL) OR expiry=?)",
                (user_id, pos["symbol"], pos["instrument_type"], strike, strike, expiry, expiry),
            )
            conn.execute(
                "INSERT INTO position_marks(user_id,symbol,instrument_type,strike,expiry,price,observed_at,source) "
                "VALUES(?,?,?,?,?,?,?,?)",
                (user_id, pos["symbol"], pos["instrument_type"], strike, expiry, float(price), now, source),
            )

def get_latest_position_marks(user_id: str) -> dict:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute("SELECT * FROM position_marks WHERE user_id = ?", (user_id,)).fetchall()
    return {
        (r["symbol"], r["instrument_type"], r["strike"], r["expiry"]): {
            "price": float(r["price"]), "observed_at": r["observed_at"], "source": r["source"]
        } for r in rows
    }

def list_user_ids() -> list[str]:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute("SELECT user_id FROM account ORDER BY user_id").fetchall()
    return [str(r["user_id"]) for r in rows]

def record_eod_snapshot(user_id: str, trade_date: str, total_portfolio_value: float,
                        cash_balance: float, market_value: float, daily_pnl: float,
                        daily_pnl_pct: float, mark_quality: str, source: str = "server_scheduler") -> bool:
    """Write exactly one official server-side close snapshot per user/day."""
    init_db()
    with _get_conn() as conn:
        cur = conn.execute(
            "INSERT OR IGNORE INTO eod_snapshots "
            "(user_id,trade_date,timestamp,total_portfolio_value,cash_balance,market_value,daily_pnl,daily_pnl_pct,mark_quality,source) "
            "VALUES(?,?,?,?,?,?,?,?,?,?)",
            (user_id, trade_date, datetime.now().isoformat(), float(total_portfolio_value), float(cash_balance),
             float(market_value), float(daily_pnl), float(daily_pnl_pct), mark_quality, source),
        )
        return cur.rowcount == 1

def get_daily_pnl_history(user_id: str, limit: int = 90) -> pd.DataFrame:
    """Return official server-side end-of-day P&L history.

    If no server EOD job has run yet, fall back to observed snapshots for backwards
    compatibility. Official rows are never fabricated by the UI.
    """
    init_db()
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT trade_date AS date, total_portfolio_value AS close_value, daily_pnl, daily_pnl_pct, mark_quality, source "
            "FROM eod_snapshots WHERE user_id = ? ORDER BY trade_date DESC LIMIT ?", (user_id, limit)
        ).fetchall()
    if rows:
        return pd.DataFrame([dict(r) for r in rows]).sort_values("date").reset_index(drop=True)
    df = get_snapshot_history(user_id, limit=max(limit * 20, 2000))
    if df.empty:
        return pd.DataFrame(columns=["date", "close_value", "daily_pnl", "daily_pnl_pct"])
    df["date"] = df["timestamp"].dt.tz_localize(None).dt.date
    daily = df.sort_values("timestamp").groupby("date", as_index=False).tail(1).sort_values("date").reset_index(drop=True)
    daily["daily_pnl"] = daily["total_portfolio_value"].diff()
    if not daily.empty:
        daily.loc[0, "daily_pnl"] = daily.loc[0, "total_portfolio_value"] - get_account(user_id)["initial_capital"]
    daily["prior_value"] = daily["total_portfolio_value"].shift(1)
    if not daily.empty:
        daily.loc[0, "prior_value"] = get_account(user_id)["initial_capital"]
    daily["daily_pnl_pct"] = (daily["daily_pnl"] / daily["prior_value"].replace(0, pd.NA) * 100).fillna(0.0)
    return daily.tail(limit)[["date", "total_portfolio_value", "daily_pnl", "daily_pnl_pct"]].rename(columns={"total_portfolio_value": "close_value"})

def get_snapshot_history(user_id: str, limit: int = 2000) -> pd.DataFrame:
    init_db()
    with _get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM portfolio_snapshots WHERE user_id = ? ORDER BY id DESC LIMIT ?", (user_id, limit)
        ).fetchall()
    df = pd.DataFrame([dict(r) for r in rows])
    if not df.empty:
        df["timestamp"] = pd.to_datetime(df["timestamp"])
        df = df.sort_values("timestamp").reset_index(drop=True)
    return df
