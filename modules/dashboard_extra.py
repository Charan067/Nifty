"""
modules/dashboard_extra.py
============================
Streamlit UI renderers for the three newer tabs:
    1. Paper Trading  -- simulated equity + options trading, ₹1,00,000 virtual capital
    2. AI Stock Screener -- composite quant ranking across the universe
    3. Upcoming Results & Estimates -- analyst EPS/revenue estimates + sector outlook

Kept out of app.py to keep that file readable as a page-layout script.
Each `render_*_tab` function is self-contained and only needs to be called
inside a `with tabs[i]:` block.
"""

from __future__ import annotations

from datetime import date, datetime

import numpy as np
import pandas as pd
import streamlit as st

from config import ALL_STOCKS, NIFTY_50, SENSEX_30, SETTINGS, CHARGE_RATES, FNO_STOCKS, FNO_INDICES, \
    FNO_STOCKS_LAST_VERIFIED, RISK_LIMITS
from modules import data_fetcher as df_fetch
from modules import indicators as ind
from modules import paper_trading as pt
from modules import options_chain as oc
from modules import ai_screener as ai
from modules import ai_model as aim
from modules import earnings_estimates as est
from modules import valuation_mismatch as vm
from modules import ui_helpers as ui
from modules import volatility as ind_vol
from modules import risk_engine as rk
from modules import greeks as gk
from modules import strategies as strat
from modules import earnings_straddle_screener as ess
from modules import margin_engine as margin_mod
from modules import rule_strategy_backtester as rsb
from modules import alerts as alerts_mod


def _reset_price_callback(key: str, live_default: float) -> None:
    """on_click callback: safe to write session_state here because Streamlit
    runs on_click callbacks BEFORE the widget with this key is re-instantiated
    on the resulting rerun (writing to it directly in the main script body,
    after the widget already rendered this run, would raise an exception)."""
    st.session_state[key] = float(live_default) if live_default else 0.01


def _live_price_input(label: str, key: str, live_default: float, context: str) -> float:
    """
    A price st.number_input that correctly tracks a moving live default,
    working around a common Streamlit gotcha: once a widget's `key` has a
    value in session_state, Streamlit ignores the `value=` argument on
    every subsequent rerun and keeps showing whatever was first stored --
    so a naively-written price field silently freezes at the price it had
    the very first time it rendered (e.g. your first trade on a stock),
    even as the live price moves on later visits.

    Fix: track what `context` (e.g. "RELIANCE|EQ|MARKET|BUY") the stored
    value was last seeded for. If it changes -- different stock, different
    side, different order type -- we reset to the fresh live default
    before the widget renders. A small 🔄 button lets you pull the current
    live price on demand even when the context hasn't changed (e.g. same
    stock, but time has passed and the price has moved).
    """
    context_key = f"{key}__context"
    if st.session_state.get(context_key) != context:
        st.session_state[key] = float(live_default) if live_default else 0.01
        st.session_state[context_key] = context

    col_input, col_refresh = st.columns([5, 1])
    with col_input:
        value = st.number_input(label, min_value=0.01, step=0.05, key=key)
    with col_refresh:
        st.markdown("<div style='height: 1.9rem'></div>", unsafe_allow_html=True)  # align button with input
        st.button("🔄", key=f"{key}__refresh_btn", help="Reset to current live price",
                  on_click=_reset_price_callback, args=(key, live_default))
    return value


# ==========================================================================
# TAB 1: PAPER TRADING
# ==========================================================================
def _build_price_lookup(positions_df: pd.DataFrame, use_kite: bool) -> dict:
    """Mark-to-market price lookup for every open position (equity + options)."""
    price_lookup = {}
    if positions_df.empty:
        return price_lookup

    for _, pos in positions_df.iterrows():
        symbol, itype = pos["symbol"], pos["instrument_type"]
        strike = None if pd.isna(pos["strike"]) else pos["strike"]
        expiry = None if pd.isna(pos["expiry"]) else pos["expiry"]
        key = (symbol, itype, strike, expiry)

        if itype == "EQ":
            quote = df_fetch.get_live_quote(symbol, use_kite)
            if quote.get("cmp"):
                price_lookup[key] = quote["cmp"]
        else:
            ltp = oc.get_option_ltp(symbol, itype, strike, expiry) if oc.is_options_available() else None
            if ltp is not None:
                price_lookup[key] = ltp
            # else: falls back to avg_price inside portfolio_summary (flat P&L) --
            # this happens if Kite isn't connected or the contract has gone stale.
    return price_lookup


def _build_spot_and_hv_lookup(positions_df: pd.DataFrame, use_kite: bool) -> tuple:
    """
    For every unique UNDERLYING symbol referenced in `positions_df` (equity
    symbol itself for EQ rows, the underlying index/stock symbol for CE/PE
    rows), builds:
        spot_lookup: {symbol -> current spot price}
        hv_lookup:   {symbol -> annualized historical volatility as a
                      FRACTION (0.18 = 18%), from ~20-day daily log returns}
    Indices (NIFTY, BANKNIFTY, etc, per config.FNO_INDICES) need a separate
    code path from stocks since they don't have a plain NSE equity ticker.
    Used by the Risk & Portfolio tab to feed modules/risk_engine.py.
    """
    spot_lookup, hv_lookup = {}, {}
    if positions_df.empty:
        return spot_lookup, hv_lookup

    for symbol in positions_df["symbol"].unique():
        if symbol in FNO_INDICES:
            spot_quote = df_fetch.get_index_spot_quote(symbol, use_kite)
            spot_lookup[symbol] = spot_quote.get("cmp")
            hv_lookup[symbol] = _index_historical_vol(symbol)
        else:
            quote = df_fetch.get_live_quote(symbol, use_kite)
            spot_lookup[symbol] = quote.get("cmp")
            hist = df_fetch.get_historical_candles(symbol, "Daily", use_kite)
            if not hist.empty and len(hist) > 20:
                hv_series = ind_vol.historical_volatility(hist["close"], period=20)
                last_hv = hv_series.dropna().iloc[-1] if not hv_series.dropna().empty else None
                hv_lookup[symbol] = (last_hv / 100.0) if last_hv else 0.25
            else:
                hv_lookup[symbol] = 0.25  # generic fallback if history is unavailable
    return spot_lookup, hv_lookup


@st.cache_data(ttl=SETTINGS.HISTORICAL_CACHE_TTL, show_spinner=False)
def _index_historical_vol(index_symbol: str) -> float:
    """
    Annualized historical volatility (fraction, e.g. 0.13 = 13%) for an
    index underlying, via its yfinance ticker (config.FNO_INDICES) since
    indices don't resolve through the plain-equity `yf_ticker()` helper.
    Falls back to 0.15 (a generic index-vol ballpark) if the fetch fails.
    """
    yf_tkr = FNO_INDICES.get(index_symbol, {}).get("yf_ticker")
    if not yf_tkr:
        return 0.15
    try:
        import yfinance as yf
        hist = yf.Ticker(yf_tkr).history(period="3mo", interval="1d", auto_adjust=False)
        if hist.empty or len(hist) < 20:
            return 0.15
        hv_series = ind_vol.historical_volatility(hist["Close"], period=20)
        last_hv = hv_series.dropna().iloc[-1] if not hv_series.dropna().empty else None
        return (last_hv / 100.0) if last_hv else 0.15
    except Exception:  # noqa: BLE001
        return 0.15


def _render_strategy_builder(user_id: str, opt_symbol: str, expiry_choice, chain_df: pd.DataFrame,
                              spot_price: float) -> None:
    """
    Pick a named multi-leg strategy for `opt_symbol`; strikes are resolved
    live off `chain_df` relative to `spot_price` (see modules/strategies.py).
    Executable (all-BUY) strategies get a single "Execute All Legs" button
    that places every leg atomically via paper_trading.place_multi_leg_order.
    Strategies needing a written/short leg are shown strikes-only, with
    execution disabled -- this paper engine is long-only for now.
    """
    executable_keys = [k for k, v in strat.STRATEGIES.items() if v["executable"]]
    preview_keys = [k for k, v in strat.STRATEGIES.items() if not v["executable"]]

    strategy_key = st.selectbox(
        "Strategy", executable_keys + preview_keys, key="pt_strategy_key",
        format_func=lambda k: f"{'✅' if strat.STRATEGIES[k]['executable'] else '🔒'} "
                               f"{strat.STRATEGIES[k]['label']} — {strat.STRATEGIES[k]['category']}",
    )
    spec = strat.STRATEGIES[strategy_key]
    st.caption(spec["description"])

    if spec.get("requires_equity_holding"):
        equity_positions = pt.get_positions(user_id)
        held = equity_positions[
            (equity_positions["symbol"] == opt_symbol) & (equity_positions["instrument_type"] == "EQ")
        ] if not equity_positions.empty else pd.DataFrame()
        if held.empty:
            st.warning(f"⚠️ This strategy is normally paired with shares you already hold, but you "
                       f"have no open {opt_symbol} equity position in Paper Trading right now. "
                       f"You can still preview/place it standalone, but it won't actually be 'covered'.")
        else:
            st.caption(f"📌 You currently hold {int(held.iloc[0]['quantity'])} {opt_symbol} shares.")

    resolved_legs = strat.resolve_strategy_legs(strategy_key, chain_df, spot_price)
    liquidity_results = strat.check_strategy_liquidity(
        resolved_legs, chain_df, min_oi=SETTINGS.OPTION_MIN_OI, max_spread_ratio=SETTINGS.OPTION_MAX_SPREAD_RATIO,
    )
    liquidity_by_leg = {(r["option_type"], r["strike"]): r for r in liquidity_results}
    legs_display = pd.DataFrame([{
        "Action": leg["action"], "Type": leg["option_type"],
        "Strike": leg["strike"] if leg["strike"] is not None else "N/A",
        "LTP": ui.format_inr(leg["ltp"]) if leg["ltp"] is not None else "N/A (no live quote)",
        "Liquidity": ("🟢 " if liquidity_by_leg.get((leg["option_type"], leg["strike"]), {}).get("passes")
                       else "🔴 ") + liquidity_by_leg.get((leg["option_type"], leg["strike"]), {}).get("reason", "N/A")
        if leg["strike"] is not None else "N/A",
    } for leg in resolved_legs])
    st.dataframe(legs_display, use_container_width=True, hide_index=True)
    illiquid_legs = [r for r in liquidity_results if not r["passes"]]
    if illiquid_legs:
        st.warning(
            f"⚠️ {len(illiquid_legs)} leg(s) fail the liquidity check (min OI {SETTINGS.OPTION_MIN_OI:,}, "
            f"max spread {SETTINGS.OPTION_MAX_SPREAD_RATIO*100:.0f}%). You can still execute, but a thin "
            f"leg's live LTP may not be what you actually get filled at -- wide slippage risk."
        )

    live_lot_size = chain_df["lot_size"].dropna().iloc[0] if chain_df["lot_size"].notna().any() else None
    lot_size = int(live_lot_size) if live_lot_size else pt.get_lot_size(opt_symbol, resolved_legs[0]["option_type"])

    premium = strat.net_premium(resolved_legs)
    strat_lots = st.number_input("Quantity (lots, applied to every leg)", min_value=1, value=1, step=1,
                                  key="pt_strategy_lots")

    if premium is None:
        st.error("⚠️ One or more legs has no live price right now -- can't compute net premium. "
                 "Try refreshing (change expiry/strike window) or pick a more liquid underlying.")
    else:
        total_units = strat_lots * lot_size
        net_label = "Net Debit (cost)" if premium >= 0 else "Net Credit (received)"
        pc1, pc2, pc3 = st.columns(3)
        pc1.metric(net_label + " / unit", ui.format_inr(abs(premium)))
        pc1.caption(f"{lot_size} units/lot x {strat_lots} lot(s) = {total_units} total units")
        pc2.metric("Total " + net_label, ui.format_inr(abs(premium) * total_units))

        has_short_leg = any(leg["action"] == "SELL" for leg in resolved_legs)
        margin_info = None
        if has_short_leg:
            margin_info = margin_mod.compute_strategy_margin(resolved_legs, spot_price, lot_size, strat_lots)
            pc3.metric("Margin Required", ui.format_inr(margin_info["margin_required"]),
                       help="Payoff-scan approximation, not real broker SPAN -- see modules/margin_engine.py. "
                            "Defined-risk combos (spreads, condors) get margin close to actual max loss; "
                            "naked/undefined-risk legs get a scenario-scanned worst-case-in-range figure.")
            if not margin_info["is_defined_risk"]:
                st.caption("⚠️ Undefined risk: at least one leg is a naked write with no offsetting long "
                           "leg. Loss is not capped -- the margin above is a scenario-scanned approximation, "
                           "not a hard ceiling on what you could lose.")
        else:
            pc3.metric("Max Loss (if held to worthless)", ui.format_inr(abs(premium) * total_units),
                       help="For an all-long strategy, max loss is capped at total premium paid.")

    if st.button("🚀 Execute All Legs", type="primary", use_container_width=True, key="pt_strategy_execute",
                 disabled=(premium is None)):
        try:
            result = pt.place_multi_leg_order(
                user_id, opt_symbol, str(expiry_choice), resolved_legs, lots=strat_lots, lot_size=lot_size,
                strategy_label=spec["label"], spot_price=spot_price,
            )
            margin_note = (f" Margin blocked: {ui.format_inr(result['combo_margin_required'])}."
                           if result.get("combo_margin_required") else "")
            st.success(f"✅ Executed all {result['legs_filled']} leg(s) of {spec['label']} "
                       f"as **{result['strategy_tag']}** -- net {'cost' if result['total_cost']>=0 else 'credit'} "
                       f"₹{abs(result['total_cost']):,.2f}.{margin_note} "
                       f"See it grouped in the Risk & Portfolio tab's Strategy Book.")
            st.rerun()
        except pt.OrderRejectedError as e:
            st.error(str(e))


def render_paper_trading_tab(use_kite: bool, user_id: str) -> None:
    pt.init_db()
    st.markdown("""
    <style>
    .broker-strip {background:linear-gradient(90deg,#0b1220,#111827);border:1px solid #243044;border-radius:14px;padding:16px 18px;margin-bottom:12px;}
    .broker-title {font-size:22px;font-weight:700;letter-spacing:.2px;}
    .broker-sub {color:#94a3b8;font-size:13px;margin-top:3px;}
    .trade-card {background:#0f172a;border:1px solid #263449;border-radius:14px;padding:14px;}
    .margin-card {border:1px solid #334155;border-radius:12px;padding:12px 14px;background:#111827;}
    </style>
    <div class='broker-strip'><div class='broker-title'>TradeDesk · Paper Trading</div>
    <div class='broker-sub'>Live-market simulation · positions, margin, charges and P&amp;L are isolated to your account</div></div>
    """, unsafe_allow_html=True)
    account = pt.get_account(user_id)
    st.caption(
        f"Started with a virtual ₹{account['initial_capital']:,.0f} "
        f"({ui.format_large_number(account['initial_capital'])}). **No real money or "
        "real broker orders are involved.** Positions are long-only (no short-selling / option-writing "
        "yet). MARKET orders fill instantly; LIMIT orders sit pending and fill automatically once the "
        "live price crosses your limit (checked on every refresh -- see Pending Orders below). Approximate "
        "Indian brokerage/STT/exchange/GST/stamp-duty charges are applied to every fill so P&L reflects "
        "real trading friction, not a frictionless fantasy."
    )

    with st.expander("⚙️ Account Settings — Starting Capital"):
        st.caption(f"Current starting capital: {ui.format_inr(account['initial_capital'])} "
                   f"({ui.format_large_number(account['initial_capital'])}) | "
                   f"Current cash balance: {ui.format_inr(account['cash_balance'])}")
        new_capital = st.number_input(
            "Set Starting Capital (₹)", min_value=int(SETTINGS.PAPER_TRADING_MIN_CAPITAL),
            max_value=int(SETTINGS.PAPER_TRADING_MAX_CAPITAL), value=int(account["initial_capital"]),
            step=100_000, key="pt_new_capital_input",
            help=f"Anywhere from ₹1,00,000 to ₹10,00,00,000 (10 Crore).",
        )
        st.caption(f"Selected: {ui.format_inr(new_capital)} ({ui.format_large_number(new_capital)})")
        st.warning("⚠️ Applying a new starting capital **wipes ALL current paper-trading state** -- "
                   "every open position, order, and P&L history -- and starts completely fresh. "
                   "This cannot be undone.")
        confirm_reset = st.checkbox("I understand this permanently erases my current paper trading history",
                                     key="pt_confirm_reset")
        if st.button("🔄 Apply & Reset Account", disabled=not confirm_reset, type="primary",
                     key="pt_apply_reset"):
            try:
                pt.reset_account(user_id, float(new_capital))
                st.success(f"Account reset with {ui.format_inr(new_capital)} starting capital.")
                st.rerun()
            except pt.OrderRejectedError as e:
                st.error(str(e))

    positions_df = pt.get_positions(user_id)
    price_lookup = _build_price_lookup(positions_df, use_kite)

    # Check pending LIMIT orders against live prices on every render (including
    # autorefresh ticks) -- this is what makes limit orders "live" without a
    # constantly-running background process.
    fills = pt.process_pending_orders(user_id, price_lookup)
    if fills:
        for f in fills:
            st.toast(f"✅ LIMIT order filled: {f['transaction_type']} {f['quantity']} "
                      f"{f['symbol']} {f['instrument_type']} @ ₹{f['fill_price']:.2f}", icon="✅")

    # Check SL/Target brackets against live prices on every render, same polling
    # pattern as pending LIMIT orders above (see process_pending_orders' docstring
    # note on this NOT being tick-by-tick).
    sl_target_triggers = pt.check_sl_target_triggers(user_id, price_lookup)
    if sl_target_triggers:
        tg_token = st.session_state.get("tg_bot_token")
        tg_chat_id = st.session_state.get("tg_chat_id")
        auto_notify = st.session_state.get("tg_auto_notify_sl")
        for t in sl_target_triggers:
            if t.get("status") == "error":
                continue
            icon = "🛑" if t["trigger"] == "Stop-Loss" else "🎯"
            st.toast(f"{icon} {t['trigger']} hit: {t['symbol']} {t['instrument_type']} auto-closed "
                      f"@ ₹{t['fill_price']:.2f}", icon=icon)
            if auto_notify and tg_token and tg_chat_id:
                alerts_mod.send_telegram_message(tg_token, tg_chat_id, alerts_mod.format_sl_target_alert(t))
        positions_df = pt.get_positions(user_id)  # refresh after auto-closes
        # Positions/price_lookup may have changed (new position opened/closed) -- refresh both.
        positions_df = pt.get_positions(user_id)
        price_lookup = _build_price_lookup(positions_df, use_kite)

    # Persist latest marks so the independent server-side EOD scheduler can value
    # this account even when the user is offline at the 15:30 IST close.
    pt.record_position_marks(user_id, price_lookup, source="app_live")
    summary = pt.portfolio_summary(user_id, price_lookup)
    pt.record_snapshot(user_id, summary["total_portfolio_value"], summary["cash_balance"], summary["market_value"])

    # Broker-style account summary: margin is the amount currently reserved by
    # option-writing positions. It is also enforced by the execution engine, not just displayed.
    total_margin = float(account.get("margin_used", 0.0))
    free_cash = max(0.0, float(summary["cash_balance"]))
    margin_available = max(0.0, float(summary["total_portfolio_value"]) - total_margin)
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Available Cash", ui.format_inr(free_cash))
    m2.metric("Portfolio Value", ui.format_inr(summary["total_portfolio_value"]))
    m3.metric("Total P&L", ui.format_inr(summary["total_pnl"]), f"{summary['total_pnl_pct']:+.2f}%")
    m4.metric("Realized P&L", ui.format_inr(summary["total_realized_pnl"]))
    m5.metric("Unrealized P&L", ui.format_inr(summary["total_unrealized_pnl"]))
    m6.metric("Total Margin Required", ui.format_inr(total_margin), help="Current simulated margin blocked against open option-writing positions. A new order is rejected if the account cannot fund its required margin.")

    mc1, mc2, mc3 = st.columns(3)
    mc1.markdown(f"<div class='margin-card'><b>Margin Required</b><br><span style='font-size:20px'>{ui.format_inr(total_margin)}</span></div>", unsafe_allow_html=True)
    mc2.markdown(f"<div class='margin-card'><b>Margin Available*</b><br><span style='font-size:20px'>{ui.format_inr(margin_available)}</span></div>", unsafe_allow_html=True)
    mc3.markdown(f"<div class='margin-card'><b>Trading Cash</b><br><span style='font-size:20px'>{ui.format_inr(free_cash)}</span></div>", unsafe_allow_html=True)
    st.caption("*Portfolio-value based availability is an informative paper metric; actual order acceptance is determined by the execution engine and its required-margin calculation.")

    # Observed end-of-day P&L. We never invent a market close when the app was not running.
    daily_pnl = pt.get_daily_pnl_history(user_id, limit=30)
    if not daily_pnl.empty:
        st.markdown("#### 📅 Daily P&L")
        dshow = daily_pnl.sort_values("date", ascending=False).copy()
        dshow["Date"] = dshow["date"].astype(str)
        dshow["Closing Value"] = dshow["close_value"].map(lambda x: f"₹{x:,.2f}")
        dshow["Daily P&L"] = dshow.apply(lambda r: f"{'🟢' if r['daily_pnl'] >= 0 else '🔴'} ₹{r['daily_pnl']:,.2f}", axis=1)
        dshow["Daily %"] = dshow["daily_pnl_pct"].map(lambda x: f"{x:+.2f}%")
        st.dataframe(dshow[["Date", "Closing Value", "Daily P&L", "Daily %"]], use_container_width=True, hide_index=True, height=min(260, 44 + 35 * len(dshow)))
        st.caption("Daily P&L uses the last portfolio snapshot observed by the app for each day. If the app was never running that day, no fake close is created.")

    # ---------------- Live equity curve ----------------
    snapshot_history = pt.get_snapshot_history(user_id, limit=500)
    if len(snapshot_history) >= 2:
        import plotly.graph_objects as go
        curve_fig = go.Figure(go.Scatter(
            x=snapshot_history["timestamp"], y=snapshot_history["total_portfolio_value"],
            mode="lines", line=dict(color=ui.COLORS["accent"], width=2), fill="tozeroy",
            fillcolor="rgba(88,166,255,0.08)", name="Portfolio Value",
        ))
        curve_fig.add_hline(y=summary["initial_capital"], line_dash="dot", line_color=ui.COLORS["muted"],
                             annotation_text="Starting Capital", annotation_position="bottom right")
        curve_fig.update_layout(
            height=220, template="plotly_dark", paper_bgcolor=ui.COLORS["bg"], plot_bgcolor=ui.COLORS["bg"],
            font=dict(color=ui.COLORS["text"]), margin=dict(l=10, r=10, t=10, b=10),
            showlegend=False, yaxis_title="Portfolio Value (₹)",
        )
        st.plotly_chart(curve_fig, use_container_width=True)
        st.caption("Live equity curve — a new point is recorded every time this tab renders "
                   "(enable Auto-refresh in the sidebar for a continuously updating live view).")

    st.divider()

    order_col, chain_col = st.columns([1, 1.6])

    with order_col:
        st.markdown("#### 📝 Place Order")
        instrument_choice = st.radio("Instrument", ["Equity", "Options"], horizontal=True, key="pt_instrument")
        order_type_choice = st.radio("Order Type", ["Market", "Limit"], horizontal=True, key="pt_order_type",
                                      help="Market fills instantly at the live price. Limit sits pending "
                                           "until the live price crosses your specified price.")
        strategy_tag_input = st.text_input(
            "Strategy Tag (optional)", key="pt_strategy_tag",
            placeholder="e.g. Bull-Call-Spread-1, Earnings-Play-INFY",
            help="Groups related legs (e.g. a multi-leg spread) into one strategy for the "
                 "Strategy Book in the Risk & Portfolio tab. Leave blank to leave this position "
                 "'Untagged'. Adding to an existing tagged position later without re-entering a "
                 "tag here keeps its original tag.",
        ).strip() or None

        if instrument_choice == "Equity":
            eq_symbol = st.selectbox("Stock", sorted(ALL_STOCKS.keys()), key="pt_eq_symbol")
            quote = df_fetch.get_live_quote(eq_symbol, use_kite)
            cmp_ = quote.get("cmp", 0)
            best_bid, best_ask = df_fetch.get_best_bid_ask(quote)

            qc1, qc2, qc3 = st.columns(3)
            qc1.metric("LTP", ui.format_inr(cmp_))
            qc2.metric("Bid", ui.format_inr(best_bid) if best_bid else "N/A")
            qc3.metric("Ask", ui.format_inr(best_ask) if best_ask else "N/A")
            if best_bid is None:
                st.caption("ℹ️ Live bid/ask depth unavailable (needs Kite auth) — using LTP for both sides.")

            eq_qty = st.number_input("Quantity (shares)", min_value=1, value=1, step=1, key="pt_eq_qty")

            if order_type_choice == "Market":
                # Market orders execute at the CURRENT live price by definition -- no
                # editable field here (that's what Limit orders are for). This is the
                # direct fix for prices "freezing" at whatever they were when the
                # panel first loaded: there's no persisted widget value to go stale.
                eq_buy_price = best_ask or cmp_ or 0.01
                eq_sell_price = best_bid or cmp_ or 0.01
                st.caption(f"Executes immediately at the live price shown above "
                           f"(Buy @ Ask {ui.format_inr(eq_buy_price)} / Sell @ Bid {ui.format_inr(eq_sell_price)}).")
            else:
                pc1, pc2 = st.columns(2)
                with pc1:
                    eq_buy_price = _live_price_input(
                        "Buy Limit Price (₹)", "pt_eq_buy_limit_price", cmp_,
                        context=f"{eq_symbol}|EQ|LIMIT|BUY",
                    )
                with pc2:
                    eq_sell_price = _live_price_input(
                        "Sell Limit Price (₹)", "pt_eq_sell_limit_price", cmp_,
                        context=f"{eq_symbol}|EQ|LIMIT|SELL",
                    )

            eqc1, eqc2 = st.columns(2)
            if eqc1.button("🟢 BUY", use_container_width=True, key="pt_eq_buy"):
                try:
                    if order_type_choice == "Market":
                        r = pt.place_order(eq_symbol, user_id, "BUY", eq_qty, eq_buy_price, instrument_type="EQ",
                                            order_type="MARKET", strategy_tag=strategy_tag_input)
                        st.success(f"Bought {eq_qty} {eq_symbol} @ {ui.format_inr(eq_buy_price)} "
                                   f"+ ₹{r['charges']:.2f} charges = {ui.format_inr(r['order_value'] + r['charges'])} total")
                    else:
                        r = pt.place_order(eq_symbol, user_id, "BUY", eq_qty, 0, instrument_type="EQ",
                                            order_type="LIMIT", limit_price=eq_buy_price,
                                            strategy_tag=strategy_tag_input)
                        st.success(f"LIMIT BUY order placed: {eq_qty} {eq_symbol} @ {ui.format_inr(eq_buy_price)} "
                                   f"(pending until triggered)")
                    st.rerun()
                except pt.OrderRejectedError as e:
                    st.error(str(e))
            if eqc2.button("🔴 SELL", use_container_width=True, key="pt_eq_sell"):
                try:
                    if order_type_choice == "Market":
                        r = pt.place_order(eq_symbol, user_id, "SELL", eq_qty, eq_sell_price, instrument_type="EQ",
                                            order_type="MARKET", strategy_tag=strategy_tag_input)
                        st.success(f"Sold {eq_qty} {eq_symbol} @ {ui.format_inr(eq_sell_price)} "
                                   f"(₹{r['charges']:.2f} charges deducted from proceeds)")
                    else:
                        r = pt.place_order(eq_symbol, user_id, "SELL", eq_qty, 0, instrument_type="EQ",
                                            order_type="LIMIT", limit_price=eq_sell_price,
                                            strategy_tag=strategy_tag_input)
                        st.success(f"LIMIT SELL order placed: {eq_qty} {eq_symbol} @ {ui.format_inr(eq_sell_price)} "
                                   f"(pending until triggered)")
                    st.rerun()
                except pt.OrderRejectedError as e:
                    st.error(str(e))

        else:  # Options
            if not oc.is_options_available():
                st.info(
                    "ℹ️ **Options paper trading requires a live Kite Connect session** -- "
                    "`yfinance` (used in Demo Mode) does not carry NSE F&O option-chain data. "
                    "Authenticate via the sidebar to trade options here."
                )
            else:
                opt_category = st.radio("Underlying Type", ["Index", "Stock"], horizontal=True, key="pt_opt_category")
                if opt_category == "Index":
                    opt_symbol = st.selectbox("Underlying Index", sorted(FNO_INDICES.keys()), key="pt_opt_symbol_idx")
                    spot_quote = df_fetch.get_index_spot_quote(opt_symbol, use_kite)
                else:
                    st.caption(f"📋 **{len(FNO_STOCKS)} F&O-eligible NSE stocks** available below "
                               f"(not just Nifty 50 / Sensex 30) -- filter by sector or start typing to search.")
                    fno_sector_filter = st.selectbox(
                        "Filter by Sector", ["All Sectors"] + sorted(set(FNO_STOCKS.values())),
                        key="pt_opt_sector_filter",
                    )
                    if fno_sector_filter != "All Sectors":
                        stock_options = sorted([s for s, sec in FNO_STOCKS.items() if sec == fno_sector_filter])
                    else:
                        stock_options = sorted(FNO_STOCKS.keys())
                    opt_symbol = st.selectbox(
                        f"Underlying Stock ({len(stock_options)} shown)", stock_options, key="pt_opt_symbol_stock",
                        help="This is a compiled snapshot, not a live NSE eligibility feed -- cross-check "
                             "nseindia.com if exact current eligibility matters.",
                    )
                    spot_quote = df_fetch.get_live_quote(opt_symbol, use_kite)

                spot_price = spot_quote.get("cmp", 0)
                sqc1, sqc2 = st.columns(2)
                sqc1.metric("Underlying Spot", ui.format_inr(spot_price))
                sqc2.metric("Change", f"{spot_quote.get('change', 0):+.2f} ({spot_quote.get('pct_change', 0):+.2f}%)")

                expiries = oc.get_available_expiries(opt_symbol)
                if not expiries:
                    st.warning(f"No listed F&O expiries found for {opt_symbol}. It may not currently be "
                               f"F&O-eligible, or Kite's instrument dump hasn't refreshed yet.")
                else:
                    expiry_choice = st.selectbox("Expiry", expiries, key="pt_opt_expiry")
                    chain_df = oc.get_option_chain(opt_symbol, spot_price, expiry=expiry_choice)
                    st.session_state["pt_last_chain"] = chain_df
                    st.session_state["pt_last_chain_symbol"] = opt_symbol
                    st.session_state["pt_last_chain_category"] = opt_category
                    st.session_state["pt_last_chain_expiry"] = str(expiry_choice)

                    if not chain_df.empty:
                        opt_mode = st.radio("Order Mode", ["Single Leg", "🧩 Strategy Builder"],
                                             horizontal=True, key="pt_opt_mode")

                    if not chain_df.empty and opt_mode == "Single Leg":
                        strike_choice = st.selectbox(
                            "Strike", chain_df["strike"].tolist(), key="pt_opt_strike",
                            index=int(chain_df[chain_df["is_atm"]].index[0]) if chain_df["is_atm"].any() else 0,
                        )
                        opt_type = st.radio("Option Type", ["CE", "PE"], horizontal=True, key="pt_opt_type")
                        row = chain_df[chain_df["strike"] == strike_choice].iloc[0]
                        ltp = row[f"{opt_type}_ltp"] if pd.notna(row[f"{opt_type}_ltp"]) else 0.0
                        bid = row.get(f"{opt_type}_bid")
                        ask = row.get(f"{opt_type}_ask")

                        # Use the REAL exchange lot size straight from the option chain
                        # (sourced from Kite's live NFO instrument dump), not the small
                        # approximate guess table -- that table previously silently
                        # defaulted to 1 for any symbol it didn't recognize.
                        live_lot_size = row.get("lot_size")
                        if live_lot_size is not None and pd.notna(live_lot_size) and live_lot_size > 0:
                            lot_size = int(live_lot_size)
                            lot_size_is_live = True
                        else:
                            lot_size = pt.get_lot_size(opt_symbol, opt_type)
                            lot_size_is_live = False

                        oqc1, oqc2, oqc3 = st.columns(3)
                        oqc1.metric("LTP", ui.format_inr(ltp))
                        oqc2.metric("Bid", ui.format_inr(bid) if bid else "N/A")
                        oqc3.metric("Ask", ui.format_inr(ask) if ask else "N/A")
                        if lot_size_is_live:
                            st.caption(f"✅ Live exchange lot size: {lot_size} | 1 lot = {lot_size} units")
                        else:
                            st.warning(f"⚠️ Could not fetch the live lot size for {opt_symbol} -- using an "
                                       f"APPROXIMATE fallback of {lot_size}. Verify the real lot size before "
                                       f"trusting this order's sizing.")

                        opt_lots = st.number_input("Quantity (lots)", min_value=1, value=1, step=1, key="pt_opt_qty")

                        opt_context_base = f"{opt_symbol}|{opt_type}|{strike_choice}|{expiry_choice}"
                        if order_type_choice == "Market":
                            # Market orders execute at the current live price -- no editable,
                            # potentially-stale field (see the equity section for the full
                            # explanation of the bug this avoids).
                            opt_buy_price = ask or ltp or 0.01
                            opt_sell_price = bid or ltp or 0.01
                            st.caption(f"Executes immediately at the live price shown above "
                                       f"(Buy @ Ask {ui.format_inr(opt_buy_price)} / Sell @ Bid {ui.format_inr(opt_sell_price)}).")
                        else:
                            poc_a, poc_b = st.columns(2)
                            with poc_a:
                                opt_buy_price = _live_price_input(
                                    "Buy Limit Price (₹/unit)", "pt_opt_buy_limit_price", ltp,
                                    context=f"{opt_context_base}|LIMIT|BUY",
                                )
                            with poc_b:
                                opt_sell_price = _live_price_input(
                                    "Sell Limit Price (₹/unit)", "pt_opt_sell_limit_price", ltp,
                                    context=f"{opt_context_base}|LIMIT|SELL",
                                )

                        # Pre-trade risk preview. The same margin engine is used by the
                        # execution layer, so the displayed requirement is not a decorative estimate.
                        if opt_sell_price and spot_price and spot_price > 0:
                            preview_margin = margin_mod.compute_strategy_margin(
                                [{"option_type": opt_type, "action": "SELL", "strike": float(strike_choice), "ltp": float(opt_sell_price)}],
                                float(spot_price), int(lot_size), int(opt_lots)
                            )["margin_required"]
                            st.warning(f"Pre-trade margin requirement: **{ui.format_inr(preview_margin)}** for {int(opt_lots)} lot(s). Current account margin blocked: **{ui.format_inr(float(account.get('margin_used', 0.0)))}**.")

                        poc1, poc2 = st.columns(2)
                        if poc1.button("🟢 BUY", use_container_width=True, key="pt_opt_buy"):
                            try:
                                if order_type_choice == "Market":
                                    r = pt.place_order(
                                        opt_symbol, user_id, "BUY", opt_lots, opt_buy_price, instrument_type=opt_type,
                                        strike=float(strike_choice), expiry=str(expiry_choice), order_type="MARKET",
                                        lot_size_override=lot_size, strategy_tag=strategy_tag_input,
                                    )
                                    st.success(f"Bought {opt_lots} lot(s) x {lot_size} = {opt_lots*lot_size} units "
                                               f"{opt_symbol} {strike_choice} {opt_type} @ {ui.format_inr(opt_buy_price)} "
                                               f"+ ₹{r['charges']:.2f} charges")
                                else:
                                    r = pt.place_order(
                                        opt_symbol, user_id, "BUY", opt_lots, 0, instrument_type=opt_type,
                                        strike=float(strike_choice), expiry=str(expiry_choice),
                                        order_type="LIMIT", limit_price=opt_buy_price, lot_size_override=lot_size,
                                        strategy_tag=strategy_tag_input,
                                    )
                                    st.success(f"LIMIT BUY placed: {opt_lots} lot(s) x {lot_size} = {opt_lots*lot_size} "
                                               f"units {opt_symbol} {strike_choice} {opt_type} @ "
                                               f"{ui.format_inr(opt_buy_price)} (pending)")
                                st.rerun()
                            except pt.OrderRejectedError as e:
                                st.error(str(e))
                        if poc2.button("🔴 SELL", use_container_width=True, key="pt_opt_sell"):
                            try:
                                if order_type_choice == "Market":
                                    r = pt.place_order(
                                        opt_symbol, user_id, "SELL", opt_lots, opt_sell_price, instrument_type=opt_type,
                                        strike=float(strike_choice), expiry=str(expiry_choice), order_type="MARKET",
                                        lot_size_override=lot_size, strategy_tag=strategy_tag_input,
                                    )
                                    st.success(f"Sold {opt_lots} lot(s) x {lot_size} = {opt_lots*lot_size} units "
                                               f"{opt_symbol} {strike_choice} {opt_type} @ {ui.format_inr(opt_sell_price)}")
                                else:
                                    r = pt.place_order(
                                        opt_symbol, user_id, "SELL", opt_lots, 0, instrument_type=opt_type,
                                        strike=float(strike_choice), expiry=str(expiry_choice),
                                        order_type="LIMIT", limit_price=opt_sell_price, lot_size_override=lot_size,
                                        strategy_tag=strategy_tag_input,
                                    )
                                    st.success(f"LIMIT SELL placed: {opt_lots} lot(s) x {lot_size} = {opt_lots*lot_size} "
                                               f"units {opt_symbol} {strike_choice} {opt_type} @ "
                                               f"{ui.format_inr(opt_sell_price)} (pending)")
                                st.rerun()
                            except pt.OrderRejectedError as e:
                                st.error(str(e))

                    elif not chain_df.empty and opt_mode == "🧩 Strategy Builder":
                        _render_strategy_builder(user_id, opt_symbol, expiry_choice, chain_df, spot_price)

                    else:
                        st.warning(f"No option chain data returned for {opt_symbol} {expiry_choice}.")

    with chain_col:
        st.markdown("#### 📊 Live Option Chain")
        cached_chain = st.session_state.get("pt_last_chain")
        if isinstance(cached_chain, pd.DataFrame) and not cached_chain.empty:
            category_label = st.session_state.get("pt_last_chain_category", "")
            st.caption(f"{st.session_state.get('pt_last_chain_symbol')} ({category_label}) — "
                       f"Expiry {st.session_state.get('pt_last_chain_expiry')}")
            display_chain = cached_chain[[
                "CE_oi", "CE_volume", "CE_bid", "CE_ask", "CE_ltp", "strike",
                "PE_ltp", "PE_bid", "PE_ask", "PE_volume", "PE_oi",
            ]].rename(columns={
                "CE_oi": "CE OI", "CE_volume": "CE Vol", "CE_bid": "CE Bid", "CE_ask": "CE Ask", "CE_ltp": "CE LTP",
                "strike": "Strike", "PE_ltp": "PE LTP", "PE_bid": "PE Bid", "PE_ask": "PE Ask",
                "PE_volume": "PE Vol", "PE_oi": "PE OI",
            })
            st.dataframe(display_chain, use_container_width=True, height=420)
        else:
            st.caption("Select an Options underlying + expiry on the left to view its live chain here.")

    st.divider()

    # ---------------- Pending Limit Orders ----------------
    pending_df = pt.get_pending_orders(user_id)
    if not pending_df.empty:
        st.markdown("#### ⏳ Pending Limit Orders")
        for _, order in pending_df.iterrows():
            label = f"{order['transaction_type']} {order['quantity']} {order['symbol']} {order['instrument_type']}"
            if order["instrument_type"] != "EQ":
                label += f" {order['strike']:.0f} exp {order['expiry']}"
            label += f" @ limit ₹{order['limit_price']:.2f}"
            pc1, pc2 = st.columns([4, 1])
            pc1.write(label)
            if pc2.button("Cancel", key=f"cancel_{order['id']}"):
                pt.cancel_order(user_id, int(order["id"]))
                st.rerun()
        st.divider()

    # ---------------- Positions ----------------
    pos_header_col, squareoff_col = st.columns([3, 1])
    pos_header_col.markdown("#### 📂 Open Positions")
    if not summary["positions"].empty:
        if squareoff_col.button("🔻 Square Off All", use_container_width=True):
            results = pt.square_off_all(user_id, price_lookup)
            closed = sum(1 for r in results if r.get("status") == "closed")
            skipped = sum(1 for r in results if r.get("status") == "skipped_no_price")
            st.success(f"Squared off {closed} position(s)." + (f" {skipped} skipped (no live price)." if skipped else ""))
            st.rerun()

    if summary["positions"].empty:
        st.caption("No open positions yet — place your first simulated order above.")
    else:
        pos_display = summary["positions"].copy()
        pos_display["label"] = pos_display.apply(
            lambda r: f"{r['symbol']} {r['instrument_type']}" if r["instrument_type"] == "EQ"
            else f"{r['symbol']} {r['strike']:.0f} {r['instrument_type']} ({r['expiry']})",
            axis=1,
        )

        # Header row for the per-position table below
        h = st.columns([2.4, 0.8, 1, 1, 1.1, 1.1, 1, 0.9])
        for col, label in zip(h, ["Position", "Qty", "Avg Price", "LTP", "Mkt Value",
                                   "Unrealized P&L", "Unrealized %", ""]):
            col.markdown(f"**{label}**")

        for _, pos in pos_display.iterrows():
            c = st.columns([2.4, 0.8, 1, 1, 1.1, 1.1, 1, 0.9])
            c[0].write(pos["label"])
            c[1].write(f"{int(pos['quantity'])}")
            c[2].write(f"₹{pos['avg_price']:.2f}")
            c[3].write(f"₹{pos['current_price']:.2f}")
            c[4].write(f"₹{pos['market_value']:.2f}")
            pnl_color = "🟢" if pos["unrealized_pnl"] >= 0 else "🔴"
            c[5].write(f"{pnl_color} ₹{pos['unrealized_pnl']:.2f}")
            c[6].write(f"{pos['unrealized_pnl_pct']:+.2f}%")
            strike_key = None if pd.isna(pos.get("strike")) else pos["strike"]
            expiry_key = None if pd.isna(pos.get("expiry")) else pos["expiry"]
            key = (pos["symbol"], pos["instrument_type"], strike_key, expiry_key)
            live_price = price_lookup.get(key)
            if c[7].button("🔻 Square Off", key=f"squareoff_{int(pos['id'])}",
                            disabled=live_price is None,
                            help="No live price available for this instrument right now" if live_price is None else None):
                try:
                    pt.square_off_position(user_id, int(pos["id"]), live_price)
                    st.success(f"Squared off {pos['label']}.")
                    st.rerun()
                except pt.OrderRejectedError as e:
                    st.error(f"Could not square off {pos['label']}: {e}")

        # ---------------- Stop-Loss / Target ----------------
        st.markdown("##### 🎯 Stop-Loss / Target (auto-close)")
        st.caption(
            "Set an automatic exit level per position -- checked against live prices on every "
            "refresh (polling, not tick-by-tick -- see `paper_trading.check_sl_target_triggers` "
            "docstring). When hit, the ENTIRE position is auto-closed at that price: a long sells to "
            "close, a short buys to cover."
        )
        active_brackets = pt.get_active_sl_targets(user_id)
        bracket_by_position = {int(b["position_id"]): b for _, b in active_brackets.iterrows()} \
            if not active_brackets.empty else {}

        for _, pos in pos_display.iterrows():
            pos_id = int(pos["id"])
            existing_bracket = bracket_by_position.get(pos_id)
            with st.expander(f"{pos['label']} -- " + (
                f"SL ₹{existing_bracket['sl_price']:.2f}" if existing_bracket is not None and pd.notna(existing_bracket['sl_price']) else "No SL"
            ) + " / " + (
                f"Target ₹{existing_bracket['target_price']:.2f}" if existing_bracket is not None and pd.notna(existing_bracket['target_price']) else "No Target"
            )):
                bc1, bc2, bc3 = st.columns(3)
                sl_input = bc1.number_input(
                    "Stop-Loss Price", min_value=0.0,
                    value=float(existing_bracket["sl_price"]) if existing_bracket is not None and pd.notna(existing_bracket["sl_price"]) else 0.0,
                    key=f"sl_input_{pos_id}",
                    help="Below entry for a long, above entry for a short. 0 = no SL.",
                )
                target_input = bc2.number_input(
                    "Target Price", min_value=0.0,
                    value=float(existing_bracket["target_price"]) if existing_bracket is not None and pd.notna(existing_bracket["target_price"]) else 0.0,
                    key=f"target_input_{pos_id}",
                    help="Above entry for a long, below entry for a short. 0 = no Target.",
                )
                if bc3.button("Set Bracket", key=f"set_bracket_{pos_id}"):
                    try:
                        pt.set_sl_target(
                            user_id, pos_id, sl_price=sl_input if sl_input > 0 else None,
                            target_price=target_input if target_input > 0 else None,
                        )
                        st.success("Bracket set.")
                        st.rerun()
                    except pt.OrderRejectedError as e:
                        st.error(str(e))
                if existing_bracket is not None:
                    if bc3.button("Cancel Bracket", key=f"cancel_bracket_{pos_id}"):
                        pt.cancel_sl_target(user_id, int(existing_bracket["id"]))
                        st.rerun()

    with st.expander("📜 Order History & Realized P&L Log"):
        oh1, oh2 = st.columns(2)
        with oh1:
            st.markdown("**Recent Orders**")
            orders_df = pt.get_order_history(user_id, limit=50)
            st.dataframe(orders_df, use_container_width=True, height=300) if not orders_df.empty \
                else st.caption("No orders placed yet.")
        with oh2:
            st.markdown("**Realized P&L Log** (net of simulated charges)")
            realized_df = pt.get_realized_pnl_log(user_id, limit=50)
            st.dataframe(realized_df, use_container_width=True, height=300) if not realized_df.empty \
                else st.caption("No closed trades yet.")

    with st.expander("💸 Simulated Charges Assumptions"):
        r = CHARGE_RATES
        st.caption(
            "Approximate discount-broker style charges applied to every fill (illustrative, not a live "
            "regulatory feed -- see `config.CHARGE_RATES`):"
        )
        st.markdown(f"""
- Equity-delivery brokerage: {r.EQUITY_DELIVERY_BROKERAGE_PCT*100:.3f}%
- STT (equity delivery): {r.EQUITY_DELIVERY_STT_BUY_PCT*100:.3f}% buy + {r.EQUITY_DELIVERY_STT_SELL_PCT*100:.3f}% sell
- STT (options): {r.OPTION_STT_SELL_PCT*100:.4f}% sell
- Exchange transaction charges: {r.EQUITY_TRANSACTION_PCT*100:.5f}% (equity) | {r.OPTION_TRANSACTION_PCT*100:.5f}% (options)
- SEBI charges: {r.EQUITY_SEBI_PCT*100:.6f}% (equity) | {r.OPTION_SEBI_PCT*100:.6f}% (options)
- Stamp duty (buy side): {r.EQUITY_STAMP_DUTY_BUY_PCT*100:.3f}% (equity) | {r.OPTION_STAMP_DUTY_BUY_PCT*100:.3f}% (options)
- Option brokerage: ₹{r.OPTION_BROKERAGE_PER_ORDER:.0f} per executed order
- GST: {r.GST_PCT*100:.0f}% on applicable brokerage + transaction/SEBI charges
        """)


# ==========================================================================
# TAB 2: AI STOCK SCREENER
# ==========================================================================
def render_ai_screener_tab(universe: dict, use_kite: bool) -> None:
    st.markdown("## 🤖 AI Stock Screener")
    st.info(
        "📌 **Two different engines, shown side by side on purpose:** the **Rule Score** column is a "
        "transparent, hand-crafted weighted formula (fully readable). The **ML Model** column is a "
        "genuinely **trained** scikit-learn RandomForest classifier -- 200 decision "
        "trees fit on this app's own historical price/technical data, whose combined vote isn't reducible "
        "to a simple formula (a real 'black box' in the technical sense). Its **backtested accuracy is "
        "shown below before any prediction**, including a naive-baseline comparison, so you can judge "
        "its reliability yourself rather than trusting a bare accuracy number. Neither is investment advice."
    )
    st.caption(
        "ℹ️ This screener always scans **Daily** candles for every stock in the universe, independent of "
        "the Market Dashboard tab's Chart Timeframe selector -- a universe-wide scan needs one consistent "
        "baseline to rank stocks against each other fairly, and the ML model was trained specifically on "
        "Daily data (see the Decision Snapshot tooltip on the Market Dashboard tab for why intraday "
        "features aren't substituted in)."
    )

    col_a, col_b = st.columns([1, 3])
    with col_a:
        top_n = st.slider("Show Top N", 5, 30, SETTINGS.SCREENER_TOP_N_DEFAULT)
        run_clicked = st.button("🔍 Run Screener", use_container_width=True, type="primary")

    cache_key = "screener_results"
    frames_key = "screener_daily_frames"
    if run_clicked:
        symbols = sorted(universe.keys())
        progress = st.progress(0.0, text="Scanning universe...")
        scored = []
        daily_frames = {}
        for i, sym in enumerate(symbols):
            daily_df = df_fetch.get_historical_candles(sym, "Daily", use_kite)
            if not daily_df.empty:
                enriched = ind.compute_all_indicators(daily_df)
                daily_frames[sym] = enriched
                score = ai.compute_stock_score(sym, universe[sym], enriched)
                if score:
                    scored.append(score)
            progress.progress((i + 1) / len(symbols), text=f"Scanning {sym}...")
        progress.empty()
        st.session_state[cache_key] = ai.rank_stocks(scored)
        st.session_state[f"{cache_key}_ts"] = pd.Timestamp.now()
        st.session_state[frames_key] = daily_frames

    ranked_df = st.session_state.get(cache_key)
    if ranked_df is None or ranked_df.empty:
        st.caption("Click **Run Screener** to scan the selected universe and generate rankings.")
        return

    ts = st.session_state.get(f"{cache_key}_ts")
    if ts is not None:
        st.caption(f"Last scanned: {ts.strftime('%d-%b-%Y %H:%M:%S')} | {len(ranked_df)} stocks scored")

    # ---------------- Trained ML Model ----------------
    st.markdown("#### 🧠 Trained Model (RandomForest)")
    st.caption(
        "A single bagged **RandomForest** classifier evaluated with **purged walk-forward "
        "cross-validation**. Training rows whose forward-return labels overlap a test window "
        "are removed before each fold, preventing label leakage. Metrics below are means across "
        f"up to {SETTINGS.ML_CV_FOLDS} chronological folds. Features include ADX/+DI/-DI, "
        "OBV slope, a short-vs-long historical-volatility ratio, and distance from the 52-week high."
    )
    daily_frames = st.session_state.get(frames_key, {})
    mc1, mc2 = st.columns([1, 3])
    with mc1:
        train_clicked = st.button("🏋️ Train / Retrain Model Now", use_container_width=True,
                                   disabled=not daily_frames,
                                   help="Trains on the data from your last screener scan. Auto-retrains "
                                        f"every {SETTINGS.ML_MODEL_CACHE_TTL // 3600}h otherwise.")
    if not daily_frames:
        st.caption("Run the screener above first -- the model trains on that scan's pooled historical data.")
    else:
        cache_bust_key = str(pd.Timestamp.now()) if train_clicked else "stable"
        if train_clicked:
            with st.spinner(f"Purged walk-forward RandomForest training across {SETTINGS.ML_CV_FOLDS} folds..."):
                bundle = aim.get_or_train_model(cache_bust_key, daily_frames)
        else:
            bundle = aim.get_or_train_model("stable", daily_frames)
        st.session_state["ml_bundle"] = bundle

        if bundle.error:
            st.warning(f"⚠️ Model not available: {bundle.error}")
        else:
            st.caption(f"Trained at {bundle.trained_at.strftime('%d-%b-%Y %H:%M:%S')} on "
                       f"{bundle.symbols_used} stocks | {bundle.cv_n_folds} walk-forward CV folds | "
                       f"final model refit on all {bundle.train_rows + bundle.test_rows:,} pooled rows")
            bm1, bm2, bm3, bm4, bm5 = st.columns(5)
            bm1.metric("CV Accuracy", f"{bundle.test_accuracy*100:.1f}%", f"±{bundle.test_accuracy_std*100:.1f}%",
                       help="Mean accuracy across walk-forward folds, ± one standard deviation.")
            bm2.metric("Naive Baseline", f"{bundle.naive_baseline_accuracy*100:.1f}%",
                       help="Accuracy of always guessing the majority class -- compare against CV Accuracy.")
            bm3.metric("CV AUC", f"{bundle.test_auc:.3f}", f"±{bundle.test_auc_std:.3f}",
                       help="0.5 = no better than random, 1.0 = perfect. Threshold-independent, unlike accuracy.")
            bm4.metric("Precision", f"{bundle.test_precision*100:.1f}%")
            bm5.metric("Recall", f"{bundle.test_recall*100:.1f}%")
            if bundle.test_accuracy <= bundle.naive_baseline_accuracy:
                st.warning("⚠️ On this scan's data, the model's raw accuracy did NOT beat the naive "
                           "majority-class baseline -- treat its predictions with extra skepticism this run. "
                           "(AUC above is a fairer threshold-independent check; compare it to 0.5.)")

            with st.expander("📊 RandomForest Feature Importance"):
                st.caption("These are RandomForest impurity-based feature importances. They describe "
                           "how the fitted forest used the supplied features; they are not causal explanations.")
                if bundle.feature_importances:
                    imp_df = pd.DataFrame(
                        sorted(bundle.feature_importances.items(), key=lambda x: -x[1]),
                        columns=["Feature", "Importance"],
                    )
                    st.dataframe(imp_df.style.format({"Importance": "{:.3f}"})
                                 .background_gradient(subset=["Importance"], cmap="Blues"),
                                 use_container_width=True)

    st.divider()

    # ---------------- Rule-Based Strategy Backtest ----------------
    st.markdown("#### 📈 Rule Score Strategy Backtest")
    st.caption(
        "Walk-forward backtest of the **Rule Score** column only (not the full 4-component Decision "
        "Snapshot -- multi-timeframe consensus and news sentiment can't be honestly backtested without "
        "a point-in-time historical archive of those; see `modules/rule_strategy_backtester.py` for why). "
        "On each day, the score is computed using ONLY data through that day (verified with no lookahead "
        "during testing), and a BUY signal executes at the NEXT day's open, held for a fixed horizon or "
        "until a SELL signal fires. This is a current-universe backtest: it does not reconstruct "
        "historical Nifty/Sensex membership, so survivorship bias can make historical results look better."
    )
    if not daily_frames:
        st.caption("Run the screener above first -- the backtest reuses that scan's historical data.")
    else:
        bc1, bc2, bc3, bc4 = st.columns(4)
        bt_symbol = bc1.selectbox("Symbol", sorted(daily_frames.keys()), key="bt_symbol")
        bt_buy_threshold = bc2.slider("Buy Threshold", 50, 90, 65, key="bt_buy_threshold")
        bt_sell_threshold = bc3.slider("Sell Threshold", 10, 50, 35, key="bt_sell_threshold")
        bt_horizon = bc4.number_input("Hold (trading days)", min_value=1, max_value=60, value=5, key="bt_horizon")

        if st.button("▶️ Run Backtest", key="bt_run_btn"):
            edf = daily_frames.get(bt_symbol)
            sector = universe.get(bt_symbol, "Unknown") if isinstance(universe, dict) else "Unknown"
            with st.spinner(f"Walking forward through {len(edf)} days with no lookahead..."):
                bt_result = rsb.backtest_rule_strategy(
                    bt_symbol, sector, edf, forward_days=bt_horizon,
                    buy_threshold=bt_buy_threshold, sell_threshold=bt_sell_threshold,
                )
            st.session_state["bt_result"] = bt_result

        bt_result = st.session_state.get("bt_result")
        if bt_result is not None:
            if "error" in bt_result:
                st.warning(bt_result["error"])
            elif bt_result["total_trades"] == 0:
                st.info(bt_result.get("note", "No trades fired."))
            else:
                bm1, bm2, bm3, bm4, bm5 = st.columns(5)
                bm1.metric("Total Trades", bt_result["total_trades"])
                bm2.metric("Win Rate", f"{bt_result['win_rate_pct']:.1f}%")
                bm3.metric("Avg Return/Trade", f"{bt_result['avg_return_pct']:+.2f}%")
                bm4.metric("Strategy Total Return", f"{bt_result['total_return_pct']:+.1f}%")
                bm5.metric("Max Drawdown", f"{bt_result['max_drawdown_pct']:.1f}%")
                st.caption(f"For comparison, simple Buy & Hold over the same period returned "
                           f"**{bt_result['buy_hold_return_pct']:+.1f}%** -- a strategy underperforming "
                           f"buy & hold isn't necessarily 'bad' (lower drawdown/time-in-market can still be "
                           f"worth it), but it's the honest baseline to judge against.")
                with st.expander(f"📜 Trade Log ({len(bt_result['trades'])} trades)"):
                    st.dataframe(
                        bt_result["trades"].style.format({
                            "entry_price": "₹{:.2f}", "exit_price": "₹{:.2f}", "return_pct": "{:+.2f}%",
                        }),
                        use_container_width=True,
                    )

    ml_bundle = st.session_state.get("ml_bundle")

    # ---------------- Ranked table (rule score + ML side by side) ----------------
    top_df = ranked_df.head(top_n).copy()
    if ml_bundle is not None and ml_bundle.model is not None:
        ml_probas, ml_verdicts = [], []
        for sym in top_df["symbol"]:
            edf = daily_frames.get(sym)
            if edf is not None and not edf.empty:
                features = aim.build_feature_row(edf)
                proba = aim.predict_bullish_probability(ml_bundle, features.iloc[[-1]]) if not features.empty else float("nan")
            else:
                proba = float("nan")
            ml_probas.append(proba)
            ml_verdicts.append(aim.probability_to_verdict(proba))
        top_df["ml_probability_pct"] = [p * 100 if pd.notna(p) else np.nan for p in ml_probas]
        top_df["ml_verdict"] = ml_verdicts
    else:
        top_df["ml_probability_pct"] = np.nan
        top_df["ml_verdict"] = "N/A (train model above)"

    display_df = top_df[["rank", "symbol", "sector", "score", "verdict", "ml_probability_pct", "ml_verdict",
                          "cmp", "return_20d_pct", "rsi_14", "rvol"]].rename(columns={
        "rank": "Rank", "symbol": "Symbol", "sector": "Sector", "score": "Rule Score",
        "verdict": "Rule Verdict", "ml_probability_pct": "ML Bullish Prob %", "ml_verdict": "ML Verdict",
        "cmp": "CMP", "return_20d_pct": "20D Return %", "rsi_14": "RSI (14)", "rvol": "RVOL",
    })
    st.dataframe(
        display_df.style.format({
            "CMP": "₹{:.2f}", "20D Return %": "{:+.2f}%", "Rule Score": "{:.1f}", "ML Bullish Prob %": "{:.1f}%",
        }, na_rep="N/A")
        .background_gradient(subset=["Rule Score"], cmap="RdYlGn", vmin=0, vmax=100),
        use_container_width=True,
    )

    st.markdown("#### 🏭 Sector Strength Breakdown")
    sector_df = ai.sector_breakdown(ranked_df)
    if not sector_df.empty:
        st.dataframe(
            sector_df.rename(columns={
                "sector": "Sector", "avg_score": "Avg Score", "num_stocks": "# Stocks",
                "avg_20d_return_pct": "Avg 20D Return %",
            }).style.format({"Avg Score": "{:.1f}", "Avg 20D Return %": "{:+.2f}%"}),
            use_container_width=True,
        )

    with st.expander("🔎 Inspect Individual Stock Reasoning"):
        pick = st.selectbox("Select a stock", top_df["symbol"].tolist(), key="screener_inspect")
        row = top_df[top_df["symbol"] == pick].iloc[0]
        st.markdown(f"**{pick}** — Rule Score: `{row['score']}` ({row['verdict']}) | "
                    f"ML: {row['ml_verdict']}" +
                    (f" ({row['ml_probability_pct']:.1f}% bullish probability)" if pd.notna(row['ml_probability_pct']) else ""))
        for reason in row["reasons"]:
            st.markdown(f"- {reason}")
        comp = row["component_scores"]
        comp_cols = st.columns(len(comp))
        for c, (k, v) in zip(comp_cols, comp.items()):
            c.metric(k.replace("_", " ").title(), f"{v:.0f}/100")


# ==========================================================================
# TAB 3: UPCOMING RESULTS & ESTIMATES
# ==========================================================================
def _render_earnings_straddle_screener(use_kite: bool) -> None:
    """
    UI for modules.earnings_straddle_screener: filters the F&O universe to
    stocks reporting results within a 1-3 day window, and flags which
    ones' options market hasn't yet fully priced in a typical historical
    reaction.
    """
    st.markdown("### 🎯 Earnings Straddle Screener — Results Within 3 Days")
    st.caption(
        "Filters the full F&O universe to stocks with results/concall **within the next 1-3 days**, "
        "then compares what the **options market is currently pricing in** (ATM straddle premium ÷ "
        "spot) against the stock's **historical average price reaction** on past reported results. A "
        "stock flagged 🟢 **Not Yet Reflected** means the current straddle looks cheap relative to what "
        "typically happens -- 🔴 **Already Reflected** means IV has already priced in at least a "
        "typical move, so buying a straddle here is a worse bet. Requires a live Kite F&O session "
        "(option chain data) and at least 2 historical reported quarters per stock to produce a verdict."
    )
    st.caption(f"📋 Scans `config.FNO_STOCKS` (~{len(FNO_STOCKS)} symbols), a manually-maintained "
               f"snapshot last cross-checked against NSE's published F&O list on "
               f"**{FNO_STOCKS_LAST_VERIFIED}**. NSE reviews F&O eligibility quarterly, so this can "
               f"drift -- a recently-added/removed stock may be missing or stale until this list is updated.")

    day_range = st.slider("Results window (days from today)", min_value=1, max_value=7, value=(1, 3),
                          key="ess_day_range",
                          help="Inclusive on both ends -- default 1-3 catches results tomorrow through "
                               "3 days out. Widen it if you want to plan positions further ahead.")

    if not use_kite:
        st.warning("⚠️ This screener needs a live Kite Connect session for real-time option chain "
                   "data (expected move can't be computed from delayed/demo data). Log in via the "
                   "sidebar, then run the scan.")

    if st.button(f"🔍 Scan F&O Universe (results in {day_range[0]}-{day_range[1]} day(s))", type="primary",
                 key="ess_scan_btn", disabled=not use_kite):
        progress = st.progress(0.0, text="Scanning F&O universe...")

        def _on_progress(done, total, symbol):
            progress.progress((done + 1) / total, text=f"Checking {symbol} ({done + 1}/{total})...")

        result_df = ess.screen_earnings_straddle_candidates(
            use_kite, min_days_ahead=day_range[0], max_days_ahead=day_range[1],
            progress_callback=_on_progress,
        )
        progress.empty()
        st.session_state["ess_result"] = result_df
        st.session_state["ess_scan_ts"] = datetime.now()

    result_df = st.session_state.get("ess_result")
    if result_df is not None:
        ts = st.session_state.get("ess_scan_ts")
        if ts is not None:
            st.caption(f"Last scanned: {ts.strftime('%d-%b-%Y %H:%M:%S')}")
        if result_df.empty:
            st.info("No F&O stocks currently have results/concall in this window with both a "
                     "live option chain and enough historical earnings-move data to produce a verdict.")
        else:
            display_df = result_df.rename(columns={
                "symbol": "Symbol", "results_date": "Results Date", "days_to_results": "Days to Results",
                "spot": "Spot", "expiry": "Expiry Used", "atm_strike": "ATM Strike",
                "expected_move_pct": "Expected Move %", "historical_avg_move_pct": "Historical Avg Move %",
                "n_historical_events": "# Past Qtrs", "mispricing_ratio": "Ratio (Exp/Hist)",
                "verdict": "Verdict",
            })
            st.dataframe(
                display_df[["Symbol", "Days to Results", "Results Date", "Spot", "ATM Strike",
                            "Expected Move %", "Historical Avg Move %", "Ratio (Exp/Hist)", "# Past Qtrs",
                            "Verdict"]]
                .style.format({
                    "Spot": "₹{:.2f}", "ATM Strike": "₹{:.0f}", "Expected Move %": "{:.2f}%",
                    "Historical Avg Move %": "{:.2f}%", "Ratio (Exp/Hist)": "{:.2f}x",
                }),
                use_container_width=True,
            )
            n_candidates = (result_df["verdict"] == "🟢 Not Yet Reflected").sum()
            st.caption(f"{n_candidates} of {len(result_df)} stock(s) in this window are flagged "
                       f"🟢 Not Yet Reflected. Sorted by days to results, then mispricing ratio "
                       f"(soonest + cheapest-relative-to-history first).")


def render_estimates_tab(universe: dict, use_kite: bool) -> None:
    st.markdown("## 📅 Upcoming Results & Expected Financials")
    st.info(
        "📌 **Data source & honesty note:** all figures below are *sell-side analyst consensus "
        "estimates* aggregated via Yahoo Finance -- not this app's own predictions, and not "
        "guaranteed outcomes. Net Profit is *derived* (EPS estimate × shares outstanding) since "
        "it isn't directly published, and is labeled accordingly. Coverage varies by stock."
    )

    _render_earnings_straddle_screener(use_kite=use_kite)
    st.divider()

    run_clicked = st.button("📡 Fetch Upcoming Estimates for Universe", type="primary")
    cache_key = "estimates_results"

    if run_clicked:
        symbols = sorted(universe.keys())
        progress = st.progress(0.0, text="Fetching analyst estimates...")
        rows = []
        for i, sym in enumerate(symbols):
            result = est.get_stock_estimate(sym, universe[sym])
            if result:
                rows.append(result)
            progress.progress((i + 1) / len(symbols), text=f"Fetching {sym}...")
        progress.empty()
        st.session_state[cache_key] = pd.DataFrame(rows)
        st.session_state[f"{cache_key}_ts"] = pd.Timestamp.now()

    estimates_df = st.session_state.get(cache_key)
    if estimates_df is None or estimates_df.empty:
        st.caption("Click **Fetch Upcoming Estimates for Universe** to pull analyst estimates "
                   "(this loops over every stock in the selected universe and may take a minute).")
        return

    ts = st.session_state.get(f"{cache_key}_ts")
    if ts is not None:
        st.caption(f"Last fetched: {ts.strftime('%d-%b-%Y %H:%M:%S')} | {len(estimates_df)} stocks with data")

    # --- Results already out (today / recent sessions) ---
    if "reported_today" in estimates_df.columns:
        reported_df = estimates_df[estimates_df["last_reported_date"].notna()].copy()
        if not reported_df.empty:
            reported_df = reported_df.sort_values("last_reported_date", ascending=False)
            today_df = reported_df[reported_df["reported_today"] == True]  # noqa: E712
            recent_df = reported_df[reported_df["reported_today"] != True]  # noqa: E712

            if not today_df.empty:
                st.markdown("#### 📢 Results Out **Today**")
                st.dataframe(
                    today_df[["symbol", "sector", "last_reported_eps", "last_reported_surprise_pct"]]
                    .rename(columns={
                        "symbol": "Symbol", "sector": "Sector",
                        "last_reported_eps": "Reported EPS (₹)",
                        "last_reported_surprise_pct": "Surprise vs Estimate %",
                    })
                    .style.format({"Reported EPS (₹)": "₹{:.2f}", "Surprise vs Estimate %": "{:+.1f}%"},
                                  na_rep="N/A"),
                    use_container_width=True,
                )
            else:
                st.caption("📢 No F&O stock in this universe has reported results **today** (per Yahoo Finance data).")

            with st.expander(f"🗓️ Recently reported (last few sessions) -- {len(recent_df)} stocks"):
                if not recent_df.empty:
                    st.dataframe(
                        recent_df[["symbol", "sector", "last_reported_date", "last_reported_eps",
                                   "last_reported_surprise_pct"]]
                        .rename(columns={
                            "symbol": "Symbol", "sector": "Sector",
                            "last_reported_date": "Reported On",
                            "last_reported_eps": "Reported EPS (₹)",
                            "last_reported_surprise_pct": "Surprise vs Estimate %",
                        })
                        .style.format({
                            "Reported On": lambda d: d.strftime("%d-%b-%Y") if pd.notna(d) else "N/A",
                            "Reported EPS (₹)": "₹{:.2f}", "Surprise vs Estimate %": "{:+.1f}%",
                        }, na_rep="N/A"),
                        use_container_width=True,
                    )
                else:
                    st.caption("Nothing else reported recently within this fetch window.")
            st.divider()

    st.markdown("#### 📅 Upcoming Results")
    only_upcoming = st.checkbox("Show only stocks with a known upcoming earnings date", value=True)
    view_df = estimates_df.copy()
    if only_upcoming:
        view_df = view_df[view_df["next_earnings_date"].notna()]
    view_df = view_df.sort_values("days_to_earnings", na_position="last")

    display_cols = {
        "symbol": "Symbol", "sector": "Sector", "next_earnings_date": "Next Results Date",
        "days_to_earnings": "Days Away", "eps_estimate": "EPS Est. (₹)",
        "eps_growth_pct": "EPS Growth Est. %", "revenue_estimate": "Revenue Est. (₹)",
        "revenue_growth_pct": "Revenue Growth Est. %", "net_profit_estimate_derived": "Net Profit Est. (₹, derived)",
    }
    show_df = view_df[list(display_cols.keys())].rename(columns=display_cols)
    st.dataframe(
        show_df.style.format({
            "EPS Est. (₹)": "₹{:.2f}", "EPS Growth Est. %": "{:+.1f}%",
            "Revenue Est. (₹)": lambda x: ui.format_large_number(x) if pd.notna(x) else "N/A",
            "Revenue Growth Est. %": "{:+.1f}%",
            "Net Profit Est. (₹, derived)": lambda x: ui.format_large_number(x) if pd.notna(x) else "N/A",
        }, na_rep="N/A"),
        use_container_width=True,
    )

    st.markdown("#### 🏭 Sector Expectations (Analyst Consensus)")
    sector_df = est.sector_expectations(estimates_df)
    if not sector_df.empty:
        fig = ui.build_gauge  # not used directly; render as table + simple bar
        import plotly.graph_objects as go
        chart_df = sector_df.dropna(subset=["avg_eps_growth_pct"])
        if not chart_df.empty:
            colors = [ui.COLORS["positive"] if v >= 0 else ui.COLORS["negative"]
                      for v in chart_df["avg_eps_growth_pct"]]
            bar_fig = go.Figure(go.Bar(
                x=chart_df["sector"], y=chart_df["avg_eps_growth_pct"], marker_color=colors,
                text=chart_df["avg_eps_growth_pct"].round(1).astype(str) + "%", textposition="outside",
            ))
            bar_fig.update_layout(
                height=320, template="plotly_dark", paper_bgcolor=ui.COLORS["bg"], plot_bgcolor=ui.COLORS["bg"],
                font=dict(color=ui.COLORS["text"]), margin=dict(l=10, r=10, t=30, b=10),
                yaxis_title="Avg. Analyst EPS Growth Estimate (%)",
                title="Sector-Wise Expected EPS Growth (This/Next Reporting Quarter)",
            )
            st.plotly_chart(bar_fig, use_container_width=True)

        st.dataframe(
            sector_df.rename(columns={
                "sector": "Sector", "num_stocks_covered": "# Stocks Covered",
                "avg_revenue_growth_pct": "Avg Revenue Growth Est. %", "avg_eps_growth_pct": "Avg EPS Growth Est. %",
            }).style.format({"Avg Revenue Growth Est. %": "{:+.1f}%", "Avg EPS Growth Est. %": "{:+.1f}%"}, na_rep="N/A"),
            use_container_width=True,
        )
    else:
        st.caption("Not enough estimate coverage yet to build a sector breakdown.")


# ==========================================================================
# TAB 5: VALUATION-EARNINGS MISMATCH SCREENER
# ==========================================================================
def render_mismatch_screener_tab(universe: dict, use_kite: bool) -> None:
    st.markdown("## 🔍 Valuation-Earnings Mismatch Screener")
    st.info(
        "📌 **What this finds:** stocks where price *hasn't* caught up with fundamentals -- "
        "either an expensive stock (rich PE vs. sector peers) whose earnings growth doesn't "
        "back it up, or a cheap stock (low PE vs. sector peers) with strong earnings growth "
        "that the market hasn't re-rated yet. Also flags earnings beats/misses that produced "
        "little to no price reaction. **These are statistical screens over historical/consensus "
        "data, not investment recommendations** -- always cross-check fundamentals independently."
    )
    with st.expander("ℹ️ Methodology & thresholds"):
        st.markdown(f"""
- **EPS surprise %** is computed directly from `(Reported EPS - EPS Estimate) / |EPS Estimate|`
  rather than trusting `yfinance`'s own surprise-% field, whose units have changed across
  versions (sometimes a fraction, sometimes already a percentage) -- this avoids a silent
  100x-scale error. Since the source EPS figures are rounded to 2 decimals, our computed
  surprise % is a close approximation (typically within a couple points of the exact figure),
  not a bit-for-bit replica.
- **Sector-relative PE**: each stock's trailing PE is compared to the *median* trailing PE of
  all successfully-scanned stocks in its sector *during this run* -- not a fixed absolute number.
  A sector needs at least **{vm.MIN_SECTOR_SAMPLE} scanned stocks** with valid PE data before a
  PE-relative flag is raised; small sector samples are noisier.
- **Overvalued: Rich PE, Weak Earnings Growth** -- PE > {vm.PE_RICH_THRESHOLD_PCT}% above sector
  median AND forward EPS growth estimate < {vm.WEAK_GROWTH_THRESHOLD_PCT}%.
- **Undervalued: Cheap PE, Strong Growth, Underreacted** -- PE > {abs(vm.PE_CHEAP_THRESHOLD_PCT)}%
  below sector median AND forward EPS growth > {vm.STRONG_GROWTH_THRESHOLD_PCT}%, AND the stock's
  immediate post-earnings price move was under {vm.MUTED_REACTION_THRESHOLD_PCT}%.
- **Earnings Beat, Muted Price Reaction** -- last EPS surprise > +{vm.BIG_SURPRISE_THRESHOLD_PCT}%
  but post-earnings price move under {vm.MUTED_REACTION_THRESHOLD_PCT}%.
- **Earnings Miss, No Selloff (Complacency Risk)** -- last EPS surprise < -{vm.BIG_SURPRISE_THRESHOLD_PCT}%
  but the stock didn't sell off by more than {vm.MUTED_REACTION_THRESHOLD_PCT}%.
- A stock can trigger more than one flag at once (shown joined with `|`) -- that's a stronger signal.
        """)

    run_clicked = st.button("🔬 Scan Universe for Mismatches", type="primary")
    cache_key = "mismatch_results"

    if run_clicked:
        symbols = sorted(universe.keys())
        progress = st.progress(0.0, text="Scanning for valuation/earnings mismatches...")
        rows = []
        for i, sym in enumerate(symbols):
            sector = universe[sym]
            pe_snap = vm.get_pe_snapshot(sym)
            surprise = vm.get_last_earnings_surprise(sym)
            estimate = est.get_stock_estimate(sym, sector)
            daily_df = df_fetch.get_historical_candles(sym, "Daily", use_kite)

            post_return = np.nan
            if surprise.get("last_earnings_date") is not None and not daily_df.empty:
                post_return = vm.get_post_earnings_reaction(daily_df, surprise["last_earnings_date"])

            rows.append({
                "symbol": sym,
                "sector": sector,
                "trailing_pe": pe_snap.get("trailing_pe"),
                "forward_pe": pe_snap.get("forward_pe"),
                "eps_growth_pct": estimate.get("eps_growth_pct") if estimate else np.nan,
                "last_earnings_date": surprise.get("last_earnings_date"),
                "last_surprise_pct": surprise.get("last_surprise_pct"),
                "post_earnings_return_pct": post_return,
            })
            progress.progress((i + 1) / len(symbols), text=f"Scanning {sym}...")
        progress.empty()
        st.session_state[cache_key] = vm.build_mismatch_table(rows)
        st.session_state[f"{cache_key}_ts"] = pd.Timestamp.now()

    result_df = st.session_state.get(cache_key)
    if result_df is None or result_df.empty:
        st.caption("Click **Scan Universe for Mismatches** to run the screen "
                   "(loops over every stock in the selected universe; may take a minute or two "
                   "since it fetches PE, earnings surprise, and price-reaction data per stock).")
        return

    ts = st.session_state.get(f"{cache_key}_ts")
    if ts is not None:
        st.caption(f"Last scanned: {ts.strftime('%d-%b-%Y %H:%M:%S')} | {len(result_df)} stocks scanned")

    flagged_df = result_df[result_df["mismatch_flag"] != "No Mismatch Detected"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Stocks Scanned", len(result_df))
    m2.metric("Mismatches Flagged", len(flagged_df))
    m3.metric("Sectors Covered", result_df["sector"].nunique())

    if flagged_df.empty:
        st.success("No mismatches flagged in this scan — every stock's valuation and price "
                   "reaction looked broadly consistent with its earnings picture.")
        return

    flag_filter = st.multiselect(
        "Filter by mismatch type",
        sorted(set(f for flags in flagged_df["mismatch_flag"] for f in flags.split(" | "))),
        default=None,
    )
    view_df = flagged_df
    if flag_filter:
        view_df = flagged_df[flagged_df["mismatch_flag"].apply(
            lambda flags: any(f in flags for f in flag_filter)
        )]

    display_df = view_df[[
        "symbol", "sector", "trailing_pe", "pe_vs_sector_pct", "eps_growth_pct",
        "last_surprise_pct", "post_earnings_return_pct", "mismatch_flag", "mismatch_score",
    ]].rename(columns={
        "symbol": "Symbol", "sector": "Sector", "trailing_pe": "Trailing PE",
        "pe_vs_sector_pct": "PE vs Sector Median %", "eps_growth_pct": "Fwd EPS Growth Est. %",
        "last_surprise_pct": "Last EPS Surprise %", "post_earnings_return_pct": "Post-Earnings Move %",
        "mismatch_flag": "Mismatch Flag(s)", "mismatch_score": "Severity Score",
    })
    st.dataframe(
        display_df.style.format({
            "Trailing PE": "{:.1f}", "PE vs Sector Median %": "{:+.1f}%",
            "Fwd EPS Growth Est. %": "{:+.1f}%", "Last EPS Surprise %": "{:+.1f}%",
            "Post-Earnings Move %": "{:+.1f}%", "Severity Score": "{:.1f}",
        }, na_rep="N/A"),
        use_container_width=True,
    )


# ==========================================================================
# TAB: RISK & PORTFOLIO (institutional-style analytics on the paper book)
# ==========================================================================
def render_risk_portfolio_tab(use_kite: bool, user_id: str) -> None:
    """
    Portfolio-level risk analytics for the paper-trading book:
        - Aggregate Greeks (Delta/Gamma/Theta/Vega) across all open positions
        - Parametric 1-day VaR (95% / 99%)
        - Scenario stress test (spot + IV shocks)
        - Exposure-limit checks (single position / sector / delta-notional)
        - Strategy Book (positions grouped by the optional strategy tag)
        - Capital Utilization (see risk_engine.py docstring for why this is
          NOT the same thing as real broker margin, in a long-only engine)
        - Audit Trail (full order history, now with strategy tag)
    """
    st.markdown("### 🏛️ Risk & Portfolio")
    st.caption(
        "Institutional-style risk analytics computed live on your PAPER TRADING book only. "
        "Every methodology below is deliberately simplified and documented in "
        "`modules/risk_engine.py` -- read the caveats before treating any number here as a "
        "precise real-world risk figure."
    )

    # ---------------- Alerts ----------------
    st.markdown("#### 🔔 Alerts")
    st.caption(
        "Telegram push notifications (free -- no paid SMS/WhatsApp API needed). Create a bot via "
        "[@BotFather](https://t.me/botfather), message your new bot once, then get your chat ID from "
        "`https://api.telegram.org/bot<TOKEN>/getUpdates`. Credentials are kept only for this session "
        "(not saved to disk) -- re-enter them each time you open the app."
    )
    tg_col1, tg_col2, tg_col3 = st.columns([2, 2, 1])
    tg_token = tg_col1.text_input("Bot Token", type="password", key="tg_bot_token")
    tg_chat_id = tg_col2.text_input("Chat ID", key="tg_chat_id")
    if tg_col3.button("Test", key="tg_test_btn"):
        result = alerts_mod.send_telegram_message(tg_token, tg_chat_id, "✅ Test alert from Nifty Analytics Terminal.")
        if result["success"]:
            st.success("Sent! Check your Telegram.")
        else:
            st.error(f"Failed: {result['error']}")

    st.checkbox(
        "Auto-send a Telegram alert when a Stop-Loss/Target triggers", key="tg_auto_notify_sl",
        help="Requires a valid Bot Token + Chat ID above. Checked on every page refresh, same "
             "polling cadence as the triggers themselves.",
    )

    with st.expander("📈 Price Alerts (standalone watchlist -- works even with no open positions)"):
        active_price_alerts = pt.get_active_price_alerts(user_id)
        if not active_price_alerts.empty:
            for _, a in active_price_alerts.iterrows():
                apc1, apc2 = st.columns([4, 1])
                apc1.write(f"{a['symbol']} {a['condition']} ₹{a['target_price']:.2f}")
                if apc2.button("🗑️", key=f"del_price_alert_{int(a['id'])}"):
                    pt.cancel_price_alert(user_id, int(a["id"]))
                    st.rerun()
        else:
            st.caption("No active price alerts.")
        st.markdown("**Add Alert**")
        pac1, pac2, pac3, pac4 = st.columns([2, 1, 2, 1])
        pa_symbol = pac1.selectbox("Symbol", sorted(FNO_STOCKS.keys()) + sorted(FNO_INDICES.keys()),
                                    key="pa_symbol")
        pa_condition = pac2.selectbox("Condition", ["ABOVE", "BELOW"], key="pa_condition")
        pa_price = pac3.number_input("Target Price (₹)", min_value=0.01, value=100.0, key="pa_price")
        if pac4.button("Add", key="pa_add_btn"):
            try:
                pt.add_price_alert(user_id, pa_symbol, pa_condition, float(pa_price))
                st.success(f"Alert added: {pa_symbol} {pa_condition} ₹{pa_price:.2f}")
                st.rerun()
            except pt.OrderRejectedError as e:
                st.error(str(e))

        # Standalone spot lookup for whatever symbols have an ACTIVE alert -- independent of
        # any open position, since a price alert is meant to work on symbols you don't hold yet.
        if not active_price_alerts.empty:
            alert_spot_lookup = {}
            for sym in active_price_alerts["symbol"].unique():
                if sym in FNO_INDICES:
                    alert_spot_lookup[sym] = df_fetch.get_index_spot_quote(sym, use_kite).get("cmp")
                else:
                    alert_spot_lookup[sym] = df_fetch.get_live_quote(sym, use_kite).get("cmp")
            price_alert_triggers = pt.check_price_alerts(user_id, alert_spot_lookup)
            for trig in price_alert_triggers:
                st.toast(f"🔔 Price alert: {trig['symbol']} {trig['condition']} ₹{trig['target_price']:.2f} "
                          f"(now ₹{trig['current_price']:.2f})", icon="🔔")
                if st.session_state.get("tg_auto_notify_sl") and tg_token and tg_chat_id:
                    msg = alerts_mod.format_price_alert(trig["symbol"], trig["condition"],
                                                           trig["target_price"], trig["current_price"])
                    alerts_mod.send_telegram_message(tg_token, tg_chat_id, msg)

    st.divider()

    positions_df = pt.get_positions(user_id)
    if positions_df.empty:
        st.info("No open paper-trading positions yet. Place a trade in the **Paper Trading** tab "
                 "to see portfolio Greeks, VaR, stress tests, and exposure checks here.")
        return

    price_lookup = _build_price_lookup(positions_df, use_kite)
    spot_lookup, hv_lookup = _build_spot_and_hv_lookup(positions_df, use_kite)
    account = pt.get_account(user_id)
    summary = pt.portfolio_summary(user_id, price_lookup)
    portfolio_value = summary["total_portfolio_value"]

    enriched = rk.enrich_positions_with_greeks(positions_df, spot_lookup, price_lookup, hv_lookup)
    greeks_summary = rk.portfolio_greeks_summary(enriched)

    if greeks_summary["n_positions_missing_greeks"] > 0:
        st.warning(f"⚠️ {greeks_summary['n_positions_missing_greeks']} position(s) are missing a live "
                   f"spot/option price this round and are excluded from Greeks/VaR/stress numbers below "
                   f"(shown with N/A). They still count in Capital Utilization and the Strategy Book.")

    # ---------------- Portfolio Greeks ----------------
    st.markdown("#### 📐 Portfolio Greeks")
    st.caption(f"Directional read: **{greeks_summary['bias']}**")
    g1, g2, g3, g4, g5 = st.columns(5)
    g1.metric("Delta (Σ)", f"{greeks_summary['delta']:,.2f}", help="Total delta-equivalent units (shares for EQ).")
    g2.metric("Delta ₹ Notional", ui.format_inr(greeks_summary["delta_notional_rupees"]),
               help="Delta × spot, summed -- the rupee value your book moves by for a 1% underlying move.")
    g3.metric("Gamma (Σ)", f"{greeks_summary['gamma']:,.4f}", help="Rate of change of Delta per ₹1 spot move.")
    g4.metric("Theta (Σ, ₹/day)", ui.format_inr(greeks_summary["theta"]),
               help="Expected P&L from time decay alone, per calendar day, all else equal.")
    g5.metric("Vega (Σ, ₹/1 IV pt)", ui.format_inr(greeks_summary["vega"]),
               help="P&L impact of a 1 percentage-point move in implied volatility.")

    st.divider()

    # ---------------- Strike Buffer / Breach Monitor ----------------
    st.markdown("#### 🎯 Strike Buffer Monitor")
    st.caption(
        "Live distance of spot from each option position's strike -- the leading indicator "
        "options sellers watch: a position often needs attention well before its P&L looks bad, "
        "purely because spot is drifting toward the strike. 🟢 Safe ≥5% away | 🟡 Watch 2-5% away | "
        "🔴 Breach Risk <2% away (still OTM) | 🔴 Breached once spot actually crosses the strike."
    )
    buffer_df = rk.strike_buffer_monitor(positions_df, spot_lookup)
    if buffer_df.empty:
        st.caption("No option positions with a resolvable live spot price to monitor right now.")
    else:
        buffer_display = buffer_df.rename(columns={
            "symbol": "Symbol", "instrument_type": "Type", "strike": "Strike", "spot": "Spot",
            "buffer_pct": "Buffer %", "status": "Status", "strategy_tag": "Strategy",
        })
        st.dataframe(
            buffer_display[["Symbol", "Type", "Strike", "Spot", "Buffer %", "Status", "Strategy"]]
            .style.format({"Strike": "₹{:.0f}", "Spot": "₹{:.2f}", "Buffer %": "{:.2f}%"}),
            use_container_width=True,
        )
        n_at_risk = buffer_df["status"].str.contains("🔴").sum()
        if n_at_risk:
            st.warning(f"⚠️ {n_at_risk} position(s) are within breach range or already breached.")

    st.divider()

    # ---------------- VaR + Capital Utilization ----------------
    var_col, cap_col = st.columns([1.3, 1])
    with var_col:
        st.markdown("#### 📉 Value at Risk (Parametric, 1-Day)")
        var_result = rk.compute_var(enriched, hv_lookup)
        v1, v2 = st.columns(2)
        v1.metric("VaR 95% (sector-correlated)", ui.format_inr(var_result.get("var_95", 0)),
                   help="95% confidence: you would not expect to lose more than this in one day, "
                        "under normal market conditions. Recommended figure -- see range below.")
        v2.metric("VaR 99% (sector-correlated)", ui.format_inr(var_result.get("var_99", 0)))
        st.caption(
            f"**Range across correlation assumptions:** "
            f"₹{var_result.get('var_95_zero_corr', 0):,.0f} (zero correlation, best case) — "
            f"₹{var_result.get('var_95', 0):,.0f} (same-sector correlation "
            f"{RISK_LIMITS.VAR_SAME_SECTOR_CORRELATION:.0%}, recommended) — "
            f"₹{var_result.get('var_95_full_corr', 0):,.0f} (full correlation, worst case), all at 95%. "
            f"Delta-normal method throughout (see `risk_engine.compute_var` docstring) -- treat every "
            f"figure here as a directional risk gauge, not a precise loss-probability guarantee."
        )

    with cap_col:
        st.markdown("#### 💼 Capital Utilization")
        deployed_pct = (portfolio_value - account["cash_balance"]) / account["initial_capital"] * 100 \
            if account["initial_capital"] else 0
        st.plotly_chart(
            ui.build_gauge(deployed_pct, "Capital Deployed (%)", min_val=0, max_val=200,
                            thresholds=(70, 100)),
            use_container_width=True,
        )
        st.caption(
            "⚠️ This is a LONG-ONLY paper book (fully-funded, no short-selling/writing yet -- see "
            "`paper_trading.py`), so there's no real SPAN/exposure margin to report. This gauge shows "
            "deployed capital vs. total capital instead -- the honest long-only equivalent, not a "
            "real broker margin figure."
        )

    st.divider()

    # ---------------- Stress Test ----------------
    st.markdown("#### 🌪️ Scenario Stress Test")
    stress_df = rk.stress_test(enriched)
    stress_display = stress_df.rename(columns={
        "label": "Scenario", "spot_shock_pct": "Spot Shock %", "vol_shock_pts": "IV Shock (pts)",
        "portfolio_pnl_impact": "Portfolio P&L Impact",
    })
    st.dataframe(
        stress_display.style.format({
            "Spot Shock %": "{:+.1f}%", "IV Shock (pts)": "{:+.1f}",
            "Portfolio P&L Impact": "₹{:+,.0f}",
        }).map(
            lambda v: "color: #3fb950" if isinstance(v, (int, float)) and v > 0
            else ("color: #f85149" if isinstance(v, (int, float)) and v < 0 else ""),
            subset=["Portfolio P&L Impact"],
        ),
        use_container_width=True,
    )
    st.caption("Options are fully repriced via Black-Scholes at the shocked spot + IV, not just a "
               "first-order Greeks estimate -- more realistic for the larger shocks. Equity legs use a "
               "plain linear (Delta=1) repricing.")

    st.divider()

    # ---------------- Exposure Limits ----------------
    st.markdown("#### 🚦 Exposure Limits")
    symbol_limits = pt.get_symbol_exposure_limits(user_id)
    exposure_checks = rk.check_exposure_limits(
        positions_df, price_lookup, portfolio_value,
        greeks_summary["delta_notional_rupees"], account["initial_capital"],
        symbol_limits_inr=symbol_limits,
    )
    if not exposure_checks:
        st.caption("No exposure checks available yet.")
    else:
        breaches = [c for c in exposure_checks if c["breached"]]
        if breaches:
            st.error(f"🔴 {len(breaches)} exposure limit breach(es) -- see below.")
        else:
            st.success("🟢 All exposure checks within configured limits.")
        exp_df = pd.DataFrame(exposure_checks).rename(columns={
            "check": "Check", "value_pct": "Current %", "limit_pct": "Limit %", "breached": "Breached",
        })
        st.dataframe(
            exp_df.style.format({"Current %": "{:.1f}%", "Limit %": "{:.1f}%"})
            .map(lambda v: "color: #f85149; font-weight: bold" if v is True
                 else ("color: #3fb950" if v is False else ""), subset=["Breached"]),
            use_container_width=True,
        )
        st.caption("Portfolio-%-based limits are configurable guardrails in `config.RISK_LIMITS`. "
                   "'Symbol limit' rows come from your own fixed ₹ caps below. Breaching one just "
                   "flags a warning here, it does not block placing an order.")

    with st.expander("⚙️ Set Custom Per-Symbol ₹ Exposure Limits"):
        st.caption(
            "Set a fixed rupee notional cap per symbol -- independent of the portfolio-%-based limits "
            "above. This is how a real multi-symbol options-selling book is actually managed: a fixed "
            "cap per stock (set once based on its own liquidity/volatility), not a moving % of whatever "
            "the portfolio happens to be worth that day."
        )
        if symbol_limits:
            for sym, limit_val in sorted(symbol_limits.items()):
                lc1, lc2, lc3 = st.columns([2, 2, 1])
                lc1.write(sym)
                lc2.write(ui.format_inr(limit_val))
                if lc3.button("🗑️", key=f"del_limit_{sym}"):
                    pt.delete_symbol_exposure_limit(user_id, sym)
                    st.rerun()
        else:
            st.caption("No custom symbol limits set yet.")
        st.markdown("**Add / Update a Limit**")
        alc1, alc2, alc3 = st.columns([2, 2, 1])
        new_limit_symbol = alc1.selectbox("Symbol", sorted(FNO_STOCKS.keys()) + sorted(FNO_INDICES.keys()),
                                           key="new_limit_symbol")
        new_limit_value = alc2.number_input("Limit (₹)", min_value=10_000, value=500_000, step=10_000,
                                             key="new_limit_value")
        if alc3.button("Set", key="set_symbol_limit_btn"):
            pt.set_symbol_exposure_limit(user_id, new_limit_symbol, float(new_limit_value))
            st.success(f"Limit set: {new_limit_symbol} → {ui.format_inr(new_limit_value)}")
            st.rerun()

    st.divider()

    # ---------------- Strategy Book ----------------
    st.markdown("#### 📦 Strategy Book")
    book_df = pt.strategy_book(user_id, price_lookup)
    if book_df.empty:
        st.caption("No positions to group yet.")
    else:
        book_display = book_df.rename(columns={
            "strategy_tag": "Strategy", "n_legs": "Legs", "market_value": "Market Value",
            "unrealized_pnl": "Unrealized P&L",
        })
        st.dataframe(
            book_display.style.format({"Market Value": "₹{:,.0f}", "Unrealized P&L": "₹{:+,.0f}"})
            .map(lambda v: "color: #3fb950" if isinstance(v, (int, float)) and v > 0
                 else ("color: #f85149" if isinstance(v, (int, float)) and v < 0 else ""),
                 subset=["Unrealized P&L"]),
            use_container_width=True,
        )
        st.caption("Tag related legs with the same **Strategy Tag** when placing orders in the Paper "
                   "Trading tab to see them grouped here as one combined position (e.g. all 4 legs of "
                   "an Iron Condor under one net P&L). Untagged positions are grouped as 'Untagged'.")

    st.divider()

    # ---------------- Audit Trail ----------------
    with st.expander("📜 Audit Trail (full order history)"):
        audit_df = pt.get_order_history(user_id, limit=200)
        if audit_df.empty:
            st.caption("No orders placed yet.")
        else:
            audit_display = audit_df.copy()
            if "strategy_tag" in audit_display.columns:
                audit_display["strategy_tag"] = audit_display["strategy_tag"].fillna("Untagged")
            st.dataframe(audit_display, use_container_width=True, height=400)
