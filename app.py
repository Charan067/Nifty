"""
app.py
======
Indian Equity Analytics Dashboard - Nifty 50 & Sensex 30
Live market data via Zerodha Kite Connect, with deep fundamental, event,
technical, and news analytics.

RUN:
    streamlit run app.py

See README.md for full setup instructions (Kite Connect app registration,
dependency installation, and authentication flow).
"""

from __future__ import annotations

import logging
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st

from config import (
    NIFTY_50, SENSEX_30, ALL_STOCKS, FNO_STOCKS, INTERVAL_MAP, SETTINGS,
    KITE_LOGIN_URL, KITE_REDIRECT_NOTE,
)
from modules import kite_client as kc
from modules import data_fetcher as df_fetch
from modules import indicators as ind
from modules import volatility as vol
from modules import events as ev
from modules import news_sentiment as news
from modules import news_ml
from modules import projections as proj
from modules import ui_helpers as ui
from modules import decision_engine
from modules import dashboard_extra
from modules import auth

try:
    from streamlit_autorefresh import st_autorefresh
    AUTOREFRESH_AVAILABLE = True
except ImportError:
    AUTOREFRESH_AVAILABLE = False

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("app")

# --------------------------------------------------------------------------
# Page config
# --------------------------------------------------------------------------
st.set_page_config(
    page_title="Nifty & Sensex Analytics Terminal",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Minimal CSS polish for a "terminal" feel
st.markdown("""
<style>
    .stMetric { background-color: #161B22; padding: 12px 16px; border-radius: 10px;
                border: 1px solid #232733; }
    .auth-shell { max-width: 520px; margin: 7vh auto 0 auto; padding: 30px; background: #0f172a; border: 1px solid #263449; border-radius: 18px; box-shadow: 0 18px 50px rgba(0,0,0,.28); }
    .auth-shell h1 { margin-bottom: 4px; }
    div[data-testid="stMetricValue"] { font-size: 1.4rem; }
    /* ROOT CAUSE of tabs appearing invisible/garbled: this was previously set
       to 1.2rem, which is far too small to clear Streamlit's absolutely-
       positioned native header/toolbar (60px tall, z-index 999990). With
       insufficient top padding, the tab bar rendered directly underneath
       that header's bounding region, where the header wins the stacking
       order -- confirmed via direct DOM/computed-style inspection (a real
       headless-browser render, not guesswork this time), which showed
       elementFromPoint() at the tab text's own coordinates resolving to
       the stAppToolbar element, not the tab. */
    .block-container { padding-top: 4.5rem; }
    .stTabs [data-baseweb="tab-list"] {
        gap: 4px;
        overflow-x: auto;
        flex-wrap: nowrap;
    }
    /* ROOT CAUSE: BaseWeb (the design system Streamlit's tabs are built on)
       fades overflowing tab-label text with a mask-image gradient instead
       of an ellipsis when a tab is squeezed narrower than its label needs.
       Since our labels are longish (emoji + multi-word text) and BaseWeb's
       default tab sizing shares width equally/flexibly across all tabs,
       long labels get visually faded out even though the text is 100%
       present in the DOM. Fix: stop tabs from flex-shrinking below their
       content width, and explicitly kill the mask so nothing fades. Any
       overflow is handled by the tab-list's horizontal scroll instead. */
    .stTabs [data-baseweb="tab"],
    [role="tab"] {
        font-size: 0.95rem !important;
        color: #C9D1D9 !important;
        white-space: nowrap;
        padding: 8px 14px;
        opacity: 1 !important;
        flex: none !important;
        flex-shrink: 0 !important;
        min-width: fit-content !important;
        -webkit-mask-image: none !important;
        mask-image: none !important;
    }
    .stTabs [data-baseweb="tab"] *,
    [role="tab"] * {
        color: inherit !important;
        opacity: 1 !important;
        font-size: 0.95rem !important;
        -webkit-mask-image: none !important;
        mask-image: none !important;
    }
    .stTabs [aria-selected="true"],
    [role="tab"][aria-selected="true"] {
        color: #58A6FF !important;
    }
    .stTabs [aria-selected="true"] *,
    [role="tab"][aria-selected="true"] * {
        color: #58A6FF !important;
    }
    .event-badge { display: inline-block; padding: 2px 10px; border-radius: 12px;
                   font-size: 0.75rem; font-weight: 600; margin-right: 6px; }
</style>
""", unsafe_allow_html=True)

# --------------------------------------------------------------------------
# Optional deployed-app defaults from st.secrets (Streamlit Cloud "Secrets" UI
# or a local .streamlit/secrets.toml -- see .streamlit/secrets.toml.example).
# Never required: if no secrets are configured, these just stay empty and the
# sidebar text inputs below work exactly as before (paste key/secret each
# session). Wrapped defensively since st.secrets raises if no secrets file/UI
# config exists at all, rather than just being empty.
# --------------------------------------------------------------------------
def _secret_default(section: str, field: str) -> str:
    try:
        return str(st.secrets.get(section, {}).get(field, ""))
    except Exception:  # noqa: BLE001 -- no secrets configured at all is fine, not an error
        return ""


# --------------------------------------------------------------------------
# Session state defaults
# --------------------------------------------------------------------------
for key, default in [
    ("kite_api_key", _secret_default("kite", "api_key")),
    ("kite_api_secret", _secret_default("kite", "api_secret")),
    ("kite_access_token", ""),
    ("selected_symbol", "RELIANCE"), ("selected_timeframe", "Daily"),
]:
    if key not in st.session_state:
        st.session_state[key] = default


# --------------------------------------------------------------------------
# AUTHENTICATED PAPER-TRADING IDENTITY
# --------------------------------------------------------------------------
auth.init_db()
if "authenticated_user" not in st.session_state:
    st.session_state["authenticated_user"] = None


def _render_login_gate() -> None:
    st.markdown("<div class='auth-shell'>", unsafe_allow_html=True)
    st.markdown("# 🔐 TradeDesk Login")
    st.caption("Sign in to access your private paper-trading account, positions, margin and daily P&L.")
    login_tab, signup_tab = st.tabs(["Sign in", "Create account"])
    with login_tab:
        u = st.text_input("Username", key="auth_login_user", placeholder="your username")
        pw = st.text_input("Password", key="auth_login_pw", type="password")
        if st.button("Sign in", type="primary", use_container_width=True):
            if auth.verify_user(u, pw):
                st.session_state["authenticated_user"] = u.strip().lower()
                st.rerun()
            else:
                st.error("Invalid username or password.")
    with signup_tab:
        nu = st.text_input("Choose username", key="auth_new_user", placeholder="3–32 characters")
        npw = st.text_input("Create password", key="auth_new_pw", type="password")
        npw2 = st.text_input("Confirm password", key="auth_new_pw2", type="password")
        st.caption("Use at least 10 characters. Your password is stored as a salted cryptographic hash, not plaintext.")
        if st.button("Create paper-trading account", use_container_width=True):
            if npw != npw2:
                st.error("Passwords do not match.")
            else:
                ok, msg = auth.create_user(nu, npw)
                (st.success if ok else st.error)(msg)
    st.markdown("</div>", unsafe_allow_html=True)


if not st.session_state["authenticated_user"]:
    _render_login_gate()
    st.stop()

USER_ID = st.session_state["authenticated_user"]

# ==========================================================================
# SIDEBAR: Credentials, stock selector, timeframe selector
# ==========================================================================
with st.sidebar:
    st.markdown("## 📈 Analytics Terminal")
    st.caption("Nifty 50 & Sensex 30 | Live via Zerodha Kite Connect")

    # ---------------- Authenticated account ----------------
    with st.expander("👤 My Trade Account", expanded=True):
        st.success(f"Signed in as **{USER_ID}**")
        st.caption("Your paper positions, orders, margin and P&L are isolated to this account.")
        if st.button("Sign out", use_container_width=True):
            st.session_state["authenticated_user"] = None
            st.rerun()

    # ---------------- Kite Connect Authentication ----------------
    with st.expander("🔐 Kite Connect Authentication", expanded=not kc.is_authenticated()):
        st.text_input("API Key", key="kite_api_key_input",
                       value=st.session_state.kite_api_key, type="password")
        st.text_input("API Secret", key="kite_api_secret_input",
                       value=st.session_state.kite_api_secret, type="password")

        if st.session_state.kite_api_key_input:
            st.session_state.kite_api_key = st.session_state.kite_api_key_input
            st.session_state.kite_api_secret = st.session_state.kite_api_secret_input

        if st.session_state.kite_api_key and not kc.is_authenticated():
            login_url = kc.get_login_url(st.session_state.kite_api_key)
            st.markdown(f"[① Click here to login via Zerodha Kite →]({login_url})")
            st.caption(KITE_REDIRECT_NOTE)
            request_token = st.text_input("② Paste request_token here", key="request_token_input")
            if st.button("③ Generate Access Token", use_container_width=True):
                if request_token and st.session_state.kite_api_secret:
                    session_data = kc.create_session(
                        st.session_state.kite_api_key,
                        st.session_state.kite_api_secret,
                        request_token,
                    )
                    if session_data:
                        st.session_state.kite_access_token = session_data.get("access_token", "")
                        st.success("✅ Authenticated successfully!")
                        st.rerun()
                else:
                    st.warning("Please provide both the request_token and API secret.")

        if kc.is_authenticated():
            st.success("✅ Live Kite Connect session active")
            if st.button("Logout / Clear Session", use_container_width=True):
                st.session_state.kite_access_token = ""
                st.rerun()
        else:
            st.info("ℹ️ Running in **Demo Mode** with delayed yfinance data until you authenticate.")

    use_kite = kc.is_authenticated()

    st.divider()

    # ---------------- Index / Stock selector ----------------
    index_choice = st.radio("Index Universe", ["Nifty 50", "Sensex 30", "Combined"], horizontal=True)
    universe = {"Nifty 50": NIFTY_50, "Sensex 30": SENSEX_30, "Combined": ALL_STOCKS}[index_choice]

    sector_filter = st.selectbox("Filter by Sector", ["All Sectors"] + sorted(set(universe.values())))
    if sector_filter != "All Sectors":
        symbol_options = sorted([s for s, sec in universe.items() if sec == sector_filter])
    else:
        symbol_options = sorted(universe.keys())

    default_idx = symbol_options.index(st.session_state.selected_symbol) \
        if st.session_state.selected_symbol in symbol_options else 0
    selected_symbol = st.selectbox("Select Stock", symbol_options, index=default_idx)
    st.session_state.selected_symbol = selected_symbol

    timeframe = st.selectbox("Chart Timeframe", list(INTERVAL_MAP.keys()),
                              index=list(INTERVAL_MAP.keys()).index(st.session_state.selected_timeframe))
    st.session_state.selected_timeframe = timeframe

    st.divider()
    st.caption("Display Overlays")
    show_ema = st.checkbox("EMA (20/50/200)", value=True)
    show_bb = st.checkbox("Bollinger Bands", value=True)
    show_st = st.checkbox("Supertrend", value=True)
    show_projection = st.checkbox("Scenario Projection (ATR + Monte Carlo)", value=True)

    st.divider()
    auto_refresh = st.checkbox("Auto-refresh", value=False)
    refresh_interval_sec = 5
    if auto_refresh:
        refresh_interval_sec = st.select_slider(
            "Refresh every (seconds)", options=[5, 10, 15, 30, 60], value=5,
        )
        if AUTOREFRESH_AVAILABLE:
            # IMPORTANT: st_autorefresh triggers a rerun over the existing
            # websocket session (like clicking a button on a timer) -- it
            # does NOT reload the browser page, so st.session_state
            # (including your Kite access_token) is preserved across
            # refreshes. Do not use <meta http-equiv="refresh">, which
            # forces a full page reload and a brand-new session, wiping
            # authentication every time.
            st_autorefresh(interval=refresh_interval_sec * 1000, key="data_autorefresh")
            st.caption(f"⏱️ Live-refreshing every {refresh_interval_sec}s (session preserved).")
        else:
            st.warning(
                "Install `streamlit-autorefresh` for auto-refresh support: "
                "`pip install streamlit-autorefresh`"
            )

    st.caption(f"Last updated: {datetime.now().strftime('%d-%b-%Y %H:%M:%S')}")
    st.caption("Data: " + ("🟢 Live (Kite Connect)" if use_kite else "🟡 Delayed (yfinance demo)"))



tabs = st.tabs([
    "📊 Market Dashboard", "💰 Paper Trading", "🤖 AI Stock Screener",
    "📅 Results & Estimates", "🔍 Valuation Mismatch", "🏛️ Risk & Portfolio",
])

def render_main_dashboard_tab():
    """Renders Sections 1-4 (Header, Price/Projection, Events/Volatility, Technical Matrix, News) for the sidebar-selected symbol."""
    # ==========================================================================
    # DATA LOADING (cached, resilient to API failures)
    # ==========================================================================
    symbol = st.session_state.selected_symbol
    sector = universe.get(symbol, ALL_STOCKS.get(symbol, "N/A"))

    with st.spinner(f"Loading data for {symbol}..."):
        quote = df_fetch.get_live_quote(symbol, use_kite)
        raw_candles = df_fetch.get_historical_candles(symbol, timeframe, use_kite)
        daily_candles = df_fetch.get_historical_candles(symbol, "Daily", use_kite)

    if raw_candles.empty:
        st.error(
            f"⚠️ No historical data available for **{symbol}**. This can happen if "
            f"Kite Connect rate limits were hit, the market is closed with no cached "
            f"yfinance data, or the symbol mapping failed. Try another stock or timeframe."
        )
        return

    enriched = ind.compute_all_indicators(raw_candles)
    enriched_daily = ind.compute_all_indicators(daily_candles) if not daily_candles.empty else pd.DataFrame()

    benchmark_returns = df_fetch.get_benchmark_returns()
    india_vix = df_fetch.get_india_vix()
    vol_snapshot = vol.compute_volatility_snapshot(
        enriched_daily if not enriched_daily.empty else enriched, benchmark_returns,
    )

    # ==========================================================================
    # HEADER PANEL
    # ==========================================================================
    st.markdown(f"### {symbol} — {sector}")

    h1, h2, h3, h4, h5, h6 = st.columns(6)
    cmp_ = quote.get("cmp", 0)
    change = quote.get("change", 0)
    pct_change = quote.get("pct_change", 0)

    h1.metric("CMP", ui.format_inr(cmp_), f"{change:+.2f} ({pct_change:+.2f}%)")
    h2.metric("Day High", ui.format_inr(quote.get("high", 0)))
    h3.metric("Day Low", ui.format_inr(quote.get("low", 0)))
    h4.metric("Prev Close", ui.format_inr(quote.get("prev_close", 0)))
    h5.metric("Volume", ui.format_large_number(quote.get("volume", 0)))
    h6.metric("Data Source", quote.get("source", "N/A").title())

    st.caption(f"Sector: **{sector}**  |  Index membership: "
               f"{'Nifty 50' if symbol in NIFTY_50 else ''}"
               f"{' + ' if symbol in NIFTY_50 and symbol in SENSEX_30 else ''}"
               f"{'Sensex 30' if symbol in SENSEX_30 else ''}")

    st.divider()

    # ==========================================================================
    # DECISION SNAPSHOT -- one glanceable verdict combining the trained ML
    # price model, the transparent rule-based score, multi-timeframe technical
    # consensus, and ML news sentiment. This is the "just by looking at it"
    # convenience view.
    # ==========================================================================
    st.markdown("## 🎯 Decision Snapshot")
    ml_bundle = st.session_state.get("ml_bundle")  # trained in the AI Screener tab, shared here if available

    # News is fetched here (rather than only down in Section 4) so the Decision
    # Snapshot can include it -- the underlying fetch is cached (news_sentiment.py,
    # 10 min TTL) so Section 4 reusing the same call below is a cache hit, not a
    # duplicate network round-trip.
    company_name_guess = symbol.replace("&", "and").title()
    with st.spinner("Fetching latest news and running ML sentiment..."):
        news_df_for_snapshot = news.get_combined_news_feed(company_name_guess, symbol, max_items=20)
        news_ml_result = news_ml.compute_news_ml_score(news_df_for_snapshot)

    with st.spinner("Building decision snapshot..."):
        mtf_consensus = decision_engine.get_multi_timeframe_consensus(symbol, use_kite)
        snapshot = decision_engine.build_decision_snapshot(
            symbol, sector, enriched, cmp_, use_kite, ml_bundle=ml_bundle,
            mtf_consensus=mtf_consensus, enriched_daily_df=enriched_daily,
            news_ml_result=news_ml_result, timeframe=timeframe,
        )

    verdict_colors = {"positive": ("#3FB950", "🟢"), "negative": ("#F85149", "🔴"), "neutral": ("#D29922", "🟡")}
    color, emoji = verdict_colors.get(snapshot["color_hint"], ("#8B949E", "⚪"))

    dcol1, dcol2 = st.columns([1, 2])
    with dcol1:
        score_line = (f"Combined Score: {snapshot['combined_score']:.0f}/100"
                      if pd.notna(snapshot["combined_score"]) else "Combined Score: N/A")
        st.markdown(
            f"<div style='background-color:{color}22; border: 2px solid {color}; border-radius: 12px; "
            f"padding: 20px; text-align: center;'>"
            f"<div style='font-size: 2rem;'>{emoji}</div>"
            f"<div style='font-size: 1.6rem; font-weight: 700; color: {color};'>{snapshot['verdict']}</div>"
            f"<div style='color: #8B949E; margin-top: 4px;'>{score_line}</div>"
            f"</div>",
            unsafe_allow_html=True,
        )
    with dcol2:
        d1, d2, d3, d4 = st.columns(4)
        d1.metric("Rule-Based Score", f"{snapshot['rule_score']:.0f}/100" if pd.notna(snapshot['rule_score']) else "N/A")
        ml_label = f"{snapshot['ml_probability']*100:.0f}% bullish" if pd.notna(snapshot['ml_probability']) else "Not trained yet"
        d2.metric("ML Price Model (Daily, 5D)", ml_label,
                   help="Trained on Daily-granularity data with a fixed 5-trading-day forward horizon -- "
                        "intentionally does NOT change with the sidebar's Chart Timeframe (feeding it "
                        "15m/1h-computed indicators would be statistically invalid; the model never saw "
                        "that distribution during training). Train it in the 🤖 AI Stock Screener tab.")
        d3.metric(f"Multi-Timeframe ({mtf_consensus['total_timeframes']} TFs)",
                   f"{snapshot['mtf_bullish_count']}/{snapshot['mtf_total']} bullish",
                   help="This component DOES vary with real 15m/1h/Daily/Weekly data -- unlike the ML "
                        "model above, which is fixed to Daily by design.")
        news_ml_label = f"{snapshot['news_score']:.0f}/100" if pd.notna(snapshot['news_score']) else "No recent news"
        d4.metric("ML News Sentiment", news_ml_label,
                   help=f"Verdict: {snapshot['news_verdict']} | Method: {snapshot['news_method']}. "
                        "See Section 4 below for the full breakdown and headline-level detail.")

        if pd.notna(snapshot["entry"]):
            e1, e2, e3 = st.columns(3)
            e1.metric("Entry (~CMP)", ui.format_inr(snapshot["entry"]))
            e2.metric("Illustrative Stop-Loss", ui.format_inr(snapshot["stop_loss"]))
            e3.metric("Illustrative Target", ui.format_inr(snapshot["target"]))
            st.caption("Stop-loss/target are mechanical ATR multiples (1.5x / 2.5x) based on the "
                       f"currently selected {timeframe} timeframe's ATR, not a trade recommendation -- "
                       "always size and manage risk yourself.")

        for reason in snapshot["reasons"][:3]:
            st.markdown(f"- {reason}")

    st.caption(
        "📌 This snapshot blends the trained ML price model (40%, Daily-only -- see tooltip above), the "
        "transparent rule-based score (25%, computed on the currently selected timeframe), multi-timeframe "
        "technical consensus (20%, always real across 15m/1h/Daily/Weekly), and ML news sentiment "
        "(15%, FinBERT when available, TextBlob fallback otherwise -- see Section 4 below). Weights "
        "redistribute automatically across whichever components are actually available (e.g. before "
        "you've trained the ML model). It's a convenience summary of signals this app already computes, "
        "not a fifth independent model, and not investment advice."
    )

    st.divider()

    # ==========================================================================
    # SECTION 1: Interactive Price & Projection Chart
    # ==========================================================================
    st.markdown("## 📊 Section 1 — Price Action & Scenario Projection")

    projection_df = None
    mc_result = {}
    if show_projection and not enriched.empty:
        latest_close = float(enriched["close"].iloc[-1])
        latest_atr = float(enriched["atr_14"].iloc[-1]) if "atr_14" in enriched.columns and pd.notna(enriched["atr_14"].iloc[-1]) else latest_close * 0.015
        projection_df = proj.atr_projection_corridor(latest_close, latest_atr, horizon_days=SETTINGS.MONTE_CARLO_HORIZON_DAYS)
        mc_result = proj.monte_carlo_projection(enriched_daily["close"] if not enriched_daily.empty else enriched["close"])

    fig_price = ui.build_price_chart(
        enriched, symbol, show_ema=show_ema, show_bollinger=show_bb, show_supertrend=show_st,
        projection_df=projection_df if show_projection else None,
        mc_percentiles=mc_result.get("percentiles") if show_projection else None,
    )
    st.plotly_chart(fig_price, use_container_width=True)

    if show_projection and mc_result:
        st.info(
            "📌 **Disclaimer:** The shaded bands above are *statistical projections* derived from "
            "historical volatility (ATR-based corridor and Monte Carlo GBM simulation), **not** price "
            "predictions or investment advice. Actual prices can and will deviate significantly, "
            "especially around scheduled events. The **ATR corridor** (Bullish/Base/Bearish dashed lines) "
            f"uses the currently selected **{timeframe}** timeframe's ATR and genuinely changes with it. "
            "The **Monte Carlo bands** are intentionally computed from **Daily** returns regardless of "
            "chart timeframe -- a multi-day GBM simulation needs daily-scale volatility/drift statistics "
            "to be meaningful; feeding it 15m/1h return statistics would silently misstate the annualized "
            "volatility used."
        )
        ts = mc_result["terminal_stats"]
        mc1, mc2, mc3, mc4 = st.columns(4)
        mc1.metric(f"MC Median ({SETTINGS.MONTE_CARLO_HORIZON_DAYS}d)", ui.format_inr(ts["median"]))
        mc2.metric("MC 10th–90th Pctile Range", f"{ui.format_inr(ts['p10'])} – {ui.format_inr(ts['p90'])}")
        mc3.metric("Prob. Above Current Price", f"{ts['prob_above_current']:.1f}%")
        mc4.metric("Annualized Vol Used", f"{ts['annualized_vol_used_pct']:.1f}%")

    st.divider()

    # ==========================================================================
    # SECTION 2: Deep Event & Volatility Breakdown
    # ==========================================================================
    st.markdown("## 🗓️ Section 2 — Event & Volatility Breakdown")

    col_events, col_gauges = st.columns([1.4, 1])

    with col_events:
        st.markdown("#### Upcoming Events")
        upcoming_df = ev.get_combined_upcoming_events(symbol)
        if upcoming_df.empty:
            st.caption("No upcoming events found via available data sources.")
        else:
            for _, row in upcoming_df.head(8).iterrows():
                badge_color = {"Earnings": "#3FB950", "Corporate Action": "#D29922", "Macro": "#58A6FF"}.get(row["type"], "#8B949E")
                days_txt = f"in {row['days_away']} days" if row["days_away"] > 0 else "today"
                st.markdown(
                    f"<span class='event-badge' style='background-color:{badge_color}22; color:{badge_color};'>"
                    f"{row['type']}</span> **{row['event']}** — {row['date'].strftime('%d %b %Y')} ({days_txt})",
                    unsafe_allow_html=True,
                )

        st.markdown("#### Historical Event Reaction (Past Earnings)")
        earnings_dates = ev.get_historical_earnings_dates(symbol, limit=8)
        if earnings_dates and not daily_candles.empty:
            reaction_df = ev.build_event_reaction_history(daily_candles, earnings_dates)
            if not reaction_df.empty:
                fig_reaction = ui.build_event_reaction_chart(reaction_df)
                st.plotly_chart(fig_reaction, use_container_width=True)

                expected = ev.expected_post_event_swing(reaction_df)
                e1, e2, e3 = st.columns(3)
                e1.metric("Avg. Event Return", f"{expected['avg_return_pct']:+.2f}%")
                e2.metric("Expected Move (1σ)", f"±{expected['expected_move_pct']:.2f}%")
                e3.metric("Historical Hit Rate (Positive)", f"{expected['hit_rate_positive']:.0f}%")
                st.caption(f"Based on {expected['sample_size']} historical earnings events. "
                           "This is a historical-volatility proxy, not a live options-implied-volatility figure.")
            else:
                st.caption("Insufficient historical price history to analyze past event reactions.")
        else:
            st.caption("No historical earnings dates available for this symbol via current data sources.")

    with col_gauges:
        st.markdown("#### RVOL & Volatility Gauges")
        if vol_snapshot:
            st.plotly_chart(
                ui.build_gauge(vol_snapshot.get("rvol", 0), "Relative Volume (RVOL)",
                                min_val=0, max_val=4, thresholds=(SETTINGS.RVOL_HIGH_THRESHOLD, SETTINGS.RVOL_SPIKE_THRESHOLD)),
                use_container_width=True,
            )
            st.plotly_chart(
                ui.build_gauge(vol_snapshot.get("historical_volatility_pct", 0), "Historical Volatility (Ann. %)",
                                min_val=0, max_val=80, thresholds=(25, 45)),
                use_container_width=True,
            )
            g1, g2 = st.columns(2)
            g1.metric("ATR (14D)", ui.format_inr(vol_snapshot.get("atr", np.nan)))
            g2.metric("Beta (vs Nifty 50)", f"{vol_snapshot.get('beta', np.nan):.2f}" if pd.notna(vol_snapshot.get("beta")) else "N/A")
            st.metric("Smart-Money Flow (A/D Line)", vol_snapshot.get("accumulation_pattern", "N/A"))
            if vol_snapshot.get("volume_spike"):
                st.warning("⚡ Unusual volume spike detected on the latest bar (RVOL ≥ 2.0x)")
            if india_vix is not None:
                st.metric("India VIX (Latest)", f"{india_vix:.2f}")
                vix_hist = df_fetch.get_india_vix_history()
                corr = ev.vix_correlation(daily_candles, vix_hist) if not vix_hist.empty else float("nan")
                if pd.notna(corr):
                    st.caption(f"Correlation with India VIX (returns): **{corr:+.2f}**")
        else:
            st.caption("Insufficient data to compute volatility snapshot.")

    st.divider()

    # ==========================================================================
    # SECTION 3: Technical Indicators & Multi-Timeframe Summary Matrix
    # ==========================================================================
    st.markdown("## 🧭 Section 3 — Multi-Timeframe Technical Matrix")

    mtf_results = mtf_consensus["per_timeframe"]

    matrix_df = pd.DataFrame(mtf_results).T
    matrix_df.index.name = "Timeframe"


    def _highlight_verdict(val):
        color_map = {
            "Bullish": "background-color: rgba(63,185,80,0.25); color: #3FB950;",
            "Bearish": "background-color: rgba(248,81,73,0.25); color: #F85149;",
            "Oversold": "background-color: rgba(63,185,80,0.25); color: #3FB950;",
            "Overbought": "background-color: rgba(248,81,73,0.25); color: #F85149;",
            "Neutral": "background-color: rgba(139,148,158,0.2); color: #8B949E;",
            "N/A": "color: #8B949E;",
        }
        return color_map.get(val, "")


    styler = matrix_df.style
    try:
        # pandas >= 2.1 renamed Styler.applymap -> Styler.map (applymap removed in pandas 3.0)
        styler = styler.map(_highlight_verdict)
    except AttributeError:
        styler = styler.applymap(_highlight_verdict)
    st.dataframe(styler, use_container_width=True)

    if mtf_consensus["total_timeframes"] > 0:
        bulls, bears, total = mtf_consensus["bullish_count"], mtf_consensus["bearish_count"], mtf_consensus["total_timeframes"]
        consensus = "Bullish" if bulls > bears else ("Bearish" if bears > bulls else "Mixed/Neutral")
        st.markdown(f"**Multi-Timeframe Consensus:** `{consensus}` ({bulls} bullish / {bears} bearish / "
                    f"{total - bulls - bears} neutral across {total} timeframes)")

    with st.expander(f"📐 Pivot Points (based on prior {timeframe} bar)"):
        if not enriched.empty and len(enriched) >= 2:
            prev_bar = enriched.iloc[-2]
            pivots = ind.pivot_points(prev_bar["high"], prev_bar["low"], prev_bar["close"])
            pv_cols = st.columns(7)
            for col, (label, val) in zip(pv_cols, [
                ("S3", pivots["s3"]), ("S2", pivots["s2"]), ("S1", pivots["s1"]),
                ("Pivot", pivots["pivot"]), ("R1", pivots["r1"]), ("R2", pivots["r2"]), ("R3", pivots["r3"]),
            ]):
                col.metric(label, ui.format_inr(val))
            st.caption(f"Computed from the {timeframe} bar immediately before the latest one -- "
                       f"switching the sidebar's Chart Timeframe changes these levels accordingly.")
        else:
            st.caption(f"Insufficient {timeframe} history to compute pivot points.")

    st.divider()

    # ==========================================================================
    # SECTION 4: Live News & Sentiment Stream
    # ==========================================================================
    st.markdown("## 📰 Section 4 — Live News & Sentiment Stream")

    # Reuses the fetch already done for the Decision Snapshot above (cached,
    # so this is not a duplicate network round-trip).
    news_df = news_df_for_snapshot

    if news_df.empty:
        st.caption("No recent news found via Google News / Yahoo Finance RSS feeds for this symbol.")
    else:
        st.markdown("#### 🧠 ML News Sentiment Score & Verdict")
        method_label = {"finbert": "✅ FinBERT (genuinely trained financial-sentiment BERT model)",
                         "textblob_fallback": "⚠️ TextBlob fallback (FinBERT unavailable -- see note below)",
                         "none": "N/A"}.get(news_ml_result.method, news_ml_result.method)
        st.caption(f"Method: {method_label}")
        if news_ml_result.method == "textblob_fallback":
            st.caption(
                "ℹ️ FinBERT requires the optional `transformers` + `torch` packages and a one-time model "
                "download from Hugging Face Hub on first use. Install them (see README) to get genuine "
                "ML-based news classification here instead of this lexicon-based fallback."
            )
        nm1, nm2, nm3 = st.columns(3)
        nm1.metric("News Score", f"{news_ml_result.score_0_100:.0f}/100")
        nm2.metric("Verdict", news_ml_result.verdict)
        nm3.metric("Headlines Analyzed", news_ml_result.num_headlines)
        if news_ml_result.top_reasons:
            st.caption("Most impactful headlines (recency + confidence weighted):")
            for r in news_ml_result.top_reasons:
                st.markdown(f"- {r}")

        st.divider()
        summary = news.sentiment_summary(news_df)
        n1, n2 = st.columns([1, 2])
        with n1:
            st.plotly_chart(
                ui.build_sentiment_donut(summary["positive"], summary["negative"], summary["neutral"]),
                use_container_width=True,
            )
            st.metric("Avg. Sentiment Score", f"{summary['avg_score']:+.3f}", help="Range: -1 (very negative) to +1 (very positive)")
            st.caption("This donut/score is the lexicon-based TextBlob breakdown (per-headline), shown "
                       "alongside the ML score above for comparison.")
        with n2:
            sentiment_filter = st.multiselect("Filter by sentiment", ["Positive", "Negative", "Neutral"],
                                               default=["Positive", "Negative", "Neutral"])
            filtered_news = news_df[news_df["sentiment"].isin(sentiment_filter)]
            for _, item in filtered_news.iterrows():
                badge_color = {"Positive": "#3FB950", "Negative": "#F85149", "Neutral": "#8B949E"}[item["sentiment"]]
                pub_str = item["published"].strftime("%d %b, %H:%M") if pd.notna(item["published"]) else "N/A"
                st.markdown(
                    f"<span class='event-badge' style='background-color:{badge_color}22; color:{badge_color};'>"
                    f"{item['sentiment']}</span> **[{item['title']}]({item['link']})**  \n"
                    f"<span style='color:#8B949E; font-size:0.8rem;'>{item['source']} · {pub_str}</span>",
                    unsafe_allow_html=True,
                )
                st.markdown("---")

    st.divider()
    st.caption(
        "⚠️ **Disclaimer:** This dashboard is for informational and educational purposes only and does "
        "not constitute investment advice. Technical indicators, projections, and sentiment scores are "
        "derived from historical/public data and may be inaccurate, delayed, or incomplete. Always "
        "conduct your own due diligence or consult a SEBI-registered investment advisor before trading."
    )


with tabs[0]:
    render_main_dashboard_tab()

with tabs[1]:
    dashboard_extra.render_paper_trading_tab(use_kite, USER_ID)

with tabs[2]:
    dashboard_extra.render_ai_screener_tab(universe, use_kite)

with tabs[3]:
    # Always the full NSE F&O universe here (not the sidebar's Nifty50/Sensex30/Combined
    # selector) -- results-calendar coverage should span every F&O stock regardless of
    # which index universe is selected for charting elsewhere on the page.
    dashboard_extra.render_estimates_tab(FNO_STOCKS, use_kite)

with tabs[4]:
    dashboard_extra.render_mismatch_screener_tab(universe, use_kite)

with tabs[5]:
    dashboard_extra.render_risk_portfolio_tab(use_kite, USER_ID)
