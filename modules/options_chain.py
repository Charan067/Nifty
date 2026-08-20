"""
modules/options_chain.py
=========================
Live F&O option-chain retrieval via Kite Connect's NFO instrument dump.

IMPORTANT LIMITATION: `yfinance` does not provide NSE F&O (options) data, so
unlike the rest of this app, option chains are ONLY available when a live
Kite Connect session is authenticated. In demo mode, functions here return
an empty DataFrame and the UI should show a clear "authenticate to view
live option chains" message rather than fabricating data.

The chain is fetched by:
    1. Downloading the NFO instrument dump (cached) and filtering by
       underlying `name` (e.g. "RELIANCE", "NIFTY", "BANKNIFTY").
    2. Selecting the nearest expiry (or a user-chosen one).
    3. Restricting to a strike window around the current spot price (to
       avoid pulling & quoting hundreds of far-OTM strikes).
    4. Batch-fetching live LTP/OI/volume via `kite.quote()` for the
       resulting CE+PE instrument keys.
"""

from __future__ import annotations

import logging

import pandas as pd
import streamlit as st

from modules import kite_client as kc
from config import SETTINGS

logger = logging.getLogger("options_chain")


@st.cache_data(ttl=3600, show_spinner=False)
def _load_nfo_instruments(_cache_key: str) -> pd.DataFrame:
    """Download and cache the full NFO (F&O) instrument dump."""
    kite = kc.get_kite_client()
    if kite is None:
        return pd.DataFrame()
    try:
        instruments = kc._with_retry(kite.instruments, "NFO")
        df = pd.DataFrame(instruments)
        if not df.empty and "expiry" in df.columns:
            df["expiry"] = pd.to_datetime(df["expiry"]).dt.date
        return df
    except kc.KiteClientError as e:
        logger.error(f"Failed to load NFO instrument dump: {e}")
        return pd.DataFrame()


def is_options_available() -> bool:
    """Options chain requires a live Kite session; yfinance has no NSE F&O data."""
    return kc.is_authenticated()


@st.cache_data(ttl=3600, show_spinner=False)
def get_live_lot_sizes(_cache_key: str) -> dict:
    """
    Build a {symbol -> current lot_size} mapping directly from the live NFO
    instrument dump -- the SAME authoritative source real brokers use, as
    opposed to `config.APPROX_LOT_SIZES`'s small hand-maintained guess table.
    Lot sizes can change between expiry cycles, so this uses each
    underlying's NEAREST upcoming expiry (what a trader would actually be
    dealing with right now). Returns {} if Kite isn't authenticated.
    """
    if not is_options_available():
        return {}
    df = _load_nfo_instruments(_cache_key)
    if df.empty:
        return {}
    opt_df = df[df["segment"] == "NFO-OPT"]
    if opt_df.empty:
        return {}
    today = pd.Timestamp.now().date()
    opt_df = opt_df[opt_df["expiry"] >= today]
    if opt_df.empty:
        return {}
    nearest = opt_df.sort_values("expiry").groupby("name").first()
    return nearest["lot_size"].to_dict()


def get_live_lot_size(underlying_symbol: str) -> int | None:
    """Look up one underlying's current EXACT exchange lot size. None if unavailable (e.g. not authenticated)."""
    api_key = st.session_state.get("kite_api_key", "unauthenticated")
    sizes = get_live_lot_sizes(api_key)
    val = sizes.get(underlying_symbol)
    return int(val) if val is not None and pd.notna(val) else None


def get_available_expiries(underlying_symbol: str) -> list:
    """Return sorted list of upcoming expiry dates for the given underlying."""
    if not is_options_available():
        return []
    api_key = st.session_state.get("kite_api_key", "unauthenticated")
    df = _load_nfo_instruments(api_key)
    if df.empty:
        return []
    matches = df[(df["name"] == underlying_symbol) & (df["segment"] == "NFO-OPT")]
    if matches.empty:
        return []
    today = pd.Timestamp.now().date()
    future_expiries = sorted(set(matches[matches["expiry"] >= today]["expiry"]))
    return future_expiries


def get_option_chain(
    underlying_symbol: str,
    spot_price: float,
    expiry=None,
    strike_window: int = SETTINGS.OPTION_CHAIN_STRIKE_WINDOW,
) -> pd.DataFrame:
    """
    Build a live option chain DataFrame for `underlying_symbol` around the
    current `spot_price`. Columns: strike, CE_ltp, CE_oi, CE_volume,
    CE_tradingsymbol, PE_ltp, PE_oi, PE_volume, PE_tradingsymbol.

    Returns an empty DataFrame (with a logged reason) if Kite isn't
    authenticated, the underlying has no listed options, or the API call fails.
    """
    if not is_options_available():
        return pd.DataFrame()

    api_key = st.session_state.get("kite_api_key", "unauthenticated")
    instruments = _load_nfo_instruments(api_key)
    if instruments.empty:
        return pd.DataFrame()

    opt_instruments = instruments[
        (instruments["name"] == underlying_symbol) & (instruments["segment"] == "NFO-OPT")
    ]
    if opt_instruments.empty:
        logger.info(f"No listed options found for underlying {underlying_symbol}")
        return pd.DataFrame()

    if expiry is None:
        expiries = get_available_expiries(underlying_symbol)
        if not expiries:
            return pd.DataFrame()
        expiry = expiries[0]  # nearest expiry

    chain_instruments = opt_instruments[opt_instruments["expiry"] == expiry]
    if chain_instruments.empty:
        return pd.DataFrame()

    # Restrict to strikes near the money to keep the quote() batch small.
    strikes_sorted = sorted(chain_instruments["strike"].unique())
    atm_idx = min(range(len(strikes_sorted)), key=lambda i: abs(strikes_sorted[i] - spot_price))
    lo = max(0, atm_idx - strike_window)
    hi = min(len(strikes_sorted), atm_idx + strike_window + 1)
    selected_strikes = strikes_sorted[lo:hi]

    chain_instruments = chain_instruments[chain_instruments["strike"].isin(selected_strikes)]

    ce_df = chain_instruments[chain_instruments["instrument_type"] == "CE"].set_index("strike")
    pe_df = chain_instruments[chain_instruments["instrument_type"] == "PE"].set_index("strike")

    # Batch-fetch live quotes for every instrument in the selected window.
    all_tokens = chain_instruments["tradingsymbol"].tolist()
    quotes = kc.fetch_quote(all_tokens, exchange="NFO") if all_tokens else {}

    # Lot size is set by the exchange per underlying+expiry cycle and is
    # uniform across all strikes/CE-PE of that cycle -- pull it once here
    # (straight from Kite's instrument dump, the authoritative source) and
    # stamp it on every row, so callers never have to guess/approximate it.
    contract_lot_size = int(chain_instruments["lot_size"].iloc[0]) if not chain_instruments.empty else None

    rows = []
    for strike in selected_strikes:
        ce_ltp = ce_oi = ce_vol = ce_bid = ce_ask = None
        ce_symbol = None
        if strike in ce_df.index:
            ce_symbol = ce_df.loc[strike, "tradingsymbol"]
            q = quotes.get(f"NFO:{ce_symbol}", {})
            ce_ltp = q.get("last_price")
            ce_oi = q.get("oi")
            ce_vol = q.get("volume")
            ce_bid, ce_ask = _best_bid_ask_from_depth(q.get("depth"))

        pe_ltp = pe_oi = pe_vol = pe_bid = pe_ask = None
        pe_symbol = None
        if strike in pe_df.index:
            pe_symbol = pe_df.loc[strike, "tradingsymbol"]
            q = quotes.get(f"NFO:{pe_symbol}", {})
            pe_ltp = q.get("last_price")
            pe_oi = q.get("oi")
            pe_vol = q.get("volume")
            pe_bid, pe_ask = _best_bid_ask_from_depth(q.get("depth"))

        rows.append({
            "strike": strike,
            "CE_tradingsymbol": ce_symbol, "CE_ltp": ce_ltp, "CE_oi": ce_oi, "CE_volume": ce_vol,
            "CE_bid": ce_bid, "CE_ask": ce_ask,
            "PE_tradingsymbol": pe_symbol, "PE_ltp": pe_ltp, "PE_oi": pe_oi, "PE_volume": pe_vol,
            "PE_bid": pe_bid, "PE_ask": pe_ask,
            "lot_size": contract_lot_size,
            "is_atm": strike == strikes_sorted[atm_idx],
        })

    return pd.DataFrame(rows)


def _best_bid_ask_from_depth(depth: dict | None) -> tuple:
    """Extract top-of-book bid/ask from a Kite quote's market-depth payload."""
    depth = depth or {}
    buy_levels = depth.get("buy") or []
    sell_levels = depth.get("sell") or []
    best_bid = buy_levels[0]["price"] if buy_levels and buy_levels[0].get("price") else None
    best_ask = sell_levels[0]["price"] if sell_levels and sell_levels[0].get("price") else None
    return best_bid, best_ask


def get_option_ltp(underlying_symbol: str, instrument_type: str, strike: float, expiry) -> float | None:
    """
    Look up the current LTP for a single option contract (used to mark
    open paper-trading option positions to market). Returns None if
    unavailable (not authenticated, contract not found, or quote failed).
    """
    if not is_options_available() or strike is None or expiry is None:
        return None
    try:
        # pd.Timestamp() natively accepts str, datetime.date, and pd.Timestamp
        # inputs alike, so there's no need to branch on the input type.
        expiry_date = pd.Timestamp(expiry).date()
    except Exception:  # noqa: BLE001
        return None

    chain = get_option_chain(underlying_symbol, spot_price=float(strike), expiry=expiry_date, strike_window=1)
    if chain.empty:
        return None
    match = chain[chain["strike"] == float(strike)]
    if match.empty:
        return None
    col = f"{instrument_type.upper()}_ltp"
    if col not in match.columns:
        return None
    val = match.iloc[0][col]
    return float(val) if val is not None and pd.notna(val) else None
