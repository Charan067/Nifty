"""
modules/alerts.py
===================
Push notifications via Telegram (free, no paid API needed -- matches this
project's preference for free/open-source infra over Twilio/WhatsApp
Business API etc). Two independent pieces:

    1. Price/level alerts: a standalone watchlist-style trigger, separate
       from paper-trading positions -- "tell me when NIFTY crosses 25000"
       even if you don't hold anything yet.
    2. `send_telegram_message()`: the actual HTTP call to Telegram's Bot
       API, used both for price alerts and (wired in dashboard_extra.py)
       for SL/Target trigger notifications on real positions.

HONESTLY FLAGGED LIMITATION: the sandbox this was built in has no network
route to api.telegram.org, so `send_telegram_message()`'s HTTP call itself
could only be tested via mocking (verified: correct URL/payload
construction, and correct handling of timeout/connection-error/bad-token
failure modes) -- not a genuine live send to a real bot. Message
formatting and trigger-condition logic (the parts that don't need network)
are fully tested. Verify a real send works with your own bot token before
relying on this for anything time-sensitive.
"""

from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd
import requests

logger = logging.getLogger("alerts")

TELEGRAM_API_TIMEOUT_SECONDS = 10


def send_telegram_message(bot_token: str, chat_id: str, message: str, parse_mode: str = "Markdown") -> dict:
    """
    Sends `message` to `chat_id` via a Telegram bot. Returns
    {"success": bool, "error": str|None}. Never raises -- a failed send
    (bad token, no network, Telegram-side error, timeout) is reported back
    as a result dict, not an exception, since a notification failing
    shouldn't be able to crash whatever triggered it (e.g. an SL/Target
    auto-close should still succeed even if the follow-up alert fails).
    """
    if not bot_token or not chat_id:
        return {"success": False, "error": "Bot token and chat ID are both required."}
    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    try:
        response = requests.post(
            url, json={"chat_id": chat_id, "text": message, "parse_mode": parse_mode},
            timeout=TELEGRAM_API_TIMEOUT_SECONDS,
        )
        if response.status_code == 200 and response.json().get("ok"):
            return {"success": True, "error": None}
        return {"success": False, "error": f"Telegram API returned {response.status_code}: {response.text[:200]}"}
    except requests.exceptions.Timeout:
        return {"success": False, "error": f"Timed out after {TELEGRAM_API_TIMEOUT_SECONDS}s contacting Telegram."}
    except requests.exceptions.ConnectionError as e:
        return {"success": False, "error": f"Could not connect to Telegram: {e}"}
    except Exception as e:  # noqa: BLE001 -- a notification send must never raise into the caller
        return {"success": False, "error": f"Unexpected error sending Telegram message: {e}"}


# --------------------------------------------------------------------------
# Message formatting (pure functions, no I/O -- fully unit-testable)
# --------------------------------------------------------------------------
def format_sl_target_alert(trigger: dict) -> str:
    icon = "🛑" if trigger["trigger"] == "Stop-Loss" else "🎯"
    cr = trigger.get("close_result", {})
    return (
        f"{icon} *{trigger['trigger']} Hit*\n"
        f"{trigger['symbol']} {trigger.get('instrument_type', '')}\n"
        f"Auto-closed @ ₹{trigger['fill_price']:.2f}\n"
        f"Action: {cr.get('transaction_type', 'N/A')} {cr.get('total_units', 'N/A')} units\n"
        f"_{datetime.now().strftime('%d-%b-%Y %H:%M:%S')}_"
    )


def format_price_alert(symbol: str, condition: str, target_price: float, current_price: float) -> str:
    direction = "above" if condition == "ABOVE" else "below"
    return (
        f"🔔 *Price Alert*\n"
        f"{symbol} is now {direction} ₹{target_price:.2f}\n"
        f"Current price: ₹{current_price:.2f}\n"
        f"_{datetime.now().strftime('%d-%b-%Y %H:%M:%S')}_"
    )


def format_earnings_candidate_alert(row: pd.Series) -> str:
    return (
        f"🎯 *Earnings Straddle Candidate*\n"
        f"{row['symbol']} -- results in {row['days_to_results']} day(s)\n"
        f"Expected move: {row['expected_move_pct']:.2f}% | Historical avg: "
        f"{row['historical_avg_move_pct']:.2f}%\n"
        f"Verdict: {row['verdict']}\n"
        f"_{datetime.now().strftime('%d-%b-%Y %H:%M:%S')}_"
    )
