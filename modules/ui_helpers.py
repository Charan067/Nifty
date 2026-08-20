"""
modules/ui_helpers.py
======================
Plotly chart builders + small formatting utilities shared across the
Streamlit dashboard. Keeping chart-construction code here (out of app.py)
makes app.py read like a page layout script rather than a charting library.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# --------------------------------------------------------------------------
# Color palette (matched to TradingView's actual current dark theme)
# --------------------------------------------------------------------------
COLORS = {
    "bg": "#131722",           # TradingView's actual chart canvas background
    "panel": "#161B22",
    "grid": "#242832",         # subtle TradingView-style gridlines
    "bull": "#089981",         # TradingView's current up-candle teal-green
    "bear": "#F23645",         # TradingView's current down-candle red
    "text": "#D1D4DC",         # TradingView's axis/label text gray
    "muted": "#787B86",        # TradingView's secondary/muted text gray
    "accent": "#58A6FF",
    "warn": "#D29922",
    "positive": "#3FB950",
    "negative": "#F85149",
    "neutral": "#8B949E",
    "bullish_band": "rgba(8, 153, 129, 0.15)",
    "bearish_band": "rgba(242, 54, 69, 0.15)",
    "base_line": "#D29922",
    "crosshair": "#787B86",
}


def format_inr(value: float, decimals: int = 2) -> str:
    """Format a number in Indian numbering style with commas (e.g. 12,34,567.89)."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    neg = value < 0
    value = abs(value)
    s = f"{value:,.{decimals}f}"
    integer_part, _, decimal_part = s.partition(".")
    integer_part = integer_part.replace(",", "")
    if len(integer_part) > 3:
        last3 = integer_part[-3:]
        rest = integer_part[:-3]
        groups = []
        while len(rest) > 2:
            groups.insert(0, rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.insert(0, rest)
        integer_part = ",".join(groups) + "," + last3
    result = f"{integer_part}.{decimal_part}" if decimal_part else integer_part
    return f"-₹{result}" if neg else f"₹{result}"


def format_large_number(value: float) -> str:
    """Format volume/market-cap style numbers using Indian Cr/Lakh convention."""
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "N/A"
    if abs(value) >= 1e7:
        return f"{value / 1e7:,.2f} Cr"
    if abs(value) >= 1e5:
        return f"{value / 1e5:,.2f} L"
    return f"{value:,.0f}"


def pct_color(value: float) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return COLORS["muted"]
    return COLORS["positive"] if value >= 0 else COLORS["negative"]


# --------------------------------------------------------------------------
# Candlestick + indicators + projection chart
# --------------------------------------------------------------------------
def build_price_chart(
    df: pd.DataFrame,
    symbol: str,
    show_ema: bool = True,
    show_bollinger: bool = True,
    show_supertrend: bool = True,
    projection_df: pd.DataFrame | None = None,
    mc_percentiles: pd.DataFrame | None = None,
) -> go.Figure:
    """
    Build the main interactive Plotly chart: candlesticks + volume subplot +
    RSI/MACD subplot, with optional overlays for EMAs, Bollinger Bands,
    Supertrend, and forward-looking scenario projection bands.
    """
    has_rsi = "rsi_14" in df.columns
    has_macd = "macd" in df.columns

    row_heights = [0.55, 0.15]
    specs_rows = 2
    if has_rsi:
        row_heights.append(0.15)
        specs_rows += 1
    if has_macd:
        row_heights.append(0.15)
        specs_rows += 1

    fig = make_subplots(
        rows=specs_rows, cols=1, shared_xaxes=True,
        vertical_spacing=0.02, row_heights=row_heights,
        subplot_titles=None,
    )

    # --- Row 1: Candlesticks (thin wicks, TradingView-style hollow-less solid body) ---
    fig.add_trace(go.Candlestick(
        x=df.index, open=df["open"], high=df["high"], low=df["low"], close=df["close"],
        name=symbol,
        increasing=dict(line=dict(color=COLORS["bull"], width=1), fillcolor=COLORS["bull"]),
        decreasing=dict(line=dict(color=COLORS["bear"], width=1), fillcolor=COLORS["bear"]),
        whiskerwidth=0.8,
    ), row=1, col=1)

    if show_ema:
        for col, color, width in [("ema_20", "#F0A500", 1.1), ("ema_50", "#58A6FF", 1.1), ("ema_200", "#C678DD", 1.3)]:
            if col in df.columns:
                fig.add_trace(go.Scatter(
                    x=df.index, y=df[col], name=col.upper().replace("_", " "),
                    line=dict(color=color, width=width), opacity=0.9,
                ), row=1, col=1)

    if show_bollinger and "bb_upper" in df.columns:
        fig.add_trace(go.Scatter(x=df.index, y=df["bb_upper"], name="BB Upper",
                                  line=dict(color=COLORS["muted"], width=1, dash="dot"), opacity=0.7), row=1, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["bb_lower"], name="BB Lower",
                                  line=dict(color=COLORS["muted"], width=1, dash="dot"), opacity=0.7,
                                  fill="tonexty", fillcolor="rgba(120,123,134,0.06)"), row=1, col=1)

    if show_supertrend and "supertrend" in df.columns:
        bullish_mask = df["direction"] == 1
        fig.add_trace(go.Scatter(
            x=df.index[bullish_mask], y=df["supertrend"][bullish_mask], name="Supertrend (Bull)",
            mode="markers", marker=dict(color=COLORS["bull"], size=3),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=df.index[~bullish_mask], y=df["supertrend"][~bullish_mask], name="Supertrend (Bear)",
            mode="markers", marker=dict(color=COLORS["bear"], size=3),
        ), row=1, col=1)

    # --- Forward projection overlays (appended after the last historical date) ---
    if projection_df is not None and not projection_df.empty:
        last_date = df.index[-1]
        future_dates = pd.bdate_range(start=last_date, periods=len(projection_df))
        fig.add_trace(go.Scatter(
            x=future_dates, y=projection_df["bullish"], name="Bullish Scenario (ATR)",
            line=dict(color=COLORS["bull"], width=1.5, dash="dash"),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=future_dates, y=projection_df["base_case"], name="Base Case",
            line=dict(color=COLORS["base_line"], width=1.5, dash="dash"),
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=future_dates, y=projection_df["bearish"], name="Bearish Scenario (ATR)",
            line=dict(color=COLORS["bear"], width=1.5, dash="dash"),
            fill="tonexty", fillcolor=COLORS["bearish_band"],
        ), row=1, col=1)

    if mc_percentiles is not None and not mc_percentiles.empty:
        last_date = df.index[-1]
        future_dates = pd.bdate_range(start=last_date, periods=len(mc_percentiles))
        fig.add_trace(go.Scatter(
            x=future_dates, y=mc_percentiles["p90"], name="Monte Carlo p90",
            line=dict(color="rgba(8,153,129,0.5)", width=1), showlegend=True,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=future_dates, y=mc_percentiles["p10"], name="Monte Carlo p10",
            line=dict(color="rgba(242,54,69,0.5)", width=1),
            fill="tonexty", fillcolor="rgba(88,166,255,0.08)", showlegend=True,
        ), row=1, col=1)
        fig.add_trace(go.Scatter(
            x=future_dates, y=mc_percentiles["p50"], name="Monte Carlo Median",
            line=dict(color=COLORS["accent"], width=1.5, dash="dot"),
        ), row=1, col=1)

    # --- TradingView-style large faded watermark with the symbol name ---
    fig.add_annotation(
        text=symbol, xref="x domain", yref="y domain", x=0.02, y=0.95,
        showarrow=False, font=dict(size=34, color="rgba(209,212,220,0.06)"),
        row=1, col=1,
    )

    # --- Row 2: Volume (thin, semi-transparent, matching candle direction) ---
    vol_colors = ["rgba(8,153,129,0.5)" if c >= o else "rgba(242,54,69,0.5)" for o, c in zip(df["open"], df["close"])]
    fig.add_trace(go.Bar(x=df.index, y=df["volume"], name="Volume", marker_color=vol_colors,
                          marker_line_width=0), row=2, col=1)

    current_row = 3
    if has_rsi:
        fig.add_trace(go.Scatter(x=df.index, y=df["rsi_14"], name="RSI (14)",
                                  line=dict(color=COLORS["accent"], width=1.2)), row=current_row, col=1)
        fig.add_hline(y=70, line_dash="dot", line_color=COLORS["bear"], opacity=0.5, row=current_row, col=1)
        fig.add_hline(y=30, line_dash="dot", line_color=COLORS["bull"], opacity=0.5, row=current_row, col=1)
        current_row += 1

    if has_macd:
        fig.add_trace(go.Scatter(x=df.index, y=df["macd"], name="MACD",
                                  line=dict(color=COLORS["accent"], width=1.2)), row=current_row, col=1)
        fig.add_trace(go.Scatter(x=df.index, y=df["signal"], name="Signal",
                                  line=dict(color=COLORS["warn"], width=1.2)), row=current_row, col=1)
        hist_colors = ["rgba(8,153,129,0.6)" if v >= 0 else "rgba(242,54,69,0.6)" for v in df["histogram"].fillna(0)]
        fig.add_trace(go.Bar(x=df.index, y=df["histogram"], name="Histogram",
                              marker_color=hist_colors, marker_line_width=0), row=current_row, col=1)

    fig.update_layout(
        height=800, template="plotly_dark",
        paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["bg"],
        font=dict(color=COLORS["text"], family="-apple-system, BlinkMacSystemFont, 'Segoe UI', Helvetica, Arial, sans-serif", size=11),
        xaxis_rangeslider_visible=False,
        # TradingView-style compact top-left legend, no border/background clutter
        legend=dict(orientation="h", yanchor="bottom", y=1.01, xanchor="left", x=0,
                    font=dict(size=10), bgcolor="rgba(0,0,0,0)", borderwidth=0),
        margin=dict(l=10, r=55, t=30, b=10),
        hovermode="x unified",
        hoverlabel=dict(bgcolor=COLORS["panel"], font_size=11, bordercolor=COLORS["grid"]),
        dragmode="pan",
    )

    # TradingView puts the price axis on the RIGHT, with crosshair spike lines
    # on both axes and a subtle, thin gridline style throughout.
    fig.update_xaxes(
        showgrid=True, gridcolor=COLORS["grid"], gridwidth=0.5,
        showspikes=True, spikemode="across", spikesnap="cursor",
        spikecolor=COLORS["crosshair"], spikethickness=1, spikedash="dot",
        showline=True, linecolor=COLORS["grid"], zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True, gridcolor=COLORS["grid"], gridwidth=0.5, side="right",
        showspikes=True, spikemode="across", spikesnap="cursor",
        spikecolor=COLORS["crosshair"], spikethickness=1, spikedash="dot",
        showline=True, linecolor=COLORS["grid"], zeroline=False,
    )
    # Only the bottom-most subplot needs a visible date axis label; the rest
    # share it via `shared_xaxes`, matching TradingView's single-date-row look.
    return fig


def build_gauge(value: float, title: str, min_val: float = 0, max_val: float = 3,
                 thresholds: tuple = (1.0, 2.0)) -> go.Figure:
    """Build a compact gauge chart (used for RVOL / Volatility gauges)."""
    low_thresh, high_thresh = thresholds
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=0 if value is None or (isinstance(value, float) and np.isnan(value)) else value,
        title={"text": title, "font": {"size": 14, "color": COLORS["text"]}},
        number={"font": {"size": 24, "color": COLORS["text"]}},
        gauge={
            "axis": {"range": [min_val, max_val], "tickcolor": COLORS["muted"]},
            "bar": {"color": COLORS["accent"]},
            "bgcolor": COLORS["panel"],
            "steps": [
                {"range": [min_val, low_thresh], "color": "rgba(63,185,80,0.25)"},
                {"range": [low_thresh, high_thresh], "color": "rgba(210,153,34,0.25)"},
                {"range": [high_thresh, max_val], "color": "rgba(248,81,73,0.25)"},
            ],
        },
    ))
    fig.update_layout(height=180, margin=dict(l=15, r=15, t=40, b=10),
                       paper_bgcolor=COLORS["panel"], font=dict(color=COLORS["text"]))
    return fig


def build_sentiment_donut(pos: int, neg: int, neu: int) -> go.Figure:
    fig = go.Figure(go.Pie(
        labels=["Positive", "Negative", "Neutral"], values=[pos, neg, neu], hole=0.6,
        marker=dict(colors=[COLORS["positive"], COLORS["negative"], COLORS["neutral"]]),
        textinfo="value",
    ))
    fig.update_layout(height=220, margin=dict(l=10, r=10, t=10, b=10),
                       paper_bgcolor=COLORS["panel"], font=dict(color=COLORS["text"]),
                       showlegend=True, legend=dict(orientation="h", y=-0.1))
    return fig


def build_event_reaction_chart(reaction_df: pd.DataFrame) -> go.Figure:
    """Bar chart of historical event-window returns, colored by direction."""
    if reaction_df.empty:
        return go.Figure()
    colors = [COLORS["positive"] if v >= 0 else COLORS["negative"] for v in reaction_df["return_pct"]]
    fig = go.Figure(go.Bar(
        x=reaction_df["event_date"].dt.strftime("%d-%b-%Y"),
        y=reaction_df["return_pct"], marker_color=colors,
        text=reaction_df["return_pct"].round(2).astype(str) + "%", textposition="outside",
    ))
    fig.update_layout(
        height=280, template="plotly_dark", paper_bgcolor=COLORS["bg"], plot_bgcolor=COLORS["bg"],
        font=dict(color=COLORS["text"]), margin=dict(l=10, r=10, t=30, b=10),
        yaxis_title="Event-Window Return (%)", title="Historical Event Reaction (Pre → Post Window)",
    )
    return fig
