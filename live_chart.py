"""live_chart.py - auto-refreshing candlestick chart (Yahoo Finance intraday bars) with OI levels and EMAs.

Yahoo's NSE data can lag by several minutes, so the page always shows the last bar's time and the lag.
"""
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import ui

INTERVALS = {"1 min": ("1m", "1d"), "5 min": ("5m", "5d"), "15 min": ("15m", "10d"), "1 hour": ("60m", "1mo"), "Daily": ("1d", "1y")}
INTRADAY = {"1m", "5m", "15m", "60m"}


@st.cache_data(ttl=10, show_spinner=False)
def fetch_bars(ticker, interval, period):
    """OHLC bars with an IST, timezone-naive index. Empty frame if Yahoo returns nothing."""
    try:
        h = yf.Ticker(ticker).history(period=period, interval=interval, auto_adjust=False).dropna(subset=["Close"])
        if getattr(h.index, "tz", None) is not None:
            h.index = h.index.tz_convert("Asia/Kolkata").tz_localize(None)
        return h[["Open", "High", "Low", "Close", "Volume"]]
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=300, show_spinner=False)
def prior_levels(ticker):
    """Previous session's high / low / close from daily bars (None values if unavailable)."""
    d = fetch_bars(ticker, "1d", "1mo")
    if len(d) < 2:
        return dict(high=None, low=None, close=None, today_open=None)
    last_is_today = d.index[-1].date() == ui.now_ist().date()
    prev = d.iloc[-2] if last_is_today else d.iloc[-1]
    return dict(high=float(prev.High), low=float(prev.Low), close=float(prev.Close), today_open=float(d.iloc[-1].Open) if last_is_today else None)


def lag_minutes(df):
    if df.empty:
        return None
    last = df.index[-1].to_pydatetime().replace(tzinfo=ui.IST)
    return max(0.0, (ui.now_ist() - last).total_seconds() / 60)


def build_figure(df, title, interval, levels=None, ema=True):
    fig = go.Figure(go.Candlestick(x=df.index, open=df.Open, high=df.High, low=df.Low, close=df.Close, name=title,
                                   increasing_line_color="#2da44e", decreasing_line_color="#e5534b"))
    if ema and len(df) > 25:
        fig.add_scatter(x=df.index, y=df.Close.ewm(span=9).mean(), name="EMA 9", line=dict(color="#1f6feb", width=1.2))
        fig.add_scatter(x=df.index, y=df.Close.ewm(span=21).mean(), name="EMA 21", line=dict(color="#f0883e", width=1.2))
    lo, hi = float(df.Low.min()), float(df.High.max())
    pad = (hi - lo) * 0.08
    for name, (price, color) in (levels or {}).items():
        if price is None or not (lo - 4 * pad <= price <= hi + 4 * pad):
            continue
        fig.add_hline(y=price, line_dash="dot", line_color=color, line_width=1.2, annotation_text=f"{name} {price:,.0f}",
                      annotation_position="right", annotation_font_size=10)
    fig.update_layout(height=520, margin=dict(l=0, r=0, t=10, b=0), xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=1.04),
                      yaxis=dict(range=[lo - pad, hi + pad], side="right"), hovermode="x unified")
    if interval in INTRADAY:                          # hide nights and weekends so candles are contiguous
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[15.5, 9.25], pattern="hour")])
    else:
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])])
    return fig


def render_live_chart(ticker, name, levels=None, key="live"):
    """Controls + a chart block that re-runs by itself every few seconds (st.fragment). `levels`: {label: (price, colour)}."""
    c = st.columns([1.3, 1.1, 1.1, 1.1, 1])
    tf = c[0].radio("Timeframe", list(INTERVALS), index=1, horizontal=True, key=f"{key}_tf")
    auto = c[1].toggle("Auto-refresh", True, key=f"{key}_auto", help="Re-draws the chart without reloading the page")
    every = c[2].selectbox("Every", [10, 15, 30, 60], index=1, format_func=lambda s: f"{s} sec", key=f"{key}_every", disabled=not auto)
    ema = c[3].toggle("EMA 9 / 21", True, key=f"{key}_ema")
    show_lv = c[4].toggle("Key levels", True, key=f"{key}_lv", help="Prior-day high/low, day open and option-chain walls")
    interval, period = INTERVALS[tf]

    def body():
        df = fetch_bars(ticker, interval, period)
        if df.empty:
            ui.health("Yahoo live bars", False, "no data")
            st.warning("No price bars returned by Yahoo Finance right now. Try another timeframe or check your internet connection.")
            return
        ui.health("Yahoo live bars", True, f"{len(df)} bars")
        last, first = df.iloc[-1], df.iloc[0]
        pl = prior_levels(ticker)
        base = pl["close"] if pl["close"] else float(first.Open)
        chg = float(last.Close) - base
        day = df[df.index.date == df.index[-1].date()] if interval in INTRADAY else df.tail(1)
        status, colour, detail = ui.market_status()
        lag = lag_minutes(df)
        st.markdown(f'<div class="hero"><div class="big">{name} {last.Close:,.2f} '
                    f'<span style="color:{"#2da44e" if chg >= 0 else "#e5534b"}; font-size:1.2rem">{"▲" if chg >= 0 else "▼"} {chg:+,.2f} ({chg / base * 100:+.2f}%)</span></div>'
                    f'<div class="sub">{ui.chip("Market " + status, colour)} {detail} · last bar {df.index[-1]:%d %b %H:%M} IST'
                    f'{f" · data {lag:.0f} min old" if lag is not None else ""} · updated {ui.now_ist():%H:%M:%S}</div></div>', unsafe_allow_html=True)
        m = st.columns(5)
        m[0].metric("Day high", f"{day.High.max():,.0f}")
        m[1].metric("Day low", f"{day.Low.min():,.0f}")
        m[2].metric("Day range", f"{day.High.max() - day.Low.min():,.0f} pts")
        m[3].metric("Prev close", f"{pl['close']:,.0f}" if pl["close"] else "-")
        m[4].metric("From day high", f"{(last.Close / day.High.max() - 1) * 100:+.2f}%")
        if status == "Open" and lag is not None and lag > 20:
            st.warning(f"The latest bar is {lag:.0f} minutes old. Yahoo's NSE data can be delayed; do not use this chart for split-second entries.")
        lv = {}
        if show_lv:
            lv = dict(levels or {})
            if pl["high"]:
                lv["Prev high"] = (pl["high"], "#8b949e")
                lv["Prev low"] = (pl["low"], "#8b949e")
            if pl["today_open"]:
                lv["Day open"] = (pl["today_open"], "#8957e5")
        st.plotly_chart(build_figure(df.tail(300), name, interval, lv, ema), key=f"{key}_fig")
        st.caption("Candles: green closed up, red closed down. Dotted lines are key levels. The index has no volume data, so volume is not shown.")

    deco = getattr(st, "fragment", None) or getattr(st, "experimental_fragment", None)
    if deco is not None:
        deco(run_every=(every if auto else None))(body)()
    else:
        if st.button("Refresh chart", key=f"{key}_btn"):
            fetch_bars.clear()
        body()
