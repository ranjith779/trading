"""intraday_page.py - Real-time Intraday Signal Generator with chart analysis and a full trade plan.

Combines 5m/15m technicals (VWAP, EMA 9/21 cross, SuperTrend, RSI) + news sentiment + fundamental hygiene.
Every stock gets Entry, Stop Loss, Target 1, Target 2, R:R and a risk-based quantity, shown both
in tables and drawn on an annotated candlestick chart (with a written chart reading).
Rule-based signals only: they are not predictions. Paper trade before risking money.
"""
from __future__ import annotations

import datetime as dt
import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf
from plotly.subplots import make_subplots

import engine as E
import ui

# Default liquid intraday universe (High beta, top volume)
INTRADAY_UNIVERSE = [
    "RELIANCE", "HDFCBANK", "ICICIBANK", "INFY", "TCS", "SBIN", "AXISBANK",
    "TMPV", "TATASTEEL", "MARUTI", "BAJFINANCE", "BHARTIARTL",
    "SUNPHARMA", "KOTAKBANK", "LT", "ITC"
]

SQUARE_OFF = dt.time(15, 15)      # intraday positions should be flat by this time (IST)
MIS_LEVERAGE = 5.0                # assumed intraday (MIS) leverage for margin / quantity cap
RESULT_VERSION = 2                # bump when the structure of a scan result changes
GREEN, RED, GREY, AMBER, PURPLE, BLUE = "#2da44e", "#e5534b", "#8b949e", "#d29922", "#8957e5", "#1f6feb"


def inr(x, d=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"₹{x:,.{d}f}"


def style_signal(df: pd.DataFrame, color: str | None = None):
    """Colour the Signal column (BUY green, SELL red, NEUTRAL grey). Works on new pandas (Styler.map) and old (Styler.applymap)."""
    palette = {"BUY": GREEN, "SELL": RED, "NEUTRAL": GREY}
    sty = df.style
    fn = getattr(sty, "map", None) or sty.applymap
    return fn(lambda v: f"color: {color or palette.get(v, 'inherit')}; font-weight: bold;", subset=["Signal"])


# ───────────────────────── INTRADAY INDICATORS ─────────────────────────
def calc_vwap(df: pd.DataFrame) -> pd.Series:
    typical = (df["High"] + df["Low"] + df["Close"]) / 3.0
    vol = df["Volume"].replace(0, np.nan).fillna(1)
    # Group by date for intraday session VWAP
    dates = df.index.date
    cum_pv = (typical * vol).groupby(dates).cumsum()
    cum_v = vol.groupby(dates).cumsum()
    return cum_pv / cum_v


def calc_atr(df: pd.DataFrame, n: int = 14) -> pd.Series:
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def calc_rsi(series: pd.Series, n: int = 14) -> pd.Series:
    delta = series.diff()
    up = delta.clip(lower=0)
    down = -delta.clip(upper=0)
    rs = up.ewm(alpha=1 / n, adjust=False).mean() / down.ewm(alpha=1 / n, adjust=False).mean().replace(0, np.nan)
    return 100 - (100 / (1 + rs))


def calc_supertrend(df: pd.DataFrame, period: int = 10, mult: float = 3.0):
    """SuperTrend line and direction (+1 bullish, -1 bearish)."""
    atr = calc_atr(df, period).values
    hl2 = ((df["High"] + df["Low"]) / 2.0).values
    close = df["Close"].values
    ub, lb = hl2 + mult * atr, hl2 - mult * atr
    n = len(df)
    fu, fl = ub.copy(), lb.copy()
    direction = np.ones(n, dtype=int)
    line = np.full(n, np.nan)
    line[0] = fl[0]
    for i in range(1, n):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or close[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or close[i - 1] < fl[i - 1]) else fl[i - 1]
        if direction[i - 1] == 1:
            direction[i] = -1 if close[i] < fl[i] else 1
        else:
            direction[i] = 1 if close[i] > fu[i] else -1
        line[i] = fl[i] if direction[i] == 1 else fu[i]
    return pd.Series(line, index=df.index), pd.Series(direction, index=df.index)


def session_levels(df: pd.DataFrame, interval: str) -> dict:
    """Day high/low, opening range (first 15 minutes) and previous-day high/low/close."""
    last_day = df.index[-1].date()
    today = df[df.index.date == last_day]
    before = df[df.index.date < last_day]
    orb_n = 3 if interval == "5m" else 1
    orb = today.head(orb_n)
    lv = dict(day_high=float(today["High"].max()), day_low=float(today["Low"].min()),
              orb_high=float(orb["High"].max()), orb_low=float(orb["Low"].min()), orb_done=bool(len(today) > orb_n),
              prev_high=None, prev_low=None, prev_close=None)
    if len(before):
        pday = before[before.index.date == before.index.date[-1]]
        lv.update(prev_high=float(pday["High"].max()), prev_low=float(pday["Low"].min()), prev_close=float(pday["Close"].iloc[-1]))
    return lv


# ───────────────────────── SIGNAL ENGINE ─────────────────────────
def scan_intraday_ticker(sym: str, interval: str = "5m") -> dict | None:
    try:
        ticker = yf.Ticker(f"{sym}.NS")
        # Fetch 5 days of intraday interval bars
        df = ticker.history(period="5d", interval=interval, auto_adjust=True)
        if df.empty:
            return None
        df = df[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
        if getattr(df.index, "tz", None) is not None:
            df.index = df.index.tz_convert("Asia/Kolkata").tz_localize(None)
        if len(df) < 30:
            return None

        # 1. Technical calculations
        df["VWAP"] = calc_vwap(df)
        df["EMA9"] = df["Close"].ewm(span=9, adjust=False).mean()
        df["EMA21"] = df["Close"].ewm(span=21, adjust=False).mean()
        df["RSI"] = calc_rsi(df["Close"])
        df["ATR"] = calc_atr(df)
        df["ST"], df["ST_DIR"] = calc_supertrend(df)

        last = df.iloc[-1]
        prev = df.iloc[-2]
        close = float(last["Close"])
        vwap = float(last["VWAP"]) if pd.notna(last["VWAP"]) else close
        ema9 = float(last["EMA9"])
        ema21 = float(last["EMA21"])
        rsi_val = float(last["RSI"]) if pd.notna(last["RSI"]) else 50.0
        atr_val = float(last["ATR"]) if pd.notna(last["ATR"]) else (close * 0.008)

        vol_base = float(df["Volume"].iloc[-21:-1].mean())
        vol_ratio = float(last["Volume"]) / vol_base if vol_base > 0 else None

        # Scoring Technicals (-100 to +100)
        t_pts = 0
        t_pts += 30 if close > vwap else -30
        t_pts += 25 if ema9 > ema21 else -25
        t_pts += 20 if ema9 > prev["EMA9"] else -20
        if 55 <= rsi_val <= 70:
            t_pts += 25
        elif 30 <= rsi_val <= 45:
            t_pts -= 25

        # 2. Fundamental Factor (Quality filter to guard against garbage/manipulated spikes)
        info = ticker.info or {}
        roe = info.get("returnOnEquity") or 0.12
        de = (info.get("debtToEquity") or 50)
        pe = info.get("trailingPE") or 25

        f_pts = 0
        f_pts += 35 if roe >= 0.12 else 0
        f_pts += 35 if de <= 120 else 0
        f_pts += 30 if (0 < pe <= 60) else 0

        # 3. Sentiment Factor
        name = info.get("shortName") or sym
        ss_score, _, _ = E.news_sentiment(f"{name} OR {sym}", days=2)
        sent_norm = (ss_score - 50) * 2  # normalize from (0..100) to (-100..+100)

        # Composite Intraday Score (60% Tech, 25% Sentiment, 15% Fundamentals)
        total_score = (t_pts * 0.60) + (sent_norm * 0.25) + ((f_pts - 50) * 2 * 0.15)

        # Trigger Condition Logic. Stop = 1.5 ATR, Target 1 = 1R, Target 2 = 2R
        buf = round(atr_val * 1.5, 2)
        if total_score >= 35 and close > vwap and rsi_val >= 50:
            signal = "BUY"
        elif total_score <= -35 and close < vwap and rsi_val <= 50:
            signal = "SELL"
        else:
            signal = "NEUTRAL"                       # levels below are a long-side REFERENCE only
        sgn = -1 if signal == "SELL" else 1
        entry = round(close, 2)
        stop_loss = round(entry - sgn * buf, 2)
        target1 = round(entry + sgn * buf, 2)
        target2 = round(entry + sgn * buf * 2.0, 2)

        risk_per_share = abs(entry - stop_loss)
        rr = round(abs(target2 - entry) / max(risk_per_share, 0.01), 2)

        return {
            "Symbol": sym,
            "Name": name,
            "Price": close,
            "Signal": signal,
            "Score": round(total_score, 1),
            "TechScore": t_pts,
            "SentScore": round(sent_norm, 1),
            "FundScore": f_pts,
            "Entry": entry,
            "StopLoss": stop_loss,
            "Target1": target1,
            "Target": target2,                       # Target 2 (kept under the old key for the P/L calculator)
            "R:R": f"1:{rr}",
            "RSI": round(rsi_val, 1),
            "VWAP": round(vwap, 2),
            "ATR": round(atr_val, 2),
            "EMA9": ema9,
            "EMA21": ema21,
            "ST": float(last["ST"]),
            "STDir": int(last["ST_DIR"]),
            "VolRatio": vol_ratio,
            "Levels": session_levels(df, interval),
            "LastBar": df.index[-1],
            "df": df,
        }
    except Exception:
        return None


# ───────────────────────── TRADE PLAN HELPERS ─────────────────────────
def plan_of(r: dict) -> dict:
    """Entry / stop / targets of a scan result. sign = +1 long, -1 short."""
    return dict(entry=r["Entry"], sl=r["StopLoss"], t1=r["Target1"], t2=r["Target"],
                sign=-1 if r["Signal"] == "SELL" else 1, label=r["Signal"])


def size_qty(entry: float, risk_per_share: float, capital: float, risk_pct: float) -> int:
    """Shares limited by the per-trade risk budget and by MIS margin."""
    if entry <= 0 or risk_per_share <= 0:
        return 0
    by_risk = int((capital * risk_pct / 100.0) // risk_per_share)
    by_margin = int((capital * MIS_LEVERAGE) // entry)
    return max(min(by_risk, by_margin), 0)


def triggers(r: dict):
    """(buy-above, sell-below) trigger levels: opening-range break once formed, otherwise the day's high / low."""
    lv = r["Levels"]
    if lv["orb_done"]:
        return lv["orb_high"], lv["orb_low"]
    return lv["day_high"], lv["day_low"]


def exit_plan(r: dict) -> str:
    s = r["Signal"]
    if s == "BUY":
        return "Book half at Target 1 and move SL to entry; exit the rest at Target 2 or SL; flat by 15:15; exit early on a candle close below VWAP."
    if s == "SELL":
        return "Cover half at Target 1 and move SL to entry; exit the rest at Target 2 or SL; flat by 15:15; exit early on a candle close above VWAP."
    b, sl = triggers(r)
    return f"No trade. Long only above {b:,.2f}, short only below {sl:,.2f} (with the other filters agreeing)."


def plan_table(results: list, capital: float, risk_pct: float) -> pd.DataFrame:
    rows = []
    for r in results:
        pl = plan_of(r)
        entry, sl, t1, t2 = pl["entry"], pl["sl"], pl["t1"], pl["t2"]
        rps = max(abs(entry - sl), 0.05)
        active = r["Signal"] in ("BUY", "SELL")
        qty = size_qty(entry, rps, capital, risk_pct) if active else None
        buy_above, sell_below = triggers(r)
        rows.append({
            "Symbol": r["Symbol"], "Signal": r["Signal"], "Price": round(r["Price"], 2),
            "Entry": entry, "Stop Loss": sl, "Target 1": t1, "Target 2": t2,
            "SL %": round(rps / entry * 100, 2), "T2 %": round(abs(t2 - entry) / entry * 100, 2), "R:R": r["R:R"],
            "Qty": qty, "Risk ₹": round(qty * rps) if qty is not None else None,
            "Reward ₹": round(qty * abs(t2 - entry)) if qty is not None else None,
            "Buy above": round(buy_above, 2), "Sell below": round(sell_below, 2),
            "Score": r["Score"], "RSI": r["RSI"], "VWAP": r["VWAP"],
            "Exit plan": exit_plan(r), "Last bar": f"{r['LastBar']:%d %b %H:%M}",
        })
    out = pd.DataFrame(rows)
    for c in ("Qty", "Risk ₹", "Reward ₹"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int64")
    return out


def level_table(pl: dict, qty: int) -> pd.DataFrame:
    e, s = pl["entry"], pl["sign"]
    rows = []
    for name, px in (("Entry", e), ("Stop loss", pl["sl"]), ("Target 1", pl["t1"]), ("Target 2", pl["t2"])):
        rows.append({"Level": name, "Price": round(px, 2), "From entry %": round((px / e - 1) * 100, 2),
                     "Points / share": round((px - e) * s, 2), f"P/L for {qty} shares (₹)": int(round((px - e) * s * qty))})
    return pd.DataFrame(rows)


def data_lag_minutes(r: dict):
    try:
        last = r["LastBar"].to_pydatetime().replace(tzinfo=ui.IST)
        return max(0.0, (ui.now_ist() - last).total_seconds() / 60)
    except Exception:
        return None


# ───────────────────────── CHART ─────────────────────────
def build_chart(r: dict, pl: dict | None = None, sessions: int = 2, show_levels: bool = True, show_st: bool = True) -> go.Figure:
    """Candles + VWAP + EMAs + SuperTrend, volume and RSI panels, with Entry / SL / T1 / T2 drawn as lines and shaded risk / reward zones."""
    pl = pl or plan_of(r)
    df = r["df"]
    days = sorted(set(df.index.date))
    vis = df[np.isin(df.index.date, days[-sessions:])]
    entry, sl, t1, t2 = pl["entry"], pl["sl"], pl["t1"], pl["t2"]

    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.02, row_heights=[0.64, 0.16, 0.20])
    fig.add_trace(go.Candlestick(x=vis.index, open=vis["Open"], high=vis["High"], low=vis["Low"], close=vis["Close"], name="Price",
                                 increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    fig.add_trace(go.Scatter(x=vis.index, y=vis["VWAP"], name="VWAP", line=dict(color="orange", width=1.6)), row=1, col=1)
    fig.add_trace(go.Scatter(x=vis.index, y=vis["EMA9"], name="EMA 9", line=dict(color=BLUE, width=1)), row=1, col=1)
    fig.add_trace(go.Scatter(x=vis.index, y=vis["EMA21"], name="EMA 21", line=dict(color=PURPLE, width=1)), row=1, col=1)
    if show_st:
        fig.add_trace(go.Scatter(x=vis.index, y=vis["ST"].where(vis["ST_DIR"] == 1), name="SuperTrend up", mode="lines",
                                 line=dict(color=GREEN, width=1, dash="dot")), row=1, col=1)
        fig.add_trace(go.Scatter(x=vis.index, y=vis["ST"].where(vis["ST_DIR"] == -1), name="SuperTrend down", mode="lines",
                                 line=dict(color=RED, width=1, dash="dot")), row=1, col=1)
    # EMA 9 / 21 crossovers
    up = (vis["EMA9"] > vis["EMA21"]) & (vis["EMA9"].shift() <= vis["EMA21"].shift())
    dn = (vis["EMA9"] < vis["EMA21"]) & (vis["EMA9"].shift() >= vis["EMA21"].shift())
    if up.any():
        fig.add_trace(go.Scatter(x=vis.index[up], y=vis["Low"][up] * 0.998, mode="markers", name="EMA cross up",
                                 marker=dict(symbol="triangle-up", size=9, color=GREEN)), row=1, col=1)
    if dn.any():
        fig.add_trace(go.Scatter(x=vis.index[dn], y=vis["High"][dn] * 1.002, mode="markers", name="EMA cross down",
                                 marker=dict(symbol="triangle-down", size=9, color=RED)), row=1, col=1)

    # y-range that always contains the trade levels
    lo = min(float(vis["Low"].min()), sl, t2, entry)
    hi = max(float(vis["High"].max()), sl, t2, entry)
    pad = (hi - lo) * 0.04
    fig.update_yaxes(range=[lo - pad, hi + pad], row=1, col=1)

    # risk / reward zones and level lines
    fig.add_hrect(y0=min(entry, sl), y1=max(entry, sl), fillcolor="rgba(229,83,75,0.10)", line_width=0, row=1, col=1)
    fig.add_hrect(y0=min(entry, t2), y1=max(entry, t2), fillcolor="rgba(45,164,78,0.10)", line_width=0, row=1, col=1)
    tag = " (ref)" if pl["label"] == "NEUTRAL" else ""
    for label, y, color, dash in (("ENTRY", entry, BLUE, "solid"), ("SL", sl, RED, "dot"), ("T1", t1, "#56b870", "dash"), ("T2", t2, GREEN, "dash")):
        fig.add_hline(y=y, line_color=color, line_dash=dash, line_width=1.5, row=1, col=1, annotation_text=f"{label}{tag} {y:,.2f}",
                      annotation_position="right", annotation_font_size=10, annotation_font_color=color)
    if pl["label"] in ("BUY", "SELL"):
        fig.add_annotation(x=vis.index[-1], y=entry, xref="x", yref="y", text="▲ BUY" if pl["label"] == "BUY" else "▼ SELL",
                           showarrow=True, arrowhead=2, ax=-45, ay=-35 if pl["label"] == "BUY" else 35,
                           font=dict(color=GREEN if pl["label"] == "BUY" else RED, size=12), row=1, col=1)

    # reference levels
    if show_levels:
        lv = r["Levels"]
        for name, price in (("Day high", lv["day_high"]), ("Day low", lv["day_low"]), ("Prev high", lv["prev_high"]),
                            ("Prev low", lv["prev_low"]), ("ORB high", lv["orb_high"] if lv["orb_done"] else None),
                            ("ORB low", lv["orb_low"] if lv["orb_done"] else None)):
            if price is None or not (lo - pad <= price <= hi + pad):
                continue
            fig.add_hline(y=price, line_color=GREY, line_dash="dot", line_width=1, row=1, col=1, annotation_text=f"{name} {price:,.1f}",
                          annotation_position="top left", annotation_font_size=9, annotation_font_color=GREY)

    # volume and RSI panels
    fig.add_trace(go.Bar(x=vis.index, y=vis["Volume"], marker_color=[GREEN if c >= o else RED for o, c in zip(vis["Open"], vis["Close"])],
                         name="Volume", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=vis.index, y=vis["RSI"], name="RSI 14", line=dict(color=PURPLE, width=1.3)), row=3, col=1)
    for y in (70, 50, 30):
        fig.add_hline(y=y, line_color=GREY, line_dash="dot" if y != 50 else "dash", line_width=0.8, row=3, col=1)
    fig.update_yaxes(range=[0, 100], row=3, col=1)
    fig.update_yaxes(title_text="Vol", row=2, col=1)
    fig.update_yaxes(title_text="RSI", row=3, col=1)

    # hide nights, weekends and holidays so candles are contiguous
    present = set(days)
    missing = [d.strftime("%Y-%m-%d") for d in pd.bdate_range(vis.index[0].normalize(), vis.index[-1].normalize()) if d.date() not in present]
    breaks = [dict(bounds=["sat", "mon"]), dict(bounds=[15.5, 9.25], pattern="hour")]
    if missing:
        breaks.append(dict(values=missing))
    fig.update_xaxes(rangebreaks=breaks, rangeslider_visible=False)
    fig.update_layout(height=780, margin=dict(l=0, r=100, t=30, b=0), hovermode="x unified", legend=dict(orientation="h", y=1.04),
                      title=dict(text=f"{r['Symbol']}  ·  {r['Signal']}", font=dict(size=14)))
    return fig


# ───────────────────────── WRITTEN CHART READING ─────────────────────────
def chart_reading(r: dict) -> list:
    """List of (colour, text). Describes what the chart shows right now; it does not predict."""
    p, vw, lv = r["Price"], r["VWAP"], r["Levels"]
    out = []
    gap = (p / vw - 1) * 100
    if p > vw:
        out.append(("green", f"Price {inr(p)} is **above VWAP** {inr(vw)} ({gap:+.2f}%): buyers are in control of the session."))
    else:
        out.append(("red", f"Price {inr(p)} is **below VWAP** {inr(vw)} ({gap:+.2f}%): sellers are in control of the session."))
    if r["EMA9"] > r["EMA21"]:
        out.append(("green", "**EMA 9 is above EMA 21**: short-term trend is up."))
    else:
        out.append(("red", "**EMA 9 is below EMA 21**: short-term trend is down."))
    if r["STDir"] == 1:
        out.append(("green", f"**SuperTrend is bullish**: it sits at {inr(r['ST'])} and acts as dynamic support."))
    else:
        out.append(("red", f"**SuperTrend is bearish**: it sits at {inr(r['ST'])} and acts as dynamic resistance."))
    rsi = r["RSI"]
    if rsi >= 70:
        out.append(("amber", f"RSI **{rsi:.0f}**: overbought. Momentum is strong but the move may be stretched, so avoid chasing."))
    elif rsi >= 55:
        out.append(("green", f"RSI **{rsi:.0f}**: bullish momentum zone."))
    elif rsi > 45:
        out.append(("amber", f"RSI **{rsi:.0f}**: neutral, no momentum edge."))
    elif rsi > 30:
        out.append(("red", f"RSI **{rsi:.0f}**: bearish momentum zone."))
    else:
        out.append(("amber", f"RSI **{rsi:.0f}**: oversold. Selling is stretched, so avoid chasing shorts."))
    vr = r["VolRatio"]
    if vr is not None:
        if vr >= 1.5:
            out.append(("green", f"Last candle volume is **{vr:.1f}x** the recent average: participation is strong, so moves are more reliable."))
        elif vr < 0.6:
            out.append(("amber", f"Last candle volume is only **{vr:.1f}x** the recent average: thin trading, so breakouts may fail."))
    if lv["orb_done"]:
        if p > lv["orb_high"]:
            out.append(("green", f"Price is **above the opening range** high {inr(lv['orb_high'])}: opening-range breakout."))
        elif p < lv["orb_low"]:
            out.append(("red", f"Price is **below the opening range** low {inr(lv['orb_low'])}: opening-range breakdown."))
        else:
            out.append(("amber", f"Price is **inside the opening range** ({inr(lv['orb_low'])} to {inr(lv['orb_high'])}): no breakout yet."))
    rng = lv["day_high"] - lv["day_low"]
    if rng > 0:
        pos = (p - lv["day_low"]) / rng * 100
        out.append(("green" if pos >= 66 else "red" if pos <= 33 else "amber",
                    f"Price is **{pos:.0f}%** of the way up today's range ({inr(lv['day_low'])} to {inr(lv['day_high'])})."))
    if lv["prev_high"] is not None:
        if p > lv["prev_high"]:
            out.append(("green", f"Trading **above the previous day's high** {inr(lv['prev_high'])}: bullish."))
        elif p < lv["prev_low"]:
            out.append(("red", f"Trading **below the previous day's low** {inr(lv['prev_low'])}: bearish."))
        else:
            out.append(("amber", f"Trading **inside the previous day's range** ({inr(lv['prev_low'])} to {inr(lv['prev_high'])})."))

    # nearest support / resistance
    cands = [("Day high", lv["day_high"]), ("Day low", lv["day_low"]), ("Opening range high", lv["orb_high"]), ("Opening range low", lv["orb_low"]),
             ("Prev day high", lv["prev_high"]), ("Prev day low", lv["prev_low"]), ("Prev close", lv["prev_close"]), ("VWAP", vw)]
    cands = [(n, v) for n, v in cands if v is not None]
    above = sorted([(v, n) for n, v in cands if v > p])
    below = sorted([(v, n) for n, v in cands if v < p], reverse=True)
    if above or below:
        res = f"{above[0][1]} {inr(above[0][0])}" if above else "none nearby"
        sup = f"{below[0][1]} {inr(below[0][0])}" if below else "none nearby"
        out.append(("amber", f"Nearest resistance: **{res}**. Nearest support: **{sup}**."))

    pl = plan_of(r)
    risk_pct = abs(pl["entry"] - pl["sl"]) / pl["entry"] * 100
    sig = r["Signal"]
    if sig == "BUY":
        out.append(("green", f"**BUY plan:** enter near {inr(pl['entry'])}, stop loss {inr(pl['sl'])} ({risk_pct:.2f}% below), Target 1 {inr(pl['t1'])}, "
                             f"Target 2 {inr(pl['t2'])} (R:R {r['R:R']}). Book half at Target 1 and move the stop to entry. Be flat by 15:15 IST, or exit earlier on a candle close below VWAP."))
        if above and above[0][0] < pl["t2"]:
            out.append(("amber", f"{above[0][1]} at {inr(above[0][0])} sits before Target 2, so consider booking more at or near that level."))
    elif sig == "SELL":
        out.append(("red", f"**SELL plan:** enter near {inr(pl['entry'])}, stop loss {inr(pl['sl'])} ({risk_pct:.2f}% above), Target 1 {inr(pl['t1'])}, "
                           f"Target 2 {inr(pl['t2'])} (R:R {r['R:R']}). Cover half at Target 1 and move the stop to entry. Be flat by 15:15 IST, or exit earlier on a candle close above VWAP."))
        if below and below[0][0] > pl["t2"]:
            out.append(("amber", f"{below[0][1]} at {inr(below[0][0])} sits before Target 2, so consider covering more at or near that level."))
    else:
        b, s = triggers(r)
        out.append(("amber", f"**No clean trade:** price, VWAP, EMAs, RSI and the composite score are not aligned. Watch for a long above {inr(b)} (RSI 55 or more) "
                             f"or a short below {inr(s)} (RSI 45 or less). The levels drawn on the chart are a long-side reference only."))
    out.append(("amber", f"Score breakdown: technical {r['TechScore']:+d}, sentiment {r['SentScore']:+.0f}, fundamentals {r['FundScore']}/100, composite **{r['Score']:+.1f}** "
                         "(a BUY needs 35 or more, a SELL needs -35 or less)."))
    return out


def read_line(colour: str, text: str):
    try:
        ui.readrow(colour, text)
    except Exception:
        st.markdown(f"{ {'green': '🟢', 'red': '🔴'}.get(colour, '🟡') } {text}")


# ───────────────────────── STREAMLIT UI PAGE ─────────────────────────
SHOW_COLS = ["Symbol", "Signal", "Price", "Entry", "Stop Loss", "Target 1", "Target 2", "SL %", "T2 %", "R:R", "Qty", "Risk ₹", "Reward ₹", "Score", "RSI", "VWAP"]
PLAN_COLS = ["Symbol", "Signal", "Entry", "Stop Loss", "Target 1", "Target 2", "SL %", "T2 %", "R:R", "Qty", "Risk ₹", "Reward ₹", "Exit plan"]


def render_intraday_page():
    st.title("⚡ Intraday Signal Generator (Multi-Factor)")
    st.caption("5m/15m technicals (VWAP, EMA cross, SuperTrend, RSI) + news sentiment + balance-sheet hygiene, with chart analysis and a full Entry / Stop Loss / Target plan.")

    # Top Control Bar
    col1, col2, col3, col4 = st.columns([1.5, 1.2, 1.2, 1.5])
    timeframe = col1.selectbox("Candle Timeframe", ["5m", "15m"], index=0)
    capital = col2.number_input("Intraday Capital (₹)", 5000, 10_000_000, 100_000, 5000)
    risk_pct = col3.slider("Risk Per Trade (%)", 0.25, 3.0, 1.0, 0.25)
    run_btn = col4.button("⚡ Scan Live Market Signals", type="primary")

    if run_btn or "intraday_results" not in st.session_state or st.session_state.get("intraday_ver") != RESULT_VERSION:
        with st.spinner("Screening high-liquidity universe across Technical, Sentiment, and Fundamentals..."):
            with ThreadPoolExecutor(max_workers=6) as executor:
                res = list(executor.map(lambda s: scan_intraday_ticker(s, timeframe), INTRADAY_UNIVERSE))
            st.session_state["intraday_results"] = [r for r in res if r is not None]
            st.session_state["intraday_ver"] = RESULT_VERSION

    results = st.session_state.get("intraday_results", [])
    if not results:
        st.warning("No intraday signals found. Check internet connection or press 'Scan Live Market Signals'.")
        return

    lag = data_lag_minutes(results[0])
    if lag is not None and lag > 30:
        st.info(f"The latest bar is {lag:.0f} minutes old (market closed or data delayed). Levels below are based on the last available candle, "
                f"{results[0]['LastBar']:%d %b %H:%M} IST.")

    buys = [r for r in results if r["Signal"] == "BUY"]
    sells = [r for r in results if r["Signal"] == "SELL"]

    # Market Pulse Metrics
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Scanned Stocks", len(results))
    m2.metric("🟢 Active BUY Signals", len(buys))
    m3.metric("🔴 Active SELL Signals", len(sells))
    m4.metric("Capital at Risk per Trade", inr(capital * (risk_pct / 100.0)))

    plan = plan_table(results, capital, risk_pct)

    t_all, t_buys, t_sells, t_chart, t_plan, t_calc = st.tabs([
        "📋 All Market Signals", "🟢 Confirmed BUY Stocks", "🔴 Confirmed SELL Stocks",
        "📈 Chart Analysis", "🧾 Trade Plan (Entry / SL / Exit)", "📊 Interactive P/L Calculator"
    ])

    with t_all:
        df_all = plan[SHOW_COLS].sort_values("Score", ascending=False)
        st.dataframe(style_signal(df_all), hide_index=True)
        st.caption("Entry, Stop Loss and targets for NEUTRAL rows are a long-side reference only (no trade). Qty is sized from your capital and risk % "
                   f"(capped at {MIS_LEVERAGE:g}x MIS margin).")

    with t_buys:
        if buys:
            df_buy = plan[plan.Signal == "BUY"][SHOW_COLS].sort_values("Score", ascending=False)
            st.dataframe(style_signal(df_buy), hide_index=True)
        else:
            st.info("No stocks currently meet the strict BUY criteria (Price > VWAP, RSI >= 50, Score >= 35).")

    with t_sells:
        if sells:
            df_sell = plan[plan.Signal == "SELL"][SHOW_COLS].sort_values("Score", ascending=True)
            st.dataframe(style_signal(df_sell), hide_index=True)
        else:
            st.info("No stocks currently meet the strict SELL criteria (Price < VWAP, RSI <= 50, Score <= -35).")

    # ───── Chart analysis ─────
    with t_chart:
        order = sorted(results, key=lambda x: (x["Signal"] == "NEUTRAL", -abs(x["Score"])))
        by_sym = {x["Symbol"]: x for x in order}
        c1, c2, c3, c4 = st.columns([1.8, 1.2, 1, 1])
        sym = c1.selectbox("Stock", list(by_sym), format_func=lambda s: f"{s}  ·  {by_sym[s]['Signal']}  ({by_sym[s]['Score']:+.0f})", key="ia_chart_sym")
        sessions = c2.slider("Sessions shown", 1, 5, 2, key="ia_sessions")
        show_lv = c3.toggle("Key levels", True, key="ia_lv")
        show_st = c4.toggle("SuperTrend", True, key="ia_st")
        r = by_sym[sym]
        pl = plan_of(r)
        rps = max(abs(pl["entry"] - pl["sl"]), 0.05)
        qty = max(size_qty(pl["entry"], rps, capital, risk_pct), 1)

        k = st.columns(6)
        k[0].metric("Signal", r["Signal"], f"score {r['Score']:+.0f}", delta_color="off")
        k[1].metric("Entry", inr(pl["entry"]))
        k[2].metric("Stop loss", inr(pl["sl"]), f"{(pl['sl'] / pl['entry'] - 1) * 100:+.2f}%", delta_color="off")
        k[3].metric("Target 1", inr(pl["t1"]), f"{(pl['t1'] / pl['entry'] - 1) * 100:+.2f}%", delta_color="off")
        k[4].metric("Target 2", inr(pl["t2"]), f"{(pl['t2'] / pl['entry'] - 1) * 100:+.2f}%", delta_color="off")
        k[5].metric("R:R", r["R:R"])

        st.plotly_chart(build_chart(r, pl, sessions, show_lv, show_st), key="ia_chart_main")
        st.caption("Blue line = entry, red dotted = stop loss, green dashed = targets. Red band is the risk zone, green band the reward zone. "
                   "Triangles mark EMA 9/21 crossovers. Grey dotted lines are key levels (day high/low, previous day, opening range).")

        a, b = st.columns([1.6, 1])
        with a:
            with st.expander("📖 Chart analysis (plain language)", expanded=True):
                for colour, text in chart_reading(r):
                    read_line(colour, text)
                st.caption("This describes what the chart shows now. It is rule-based, not a prediction, and not financial advice.")
        with b:
            st.markdown("**Trade levels**")
            st.dataframe(level_table(pl, qty), hide_index=True)
            st.caption(f"Quantity {qty} sized from ₹{capital:,.0f} capital and {risk_pct:g}% risk. Square off by {SQUARE_OFF:%H:%M} IST. "
                       "Add brokerage, STT and slippage to real results.")

    # ───── Trade plan table ─────
    with t_plan:
        st.subheader("🧾 Trade plan: entry, stop loss, targets and exit")
        act = plan[plan.Signal.isin(["BUY", "SELL"])]
        if act.empty:
            st.info("No active BUY or SELL signals right now. The watchlist below shows the price each stock must cross to trigger a trade.")
        else:
            act = act.assign(_a=act.Score.abs()).sort_values("_a", ascending=False).drop(columns="_a")
            st.dataframe(style_signal(act[PLAN_COLS]), hide_index=True)
        with st.expander("👀 Watchlist: trigger levels for stocks with no signal", expanded=act.empty):
            wl = plan[plan.Signal == "NEUTRAL"][["Symbol", "Price", "Buy above", "Sell below", "Score", "RSI", "VWAP", "Exit plan"]]
            st.dataframe(wl, hide_index=True)
            st.caption("Trigger = opening-range high / low once the first 15 minutes are done, otherwise the day's high / low. A trigger alone is not a signal: RSI, VWAP and the score must agree.")
        st.download_button("⬇ Download full plan (CSV)", plan.to_csv(index=False).encode("utf-8"), "intraday_trade_plan.csv", "text/csv", key="ia_dl_plan")
        st.caption("Stops use 1.5 x ATR; Target 1 = 1R, Target 2 = 2R. Estimated risk is not a guaranteed maximum loss: gaps and slippage can fill you worse than the stop.")

    # ───── P/L calculator ─────
    with t_calc:
        st.subheader("🎯 Trade Simulation & Real-time P/L Calculator")
        sym_list = [x["Symbol"] for x in results]
        selected_sym = st.selectbox("Select Stock for P/L Calculation", sym_list)
        trade_data = next((x for x in results if x["Symbol"] == selected_sym), None)

        if trade_data:
            entry_p = trade_data["Entry"]
            sl_p = trade_data["StopLoss"]
            tgt_p = trade_data["Target"]
            side = trade_data["Signal"]

            # Calculate Max Quantity allowed by user's Risk Setting
            risk_amt = capital * (risk_pct / 100.0)
            per_share_risk = max(abs(entry_p - sl_p), 0.05)
            suggested_qty = int(max(risk_amt // per_share_risk, 1))

            col_a, col_b, col_c = st.columns(3)
            with col_a:
                trade_side = st.selectbox("Position Side", ["BUY (Long)", "SELL (Short)"], index=0 if side != "SELL" else 1, key=f"calc_side_{selected_sym}")
                qty = st.number_input("Traded Quantity (Shares)", min_value=1, max_value=50000, value=suggested_qty, step=1, key=f"calc_qty_{selected_sym}")
            with col_b:
                in_entry = st.number_input("Entry Price (₹)", value=float(entry_p), step=0.1, key=f"calc_entry_{selected_sym}")
                in_sl = st.number_input("Stop Loss (₹)", value=float(sl_p), step=0.1, key=f"calc_sl_{selected_sym}")
            with col_c:
                in_target = st.number_input("Target Price (₹)", value=float(tgt_p), step=0.1, key=f"calc_tgt_{selected_sym}")
                curr_ltp = st.number_input("Simulated Current Market Price (LTP)", value=float(trade_data["Price"]), step=0.1, key=f"calc_ltp_{selected_sym}")

            # Mathematical Calculation of P/L
            is_long = "BUY" in trade_side
            cur_pnl = ((curr_ltp - in_entry) if is_long else (in_entry - curr_ltp)) * qty
            max_profit = ((in_target - in_entry) if is_long else (in_entry - in_target)) * qty
            max_risk = ((in_entry - in_sl) if is_long else (in_sl - in_entry)) * qty
            return_pct = (cur_pnl / (in_entry * qty)) * 100.0 if (in_entry * qty) > 0 else 0.0

            st.divider()
            p1, p2, p3, p4 = st.columns(4)
            p1.metric("Unrealized MTM P/L", inr(cur_pnl), f"{return_pct:+.2f}%", delta_color="normal")
            p2.metric("Target Profit (Potential)", inr(max_profit), f"+{abs(max_profit / (in_entry * qty) * 100):.2f}%")
            p3.metric("Stop Loss Loss (Risk)", inr(-abs(max_risk)), f"-{abs(max_risk / (in_entry * qty) * 100):.2f}%")
            p4.metric("Capital Required (Margin)", inr(in_entry * qty / MIS_LEVERAGE), f"Assuming {MIS_LEVERAGE:g}x MIS Intraday Leverage")

            # Chart with the (editable) Entry, Targets and Stop-loss levels
            st.markdown(f"#### 📈 {selected_sym} Intraday Session Chart")
            calc_plan = dict(entry=in_entry, sl=in_sl, t1=in_entry + (in_target - in_entry) / 2.0, t2=in_target,
                             sign=1 if is_long else -1, label="BUY" if is_long else "SELL")
            st.plotly_chart(build_chart(trade_data, calc_plan, sessions=1), key="ia_calc_chart")
