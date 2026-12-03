"""swing_page.py - Swing trading strategy page (daily charts): Trend Pullback + Breakout.

Self-contained module used by app.py:   import swing_page as SWP   ...   SWP.render(swing_cap, risk_pct, cost_pct)

* Scans a liquid NSE universe on COMPLETED daily candles (the forming candle of today is dropped while the market is open).
* Gives Buy-above (buy-stop), Stop Loss, Target 1, Target 2, risk-based quantity and a written chart analysis.
* Includes a built-in back-test of the exact same rules (with costs) so the strategy can be judged, not just trusted.
Long-only (delivery trades cannot be shorted overnight in the cash market). Rule-based, not a prediction, not financial advice.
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

import ui

GREEN, RED, GREY, AMBER, PURPLE, BLUE = "#2da44e", "#e5534b", "#8b949e", "#d29922", "#8957e5", "#1f6feb"


def inr(x, d=2):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"₹{x:,.{d}f}"


# ───────────────────────── indicators ─────────────────────────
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


def level_table(pl: dict, qty: int) -> pd.DataFrame:
    e, s = pl["entry"], pl["sign"]
    rows = []
    for name, px in (("Buy above", e), ("Stop loss", pl["sl"]), ("Target 1", pl["t1"]), ("Target 2", pl["t2"])):
        rows.append({"Level": name, "Price": round(px, 2), "From entry %": round((px / e - 1) * 100, 2),
                     "Points / share": round((px - e) * s, 2), f"P/L for {qty} shares (₹)": int(round((px - e) * s * qty))})
    return pd.DataFrame(rows)


def read_line(colour: str, text: str):
    try:
        ui.readrow(colour, text)
    except Exception:
        st.markdown(f"{ {'green': '🟢', 'red': '🔴'}.get(colour, '🟡') } {text}")


# ───────────────────────── SWING STRATEGY (daily): TREND PULLBACK + BREAKOUT ─────────────────────────
# Long-only (cash-market delivery trades cannot be shorted overnight). Signals use COMPLETED daily candles only.
SWING_UNIVERSE = ("RELIANCE TCS HDFCBANK INFY ICICIBANK SBIN ITC LT AXISBANK KOTAKBANK BHARTIARTL HINDUNILVR MARUTI SUNPHARMA TITAN "
                  "ASIANPAINT BAJFINANCE NTPC ONGC POWERGRID TATASTEEL WIPRO HCLTECH ULTRACEMCO ADANIPORTS COALINDIA JSWSTEEL TECHM "
                  "BAJAJ-AUTO CIPLA DRREDDY TMPV").split()
SWING_T1_R = 1.5          # Target 1 = 1.5 x initial risk (book half, stop to entry)
SWING_T2_R = 3.0          # Target 2 = 3 x initial risk
SWING_MAX_HOLD = 15       # time stop in sessions
SWING_COST_PCT = 0.25     # assumed round-trip cost + slippage, % of entry price (delivery STT, brokerage, spread)
SWING_MIN_BARS = 260      # need 200 bars for the 200 EMA plus history
TICK = 0.05

def swing_rules(max_hold: int, cost_pct: float) -> str:
    return f"""
**Idea:** buy strong stocks that are in a proven uptrend when they pause or break out, risk a small fixed amount, let winners run, cut losers fast.

**1. Trend filter (all must be true):** close above the 200 EMA, 50 EMA above the 200 EMA, 50 EMA rising over 10 days, close above the 50 EMA.

**2. Setup A, Pullback:** in the last 5 sessions price touched the 20 EMA and RSI(14) dipped below 50. Trigger candle: closes above the previous high and above the 20 EMA with RSI turning up.

**3. Setup B, Breakout:** close above the previous 20-day high on volume of at least 1.5x the 20-day average, RSI below 78 and price not more than 8% above the 20 EMA.

**4. Entry:** buy-stop just above the signal candle's high on the next session. Skip if it opens more than 0.5 ATR above that level (do not chase).

**5. Stop loss:** below the lowest low of the last 5 sessions minus 0.25 ATR. The setup is skipped if the stop is closer than 0.5 ATR or farther than 3.5 ATR.

**6. Exits:** book half at Target 1 (1.5R) and move the stop to entry; exit the rest at Target 2 (3R), or on a daily close below the 20 EMA, or after {max_hold} sessions.

**7. Position size:** risk a fixed % of capital per trade (default 1%), capped at a maximum % of capital in one stock. Hold 3 to 4 positions at most.

**8. Market filter:** by default new buys are held back while the Nifty 50 closes below its 50 EMA.

No strategy is "best" in every market. The Track record tab back-tests exactly these rules (with {cost_pct:g}% round-trip costs) so you can judge them yourself.
"""


def _tick(x: float) -> float:
    return round(round(x / TICK) * TICK, 2)


def fetch_daily(sym: str, period: str = "5y"):
    """Daily OHLCV with a timezone-naive date index. The still-forming candle of today is dropped while the market is open."""
    try:
        t = sym if sym.startswith("^") else f"{sym}.NS"
        h = yf.Ticker(t).history(period=period, interval="1d", auto_adjust=True)
        h = h[["Open", "High", "Low", "Close", "Volume"]].dropna(subset=["Close"])
        if getattr(h.index, "tz", None) is not None:
            h.index = h.index.tz_localize(None)
        h.index = h.index.normalize()
        try:
            now = ui.now_ist()
            if len(h) and h.index[-1].date() == now.date() and now.time() < dt.time(15, 35):
                h = h.iloc[:-1]
        except Exception:
            pass
        return h if len(h) >= SWING_MIN_BARS else None
    except Exception:
        return None


def swing_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Indicators and the boolean setup columns for every daily bar."""
    d = df.copy()
    c, h, l, v = d["Close"], d["High"], d["Low"], d["Volume"]
    d["EMA20"] = c.ewm(span=20, adjust=False).mean()
    d["EMA50"] = c.ewm(span=50, adjust=False).mean()
    d["EMA200"] = c.ewm(span=200, adjust=False).mean()
    d["RSI"] = calc_rsi(c)
    d["ATR"] = calc_atr(d)
    d["VolAvg"] = v.rolling(20).mean()
    d["HH20"] = h.shift(1).rolling(20).max()
    d["Low5"] = l.rolling(5).min()
    d["trend"] = (c > d["EMA200"]) & (d["EMA50"] > d["EMA200"]) & (d["EMA50"] > d["EMA50"].shift(10)) & (c > d["EMA50"])
    touched = d["Low5"] <= d["EMA20"] * 1.005
    dipped = d["RSI"].rolling(5).min() < 50
    turn = (c > h.shift()) & (c > d["EMA20"]) & (d["RSI"] > d["RSI"].shift())
    d["pull"] = d["trend"] & touched & dipped & turn
    d["brk"] = d["trend"] & (c > d["HH20"]) & (v >= 1.5 * d["VolAvg"]) & (d["RSI"] < 78) & (c < d["EMA20"] * 1.08)
    d["sig"] = d["pull"] | d["brk"]
    d["trigger"] = np.round(np.round((h + TICK) / TICK) * TICK, 2)
    d["stop"] = d["Low5"] - 0.25 * d["ATR"]
    return d


def backtest_swing(d: pd.DataFrame, sym: str = "", max_hold: int = SWING_MAX_HOLD, cost_pct: float = SWING_COST_PCT) -> pd.DataFrame:
    """Trade-by-trade simulation of the rules on one stock. No look-ahead: a signal on bar i is traded from bar i+1 with a buy-stop.
    Conservative: if the stop and a target are both reachable inside one bar, the stop is assumed hit first. One position at a time."""
    O, H, L, C = (d[x].to_numpy(float) for x in ("Open", "High", "Low", "Close"))
    ema20, atr, trig, stp = (d[x].to_numpy(float) for x in ("EMA20", "ATR", "trigger", "stop"))
    sig, pull = d["sig"].to_numpy(bool), d["pull"].to_numpy(bool)
    idx, n = d.index, len(d)
    rows, free = [], 0
    for i in range(200, n - 2):
        if not sig[i] or i < free or not (np.isfinite(atr[i]) and np.isfinite(stp[i])):
            continue
        j = i + 1
        if H[j] < trig[i]:
            continue                                         # buy-stop never triggered
        fill = max(O[j], trig[i])
        if fill > trig[i] + 0.5 * atr[i]:
            continue                                         # gapped too far: do not chase
        risk = fill - stp[i]
        if risk <= 0 or not (0.5 * atr[i] <= risk <= 3.5 * atr[i]):
            continue
        t1, t2 = fill + SWING_T1_R * risk, fill + SWING_T2_R * risk
        stop_px, t1_hit, exit_k, rest_px, reason = float(stp[i]), False, None, None, ""
        last = min(j + max_hold, n) - 1
        for k in range(j, last + 1):
            if L[k] <= stop_px:
                rest_px = stop_px if k == j else min(O[k], stop_px)
                reason, exit_k = ("Break-even stop" if t1_hit else "Stop loss"), k
                break
            if (not t1_hit) and H[k] >= t1:
                t1_hit, stop_px = True, fill                 # stop moves to entry from the next bar
            if t1_hit and H[k] >= t2:
                rest_px, reason, exit_k = t2, "Target 2", k
                break
            if t1_hit and C[k] < ema20[k]:
                rest_px, reason, exit_k = C[k], "Closed below EMA20", k
                break
            if k == last:
                rest_px, reason, exit_k = C[k], ("Time exit" if (k - j + 1) >= max_hold else "Data end"), k
        if exit_k is None:
            continue
        r_rest = (rest_px - fill) / risk
        r_gross = (0.5 * SWING_T1_R + 0.5 * r_rest) if t1_hit else r_rest
        r_net = r_gross - (fill * cost_pct / 100.0) / risk
        rows.append(dict(Symbol=sym, Setup="Pullback" if pull[i] else "Breakout", Signal=idx[i], Entry=idx[j], Exit=idx[exit_k], Fill=float(fill),
                         Stop=float(stp[i]), R=float(r_net), R_gross=float(r_gross), Days=int(exit_k - j + 1), T1=bool(t1_hit), Reason=reason))
        free = exit_k + 1
    return pd.DataFrame(rows)


def swing_metrics(tr: pd.DataFrame, seed: int = 11) -> dict:
    if tr is None or len(tr) == 0:
        return dict(trades=0)
    r = tr["R"].to_numpy(float)
    wins, losses = r[r > 0], r[r <= 0]
    cum = np.cumsum(r)
    peak = np.maximum.accumulate(np.concatenate([[0.0], cum]))[1:]
    out = dict(trades=int(len(r)), win=float((r > 0).mean() * 100), exp=float(r.mean()), total=float(r.sum()),
               avg_win=float(wins.mean()) if len(wins) else 0.0, avg_loss=float(losses.mean()) if len(losses) else 0.0,
               pf=float(wins.sum() / abs(losses.sum())) if losses.sum() < 0 else (float("inf") if wins.sum() > 0 else 0.0),
               dd=float((cum - peak).min()), days=float(tr["Days"].mean()), ci_lo=float("nan"), ci_hi=float("nan"))
    if len(r) >= 10:
        boot = np.random.default_rng(seed).choice(r, size=(2000, len(r)), replace=True).mean(axis=1)
        out["ci_lo"], out["ci_hi"] = float(np.percentile(boot, 5)), float(np.percentile(boot, 95))
    return out


def swing_latest(sym: str, d: pd.DataFrame) -> dict:
    """Status, levels and score of the latest completed daily candle."""
    row = d.iloc[-1]
    close, atr, rsi = float(row["Close"]), float(row["ATR"]), float(row["RSI"])
    trend = bool(row["trend"])
    nan = float("nan")
    if bool(row["sig"]):
        status, setup, trig = "BUY SETUP", ("Pullback" if bool(row["pull"]) else "Breakout"), float(row["trigger"])
    else:
        near = trend and (close <= row["EMA20"] * 1.02 or rsi < 50)
        if near:
            status, setup = "WATCH", "Pullback forming"
        elif trend:
            status, setup = "NO SETUP", "Uptrend, extended"
        else:
            status, setup = "AVOID", "No uptrend"
        trig = _tick(float(d["High"].iloc[-3:].max()) + TICK) if status == "WATCH" else nan
    stop = float(row["Low5"]) - 0.25 * atr if status in ("BUY SETUP", "WATCH") else nan
    t1 = t2 = rps = rpct = nan
    note = ""
    if np.isfinite(trig) and np.isfinite(stop):
        rps = trig - stop
        if status == "BUY SETUP" and not (0.5 * atr <= rps <= 3.5 * atr):
            status, note = "SKIP (risk)", "Stop is too tight or too wide for this setup."
        t1, t2, rpct = trig + SWING_T1_R * rps, trig + SWING_T2_R * rps, rps / trig * 100
    vol_ratio = float(row["Volume"] / row["VolAvg"]) if row["VolAvg"] and row["VolAvg"] > 0 else None
    ext = (close / float(row["EMA20"]) - 1) * 100
    score = 0
    score += 10 * (close > row["EMA200"]) + 10 * (row["EMA50"] > row["EMA200"]) + 10 * (row["EMA50"] > d["EMA50"].iloc[-11]) + 5 * (close > row["EMA50"])
    score += 30 if status in ("BUY SETUP", "SKIP (risk)") else 12 if status == "WATCH" else 0
    score += 10 if 50 <= rsi <= 70 else 5 if 45 <= rsi < 50 else 0
    score += 10 if (vol_ratio or 0) >= 1.2 else 5 if (vol_ratio or 0) >= 0.8 else 0
    score += 5 if -1 <= ext <= 3 else 0
    return dict(Symbol=sym, Status=status, Setup=setup, Close=close, Trigger=trig, Stop=stop, T1=t1, T2=t2, RiskPS=rps, RiskPct=rpct,
                ATR=atr, ATRpct=atr / close * 100, RSI=rsi, VolRatio=vol_ratio, Ext=ext, Score=int(round(score / 90 * 100)), Trend=trend,
                EMA20=float(row["EMA20"]), EMA50=float(row["EMA50"]), EMA200=float(row["EMA200"]), Note=note, LastBar=d.index[-1], df=d)


def scan_swing(sym: str, max_hold: int = SWING_MAX_HOLD, cost_pct: float = SWING_COST_PCT):
    try:
        raw = fetch_daily(sym)
        if raw is None:
            return None
        d = swing_frame(raw)
        r = swing_latest(sym, d)
        r["trades"] = backtest_swing(d, sym, max_hold, cost_pct)
        r["bt"] = swing_metrics(r["trades"])
        return r
    except Exception:
        return None


def market_regime():
    """Nifty 50 trend filter."""
    d = fetch_daily("^NSEI", "2y")
    if d is None:
        return None
    c = d["Close"]
    e50, e200 = c.ewm(span=50, adjust=False).mean(), c.ewm(span=200, adjust=False).mean()
    return dict(ok=bool(c.iloc[-1] > e50.iloc[-1]), strong=bool(c.iloc[-1] > e50.iloc[-1] > e200.iloc[-1]),
                close=float(c.iloc[-1]), ema50=float(e50.iloc[-1]), ema200=float(e200.iloc[-1]), date=d.index[-1])


def swing_qty(entry: float, rps: float, capital: float, risk_pct: float, max_pos_pct: float) -> int:
    if not (entry > 0 and rps > 0):
        return 0
    by_risk = int((capital * risk_pct / 100.0) // rps)
    by_cap = int((capital * max_pos_pct / 100.0) // entry)
    return max(min(by_risk, by_cap), 0)


def effective_status(r: dict, need_mkt: bool, mkt_ok: bool) -> str:
    return "WAIT (market weak)" if (r["Status"] == "BUY SETUP" and need_mkt and not mkt_ok) else r["Status"]


def swing_exit(max_hold: int) -> str:
    return (f"Book half at Target 1 (+{SWING_T1_R:g}R) and move SL to entry; exit the rest at Target 2 (+{SWING_T2_R:g}R) "
            f"or on a daily close below the 20 EMA; time stop {max_hold} sessions.")


def swing_table(results: list, capital: float, risk_pct: float, max_pos_pct: float, need_mkt: bool, mkt_ok: bool, max_hold: int = SWING_MAX_HOLD) -> pd.DataFrame:
    rank = {"BUY SETUP": 0, "WAIT (market weak)": 1, "SKIP (risk)": 2, "WATCH": 3, "NO SETUP": 4, "AVOID": 5}
    rows = []
    for r in results:
        stt = effective_status(r, need_mkt, mkt_ok)
        has = np.isfinite(r["Trigger"])
        qty = swing_qty(r["Trigger"], r["RiskPS"], capital, risk_pct, max_pos_pct) if stt == "BUY SETUP" else None
        bt = r["bt"]
        rows.append({"Symbol": r["Symbol"], "Status": stt, "Setup": r["Setup"], "Close": round(r["Close"], 2),
                     "Buy above": round(r["Trigger"], 2) if has else np.nan, "Stop Loss": round(r["Stop"], 2) if has else np.nan,
                     "Target 1": round(r["T1"], 2) if has else np.nan, "Target 2": round(r["T2"], 2) if has else np.nan,
                     "R:R": f"1:{SWING_T2_R:g}" if has else "-", "Risk %": round(r["RiskPct"], 2) if has else np.nan,
                     "Qty": qty, "Capital ₹": round(qty * r["Trigger"]) if qty else None, "Risk ₹": round(qty * r["RiskPS"]) if qty else None,
                     "Reward ₹ (T2)": round(qty * (r["T2"] - r["Trigger"])) if qty else None,
                     "Score": r["Score"], "RSI": round(r["RSI"], 1), "vs EMA20 %": round(r["Ext"], 1),
                     "BT trades": bt.get("trades", 0), "BT win %": round(bt["win"], 0) if bt.get("trades") else np.nan,
                     "BT exp R": round(bt["exp"], 2) if bt.get("trades") else np.nan, "Exit plan": swing_exit(max_hold) if has else "-", "_rank": rank.get(stt, 9)})
    out = pd.DataFrame(rows).sort_values(["_rank", "Score"], ascending=[True, False]).drop(columns="_rank").reset_index(drop=True)
    for c in ("Qty", "Capital ₹", "Risk ₹", "Reward ₹ (T2)"):
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("Int64")
    return out


def style_status(df: pd.DataFrame):
    def f(v):
        s = str(v)
        col = GREEN if s == "BUY SETUP" else AMBER if s.startswith(("WATCH", "WAIT", "SKIP")) else RED if s == "AVOID" else GREY
        return f"color: {col}; font-weight: bold;"
    sty = df.style
    fn = getattr(sty, "map", None) or sty.applymap
    return fn(f, subset=["Status"])


def build_swing_chart(r: dict, pl: dict | None, months: int = 8, show_trades: bool = True) -> go.Figure:
    d = r["df"]
    vis = d.iloc[-int(months * 21):]
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.02, row_heights=[0.64, 0.16, 0.20])
    fig.add_trace(go.Candlestick(x=vis.index, open=vis["Open"], high=vis["High"], low=vis["Low"], close=vis["Close"], name="Price",
                                 increasing_line_color=GREEN, decreasing_line_color=RED), row=1, col=1)
    for col, color, nm in (("EMA20", "orange", "EMA 20"), ("EMA50", BLUE, "EMA 50"), ("EMA200", PURPLE, "EMA 200")):
        fig.add_trace(go.Scatter(x=vis.index, y=vis[col], name=nm, line=dict(color=color, width=1.3)), row=1, col=1)
    lo, hi = float(vis["Low"].min()), float(vis["High"].max())
    if pl:
        lo, hi = min(lo, pl["sl"]), max(hi, pl["t2"])
    pad = (hi - lo) * 0.04
    fig.update_yaxes(range=[lo - pad, hi + pad], row=1, col=1)
    tr = r["trades"]
    if show_trades and len(tr):
        e = tr[tr["Entry"] >= vis.index[0]]
        if len(e):
            fig.add_trace(go.Scatter(x=e["Entry"], y=e["Fill"], mode="markers", name="Past strategy entries",
                                     marker=dict(symbol="triangle-up", size=10, color=[GREEN if x > 0 else RED for x in e["R"]], line=dict(width=1, color="white")),
                                     text=[f"{s}: {q} {x:+.2f}R" for s, q, x in zip(e["Setup"], e["Reason"], e["R"])], hoverinfo="text+x"), row=1, col=1)
    if pl:
        fig.add_hrect(y0=pl["sl"], y1=pl["entry"], fillcolor="rgba(229,83,75,0.10)", line_width=0, row=1, col=1)
        fig.add_hrect(y0=pl["entry"], y1=pl["t2"], fillcolor="rgba(45,164,78,0.10)", line_width=0, row=1, col=1)
        for label, y, color, dash in (("BUY ABOVE", pl["entry"], BLUE, "solid"), ("SL", pl["sl"], RED, "dot"), ("T1", pl["t1"], "#56b870", "dash"), ("T2", pl["t2"], GREEN, "dash")):
            fig.add_hline(y=y, line_color=color, line_dash=dash, line_width=1.5, row=1, col=1, annotation_text=f"{label} {y:,.2f}",
                          annotation_position="right", annotation_font_size=10, annotation_font_color=color)
    fig.add_trace(go.Bar(x=vis.index, y=vis["Volume"], marker_color=[GREEN if c >= o else RED for o, c in zip(vis["Open"], vis["Close"])],
                         name="Volume", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=vis.index, y=vis["RSI"], name="RSI 14", line=dict(color=PURPLE, width=1.3)), row=3, col=1)
    for y in (70, 50, 30):
        fig.add_hline(y=y, line_color=GREY, line_dash="dot" if y != 50 else "dash", line_width=0.8, row=3, col=1)
    fig.update_yaxes(range=[0, 100], title_text="RSI", row=3, col=1)
    fig.update_yaxes(title_text="Vol", row=2, col=1)
    present = set(vis.index.date)
    missing = [x.strftime("%Y-%m-%d") for x in pd.bdate_range(vis.index[0], vis.index[-1]) if x.date() not in present]
    breaks = [dict(bounds=["sat", "mon"])] + ([dict(values=missing)] if missing else [])
    fig.update_xaxes(rangebreaks=breaks, rangeslider_visible=False)
    fig.update_layout(height=760, margin=dict(l=0, r=100, t=30, b=0), hovermode="x unified", legend=dict(orientation="h", y=1.04),
                      title=dict(text=f"{r['Symbol']}  ·  daily  ·  {r['Status']}", font=dict(size=14)))
    return fig


def swing_reading(r: dict, qty: int, need_mkt: bool, mkt, max_hold: int = SWING_MAX_HOLD) -> list:
    out = []
    c = r["Close"]
    if r["Trend"]:
        out.append(("green", f"**Primary uptrend:** close {inr(c)} is above the 50 EMA {inr(r['EMA50'])} and 200 EMA {inr(r['EMA200'])}, and the 50 EMA is rising."))
    else:
        out.append(("red", "**No confirmed uptrend** (price, 50 EMA and 200 EMA are not stacked bullishly). The strategy does not buy this stock."))
    e = r["Ext"]
    if e > 8:
        out.append(("amber", f"Price is **{e:.1f}%** above the 20 EMA: extended. Chasing here has poor risk-reward; wait for a pullback."))
    elif -1 <= e <= 3:
        out.append(("green", f"Price is **{e:+.1f}%** from the 20 EMA: close to the moving average, which is where pullback entries have the tightest stops."))
    else:
        out.append(("amber", f"Price is **{e:+.1f}%** from the 20 EMA."))
    rsi = r["RSI"]
    out.append(("green" if 50 <= rsi <= 70 else "amber", f"Daily RSI **{rsi:.0f}**: " + ("bullish momentum zone." if 50 <= rsi <= 70 else "overbought, be careful." if rsi > 70 else "momentum is soft, wait for it to turn up.")))
    if r["VolRatio"] is not None:
        out.append(("green" if r["VolRatio"] >= 1.2 else "amber", f"Last session volume was **{r['VolRatio']:.1f}x** the 20-day average."))
    out.append(("amber", f"Average daily range (ATR) is {inr(r['ATR'])} (**{r['ATRpct']:.1f}%** of price). Expect normal day-to-day noise of about that size."))
    if mkt:
        txt = ("Nifty 50 is above its 50 EMA and 200 EMA: supportive market." if mkt["strong"] else
               "Nifty 50 is above its 50 EMA but not fully trending: be selective." if mkt["ok"] else "Nifty 50 is below its 50 EMA: weak market, long swing setups fail more often.")
        out.append(("green" if mkt["strong"] else "amber" if mkt["ok"] else "red", txt))
    st_ = r["Status"]
    if st_ in ("BUY SETUP", "SKIP (risk)", "WATCH") and np.isfinite(r["Trigger"]):
        chase = r["Trigger"] + 0.5 * r["ATR"]
        if st_ == "BUY SETUP":
            wait = need_mkt and mkt and not mkt["ok"]
            out.append(("amber" if wait else "green",
                        f"**{r['Setup'].upper()} BUY SETUP:** place a buy-stop above **{inr(r['Trigger'])}** on the next session (skip it if the stock opens above {inr(chase)}). "
                        f"Stop loss **{inr(r['Stop'])}** ({r['RiskPct']:.2f}% risk), Target 1 **{inr(r['T1'])}**, Target 2 **{inr(r['T2'])}** (R:R 1:{SWING_T2_R:g}). "
                        + (f"Suggested size **{qty} shares** (about {inr(qty * r['Trigger'], 0)} deployed). " if qty else "")
                        + ("Held back because the Nifty filter is on and the market is weak." if wait else "")))
        elif st_ == "WATCH":
            out.append(("amber", f"**WATCH:** pullback forming inside an uptrend. Act only if a daily candle closes above the recent high **{inr(r['Trigger'])}** with RSI turning up. "
                                 f"Reference stop {inr(r['Stop'])}, targets {inr(r['T1'])} / {inr(r['T2'])}. These levels are not a signal yet."))
        else:
            out.append(("amber", f"**Setup found but skipped:** {r['Note']} Reference buy-above {inr(r['Trigger'])}, stop {inr(r['Stop'])}."))
        out.append(("amber", f"**Exit rules:** {swing_exit(max_hold)}"))
    elif st_ == "NO SETUP":
        out.append(("amber", "**No setup:** trend is up but price is extended above the 20 EMA. Wait for a pullback toward it."))
    else:
        out.append(("red", "**Avoid:** no uptrend. Swing longs against the trend are the strategy's biggest loss source."))
    bt = r["bt"]
    if bt.get("trades"):
        out.append(("amber", f"Back-test of these rules on **{r['Symbol']}** alone: {bt['trades']} trades, win rate {bt['win']:.0f}%, expectancy **{bt['exp']:+.2f}R** per trade after costs. "
                             "One stock has too few trades to trust; see the Track record tab for the combined result."))
    out.append(("amber", "Check results dates and news before entering. Do not hold through earnings or a large event unless you accept a gap past your stop."))
    return out


def swing_verdict(m: dict, m_oos: dict, cost_pct: float = SWING_COST_PCT) -> list:
    if not m or m.get("trades", 0) < 30:
        return ["Too few trades to conclude anything (aim for 100 or more)."]
    out = [f"Average result {m['exp']:+.2f}R per trade after costs (90% bootstrap range {m['ci_lo']:+.2f}R to {m['ci_hi']:+.2f}R)."]
    if m["ci_lo"] > 0:
        out.append("The whole range is above zero: this back-test shows evidence of an edge.")
    elif m["ci_hi"] < 0:
        out.append("The whole range is below zero: these rules lost money in this test.")
    else:
        out.append("The range includes zero: the result cannot be told apart from luck.")
    if m_oos.get("trades", 0) >= 10:
        out.append(f"Most recent 40% of trades (not used to judge the rules): {m_oos['trades']} trades, {m_oos['exp']:+.2f}R per trade, win rate {m_oos['win']:.0f}%."
                   + (" Weaker than the earlier period: be careful." if m_oos["exp"] < m["exp"] - 0.15 else ""))
    out.append("Limits: today's large caps only (survivorship bias), fixed rules not optimised, costs assumed at "
               f"{cost_pct:g}% per round trip, daily-bar fills are approximations. Past results do not predict future results.")
    return out


def render(default_capital: float = 200000.0, default_risk_pct: float = 1.0, default_cost_per_side_pct: float = 0.15):
    """Swing strategy page. Capital, risk % and cost per side come from the app sidebar (Capital and costs)."""
    capital, s_risk = float(default_capital), float(default_risk_pct)
    st.title("🌊 Swing strategy: Trend Pullback + Breakout")
    st.caption("Daily charts, hold about 3 to 15 sessions, long-only. Rules, levels, position size and a built-in back-test. "
               f"Using swing capital {inr(capital, 0)}, risk {s_risk:g}% per trade and {default_cost_per_side_pct:g}% cost per side from the sidebar (Capital and costs).")
    c1, c2, c3, c4 = st.columns([1.1, 1.1, 1.4, 1.4])
    s_pos = c1.slider("Max % of capital in one stock", 5, 50, 25, 5, key="sw_pos")
    max_hold = c2.slider("Max holding (sessions)", 5, 20, SWING_MAX_HOLD, key="sw_hold", help="Time stop. Changing it needs a new scan because the back-test is re-run.")
    need_mkt = c3.toggle("Only buy when Nifty > 50 EMA", True, key="sw_mkt")
    cost_rt = 2 * float(default_cost_per_side_pct)
    if c4.button("🌊 Scan swing setups", type="primary", key="sw_scan"):
        with st.spinner("Downloading 5 years of daily data, scanning setups and back-testing the rules on each stock..."):
            with ThreadPoolExecutor(max_workers=6) as ex:
                res = list(ex.map(lambda s: scan_swing(s, max_hold, cost_rt), SWING_UNIVERSE))
            st.session_state["swing"] = dict(results=[x for x in res if x], market=market_regime(), when=dt.datetime.now().strftime("%d %b %H:%M"),
                                             hold=max_hold, cost=cost_rt)
    with st.expander("📜 Strategy rules (read first)"):
        st.markdown(swing_rules(max_hold, cost_rt))
    store = st.session_state.get("swing")
    if not store or not store["results"]:
        st.info("Press **Scan swing setups**. It downloads daily history for the universe once (about a minute) and keeps the result while you browse.")
        return
    results, mk = store["results"], store["market"]
    hold, cost = store["hold"], store["cost"]
    if (hold, cost) != (max_hold, cost_rt):
        st.warning(f"The results below were scanned with max holding {hold} sessions and {cost:g}% round-trip cost. Press Scan again to apply the new settings.")
    mkt_ok = mk["ok"] if mk else True
    if mk:
        (st.success if mk["strong"] else st.warning)(
            f"Market filter: Nifty 50 {mk['close']:,.0f} vs 50 EMA {mk['ema50']:,.0f} and 200 EMA {mk['ema200']:,.0f} "
            f"({'strong uptrend' if mk['strong'] else 'above 50 EMA' if mk['ok'] else 'below 50 EMA: weak'}). Scanned {store['when']}; "
            f"signals use completed daily candles (last: {results[0]['LastBar']:%d %b %Y}).")
    else:
        st.warning("Could not load the Nifty 50 for the market filter; it is ignored.")
    tbl = swing_table(results, capital, s_risk, s_pos, need_mkt, mkt_ok, hold)
    k = st.columns(4)
    k[0].metric("Stocks scanned", len(tbl))
    k[1].metric("🟢 Buy setups", int((tbl.Status == "BUY SETUP").sum()))
    k[2].metric("🟡 Watch / waiting", int(tbl.Status.str.startswith(("WATCH", "WAIT", "SKIP")).sum()))
    k[3].metric("Risk per trade", inr(capital * s_risk / 100.0))

    s1, s2, s3 = st.tabs(["📋 Setups", "📈 Chart & plan", "🧪 Track record"])
    with s1:
        show = [c for c in tbl.columns if c != "Exit plan"]
        st.dataframe(style_status(tbl[show]), hide_index=True)
        st.caption("Buy above = buy-stop level for the next session. Qty only appears for live BUY SETUP rows. BT columns are the back-test of these rules on that stock alone (small samples). "
                   f"Exit plan for every trade: {swing_exit(hold)}")
        st.download_button("⬇ Download swing plan (CSV)", tbl.to_csv(index=False).encode("utf-8"), "swing_trade_plan.csv", "text/csv", key="sw_dl")
    with s2:
        by = {x["Symbol"]: x for x in results}
        stt_map = dict(zip(tbl.Symbol, tbl.Status))
        order = list(tbl.Symbol)
        a, b, c_ = st.columns([1.8, 1.2, 1.2])
        sym = a.selectbox("Stock", order, format_func=lambda s: f"{s}  ·  {stt_map[s]}", key="sw_sym")
        months = b.slider("Months shown", 3, 24, 8, key="sw_months")
        show_tr = c_.toggle("Past strategy entries", True, key="sw_tr")
        r = by[sym]
        has = np.isfinite(r["Trigger"])
        pl = dict(entry=r["Trigger"], sl=r["Stop"], t1=r["T1"], t2=r["T2"], sign=1, label=r["Status"]) if has else None
        qty = swing_qty(r["Trigger"], r["RiskPS"], capital, s_risk, s_pos) if has else 0
        m = st.columns(6)
        m[0].metric("Status", stt_map[sym])
        m[1].metric("Buy above", inr(r["Trigger"]) if has else "-")
        m[2].metric("Stop loss", inr(r["Stop"]) if has else "-", f"-{r['RiskPct']:.2f}%" if has else None, delta_color="off")
        m[3].metric("Target 1", inr(r["T1"]) if has else "-", f"+{SWING_T1_R * r['RiskPct']:.2f}%" if has else None, delta_color="off")
        m[4].metric("Target 2", inr(r["T2"]) if has else "-", f"+{SWING_T2_R * r['RiskPct']:.2f}%" if has else None, delta_color="off")
        m[5].metric("Suggested qty", f"{qty}" if has else "-")
        st.plotly_chart(build_swing_chart(r, pl, months, show_tr), key="sw_chart")
        st.caption("Blue line = buy-stop level, red dotted = stop, green dashed = targets, orange / blue / purple = 20 / 50 / 200 EMA. Triangles are past entries of this strategy (green = winner, red = loser after costs).")
        x1, x2 = st.columns([1.6, 1])
        with x1:
            with st.expander("📖 Swing analysis (plain language)", expanded=True):
                for colour, text in swing_reading(r, qty, need_mkt, mk, hold):
                    read_line(colour, text)
                st.caption("Rule-based description of the chart, not a prediction and not financial advice.")
        with x2:
            if has:
                st.markdown("**Trade levels**")
                st.dataframe(level_table(pl, max(qty, 1)), hide_index=True)
                st.caption(f"Sized for {s_risk:g}% risk of ₹{capital:,.0f}, max {s_pos}% of capital in one stock. Delivery trade: no leverage assumed.")
    with s3:
        frames = [x["trades"] for x in results if len(x["trades"])]
        if not frames:
            st.info("The rules produced no completed trades in the downloaded history.")
        else:
            allt = pd.concat(frames, ignore_index=True).sort_values("Exit").reset_index(drop=True)
            m = swing_metrics(allt)
            cut = allt["Entry"].quantile(0.6)
            m_is, m_oos = swing_metrics(allt[allt["Entry"] <= cut]), swing_metrics(allt[allt["Entry"] > cut])
            g = st.columns(6)
            g[0].metric("Trades", m["trades"])
            g[1].metric("Win rate", f"{m['win']:.0f}%")
            g[2].metric("Expectancy", f"{m['exp']:+.2f}R", help="Average result per trade in multiples of the initial risk, after assumed costs.")
            g[3].metric("Profit factor", "inf" if math.isinf(m["pf"]) else f"{m['pf']:.2f}")
            g[4].metric("Max drawdown", f"{m['dd']:.1f}R")
            g[5].metric("Avg hold", f"{m['days']:.1f} sessions")
            for line in swing_verdict(m, m_oos, cost):
                st.markdown(f"- {line}")
            eq = go.Figure(go.Scatter(x=allt["Exit"], y=allt["R"].cumsum(), mode="lines", line=dict(color=BLUE, width=1.6), name="Cumulative R"))
            eq.add_hline(y=0, line_color=GREY, line_width=1)
            eq.update_layout(height=320, margin=dict(l=0, r=0, t=30, b=0), title="Cumulative result of all back-tested trades (in R, after costs)", yaxis_title="R")
            st.plotly_chart(eq, key="sw_eq")
            seg = pd.DataFrame([dict(Segment="All", **{k_: m.get(k_) for k_ in ("trades", "win", "exp", "pf", "dd")}),
                                dict(Segment="Earlier 60%", **{k_: m_is.get(k_) for k_ in ("trades", "win", "exp", "pf", "dd")}),
                                dict(Segment="Latest 40%", **{k_: m_oos.get(k_) for k_ in ("trades", "win", "exp", "pf", "dd")})]).round(2)
            seg.columns = ["Segment", "Trades", "Win %", "Expectancy R", "Profit factor", "Max DD R"]
            st.markdown("**Earlier vs latest trades**")
            st.dataframe(seg, hide_index=True)
            per = allt.groupby("Symbol").R.agg(Trades="count", **{"Win %": lambda s: (s > 0).mean() * 100}, **{"Exp R": "mean"}, **{"Total R": "sum"}).round(2).reset_index()
            by_setup = allt.groupby("Setup").R.agg(Trades="count", **{"Win %": lambda s: (s > 0).mean() * 100}, **{"Exp R": "mean"}).round(2).reset_index()
            y1, y2 = st.columns([1.3, 1])
            y1.markdown("**By stock**")
            y1.dataframe(per.sort_values("Total R", ascending=False), hide_index=True)
            y2.markdown("**By setup**")
            y2.dataframe(by_setup, hide_index=True)
            y2.markdown("**How trades ended**")
            y2.dataframe(allt.Reason.value_counts().rename_axis("Reason").reset_index(name="Trades"), hide_index=True)
            st.download_button("⬇ Download all back-tested trades (CSV)", allt.to_csv(index=False).encode("utf-8"), "swing_backtest_trades.csv", "text/csv", key="sw_dl_bt")
