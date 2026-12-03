"""options_setup.py - monthly option-buying setup (Call / Put / Straddle) for swing_scanner.py.
Usage in swing_scanner.py:
    from options_setup import render_options_tab
    render_options_tab(df, symbol)   # df = daily OHLCV with columns Open, High, Low, Close, Volume
Premiums are Black-Scholes ESTIMATES using historical volatility as an IV proxy.
Always compare with the live option chain before trading. Not financial advice."""
import math, os
from datetime import date, timedelta
import numpy as np
import pandas as pd

LOG_FILE = "option_paper_trades.csv"
LOT_FILE = "lot_sizes.csv"  # optional: columns Symbol,Lot (copy from NSE F&O lot-size list)
RATE = 0.065  # approx risk-free rate


def _cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(spot, strike, t, vol, kind):
    """Return (price, delta) for a call/put."""
    t = max(t, 1 / 365)
    d1 = (math.log(spot / strike) + (RATE + vol ** 2 / 2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    if kind == "CALL":
        return spot * _cdf(d1) - strike * math.exp(-RATE * t) * _cdf(d2), _cdf(d1)
    return strike * math.exp(-RATE * t) * _cdf(-d2) - spot * _cdf(-d1), _cdf(d1) - 1


def analyse(df):
    """Score the stock and return a dict with signal, score, reasons, indicators."""
    d = df.copy()
    d["ema20"] = d.Close.ewm(span=20).mean()
    d["ema50"] = d.Close.ewm(span=50).mean()
    tr = pd.concat([d.High - d.Low, (d.High - d.Close.shift()).abs(), (d.Low - d.Close.shift()).abs()], axis=1).max(axis=1)
    atr = tr.rolling(14).mean().iloc[-1]
    hv = d.Close.pct_change().rolling(30).std().iloc[-1] * math.sqrt(252)
    ma, sd = d.Close.rolling(20).mean(), d.Close.rolling(20).std()
    bbw = (4 * sd / ma)
    squeeze = bbw.iloc[-1] <= bbw.tail(120).quantile(0.2)
    last, prev20_hi, prev20_lo = d.iloc[-1], d.High.iloc[-21:-1].max(), d.Low.iloc[-21:-1].min()
    novol = d.Volume.tail(20).sum() == 0          # indices (for example Bank Nifty) carry no volume data
    vol_ok = True if novol else last.Volume > 1.5 * d.Volume.tail(20).mean()
    up = last.Close > last.ema20 > last.ema50 and d.ema50.iloc[-1] > d.ema50.iloc[-10]
    dn = last.Close < last.ema20 < last.ema50 and d.ema50.iloc[-1] < d.ema50.iloc[-10]
    reasons, signal, score = [], "NONE", 0
    if up:
        brk = last.Close >= prev20_hi and vol_ok
        pull = abs(last.Low - last.ema20) / last.Close < 0.015 and last.Close > last.ema20
        if brk or pull:
            signal, score = "CALL", 60 + 20 * brk + 10 * vol_ok + 10 * pull
            reasons = ["Uptrend: Close > EMA20 > EMA50"] + (["Breakout above 20d high on volume"] if brk else []) + (["Pullback holding EMA20"] if pull else [])
    elif dn:
        brk = last.Close <= prev20_lo and vol_ok
        pull = abs(last.High - last.ema20) / last.Close < 0.015 and last.Close < last.ema20
        if brk or pull:
            signal, score = "PUT", 60 + 20 * brk + 10 * vol_ok + 10 * pull
            reasons = ["Downtrend: Close < EMA20 < EMA50"] + (["Breakdown below 20d low on volume"] if brk else []) + (["Weak bounce rejected at EMA20"] if pull else [])
    if signal == "NONE" and squeeze:
        signal, score, reasons = "STRADDLE", 55, ["Volatility squeeze (tight range), big move likely, direction unknown"]
    trend = "UP" if up else "DOWN" if dn else "SIDEWAYS"
    if signal == "NONE":
        reasons = [f"No entry trigger today (trend on the daily chart: {trend}). Wait for a pullback to EMA20 or a 20-day breakout/breakdown."]
    return dict(signal=signal, trend=trend, score=min(score, 100), reasons=reasons, spot=float(last.Close), atr=float(atr), hv=float(hv), novol=bool(novol))


def plan(info, expiry, step=None, capital=500000, risk_pct=2.0):
    """Build a trade plan: strikes, estimated premium, breakeven, targets, lot-free sizing."""
    spot, hv = info["spot"], max(info["hv"], 0.12)
    t = max((expiry - date.today()).days, 1) / 365
    step = step or (5 if spot < 500 else 10 if spot < 1000 else 20 if spot < 2500 else 50)
    atm = round(spot / step) * step
    exp_move = spot * hv * math.sqrt(t)
    legs = {"CALL": [("CALL", atm)], "PUT": [("PUT", atm)], "STRADDLE": [("CALL", atm), ("PUT", atm)]}.get(info["signal"], [])
    rows, total = [], 0.0
    for kind, k in legs:
        prem, delta = bs(spot, k, t, hv, kind)
        total += prem
        rows.append(dict(Leg=kind, Strike=k, Est_Premium=round(prem, 2), Delta=round(delta, 2)))
    if not rows:
        return None
    be = {"CALL": atm + total, "PUT": atm - total, "STRADDLE": (atm - total, atm + total)}[info["signal"]]
    be_dist = abs(be - spot) if info["signal"] != "STRADDLE" else total
    return dict(legs=pd.DataFrame(rows), total_premium=round(total, 2), breakeven=be, expected_move=round(exp_move, 2),
               breakeven_reachable=be_dist <= exp_move, premium_pct=round(100 * total / spot, 2),
               target=round(total * 1.75, 2), stop=round(total * 0.65, 2), time_stop=date.today() + timedelta(days=10),
               exit_by=expiry - timedelta(days=10), max_risk=capital * risk_pct / 100)


def load_lots():
    try:
        d = pd.read_csv(LOT_FILE)
        return {str(a).upper(): int(b) for a, b in zip(d.Symbol, d.Lot)}
    except Exception:
        return {}


def scan_results(results):
    """Run the option-signal rules over the screener results (list of dicts with a 'hist' DataFrame)."""
    rows = []
    for r in results:
        try:
            i = analyse(r["hist"])
            rows.append(dict(Symbol=r["Symbol"], Signal=i["signal"], Score=i["score"], Spot=round(i["spot"], 2),
                             HV_pct=round(i["hv"] * 100, 1), Why="; ".join(i["reasons"])))
        except Exception:
            continue
    out = pd.DataFrame(rows)
    return out.sort_values(["Signal", "Score"], ascending=[True, False]) if not out.empty else out


def render_options_tab(df, symbol, capital=10000):
    import streamlit as st
    st.subheader(f"Monthly option setup: {symbol}")
    info = analyse(df)
    exp = st.date_input("Expiry (pick next/next-next monthly, 30-45 days)", date.today() + timedelta(days=35), key=f"exp_{symbol}")
    small = capital < 50000
    risk_pct = 12.0 if small else 2.0   # small accounts must accept a bigger % per lot; keep it to 1 trade at a time
    lot = st.number_input("Lot size (check NSE; or fill lot_sizes.csv)", 1, 100000, int(load_lots().get(symbol.upper(), 1)), key=f"lot_{symbol}")
    p = plan(info, exp, capital=capital, risk_pct=risk_pct)
    st.metric("Signal", info["signal"], f"score {info['score']}/100")
    for r in info["reasons"]:
        st.write("-", r)
    if not p:
        st.info("No clean setup. Wait (trend unclear / no pullback or breakout / no squeeze).")
        return
    dte = (exp - date.today()).days
    cost_lot = p["total_premium"] * lot
    loss_lot = cost_lot * 0.35
    checks = {"30-45 days to expiry": 30 <= dte <= 45, "Breakeven within expected 1-month move": p["breakeven_reachable"],
              "Premium <= 6% of spot": p["premium_pct"] <= 6, "Score >= 70": info["score"] >= 70,
              f"Cost per lot Rs {cost_lot:,.0f} <= 40% of capital": cost_lot <= 0.40 * capital,
              f"Loss at stop Rs {loss_lot:,.0f} <= {risk_pct:.0f}% of capital (Rs {p['max_risk']:,.0f})": loss_lot <= p["max_risk"]}
    if small and info["signal"] == "STRADDLE":
        checks["Small account: prefer single-leg (straddle costs two premiums)"] = False
    if lot == 1:
        st.warning("Lot size is 1, so cost and loss checks are not real yet. Enter the NSE lot size.")
    st.dataframe(p["legs"], hide_index=True)
    c1, c2, c3 = st.columns(3)
    c1.metric("Total premium", p["total_premium"]); c2.metric("Target (+75%)", p["target"]); c3.metric("Stop (-35%)", p["stop"])
    st.caption(f"Breakeven: {p['breakeven']} | Expected 1-month move: +/-{p['expected_move']} | Exit by {p['exit_by']} | Time-stop {p['time_stop']} | Max risk Rs {p['max_risk']:.0f}")
    for k, v in checks.items():
        st.write("OK" if v else "X", k)
    st.caption("Premiums are estimates (historical vol as IV proxy). Verify on the live option chain.")
    lots = st.number_input("Lots", 1, 1000, 1, key=f"q_{symbol}")
    qty = lots * lot
    if st.button("Log paper trade", key=f"log_{symbol}"):
        row = dict(Date=date.today(), Symbol=symbol, Type=info["signal"], Expiry=exp, Spot=info["spot"], Strikes="/".join(str(x) for x in p["legs"].Strike),
                   Entry_Premium=p["total_premium"], Qty=qty, Target=p["target"], Stop=p["stop"], Status="OPEN", Exit_Premium="", PnL="")
        pd.DataFrame([row]).to_csv(LOG_FILE, mode="a", header=not os.path.exists(LOG_FILE), index=False)
        st.success("Logged")
    if os.path.exists(LOG_FILE):
        st.markdown("**Paper trades**")
        log = pd.read_csv(LOG_FILE)
        edited = st.data_editor(log, key="paper_log", hide_index=True, num_rows="dynamic")
        if st.button("Save edits (enter Exit_Premium, Status)", key="save_log"):
            m = pd.to_numeric(edited.Exit_Premium, errors="coerce").notna()
            edited.loc[m, "PnL"] = (pd.to_numeric(edited.Exit_Premium[m]) - edited.Entry_Premium[m]) * edited.Qty[m]
            edited.to_csv(LOG_FILE, index=False)
            st.success("Saved")
