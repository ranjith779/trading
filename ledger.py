"""ledger.py - Swing journal (real trades you took) and Paper trading (simulated, swing + options). CSV storage in ./data."""
import json
import math
import os
import datetime as dt

import numpy as np
import pandas as pd
import yfinance as yf

import options_lab as L

os.makedirs("data", exist_ok=True)
INDEX_TICKERS = {"BANKNIFTY": "^NSEBANK", "NIFTY": "^NSEI"}
JOURNAL = "data/swing_journal.csv"
PAPER = "data/paper_trades.csv"
JCOLS = ["ID", "Date", "Symbol", "Side", "Setup", "Qty", "Entry", "Stop", "Target", "Status", "ExitDate", "Exit",
         "Reason", "Emotion", "Lesson"]
PCOLS = ["ID", "Type", "Symbol", "Strategy", "Opened", "Expiry", "Strikes", "Entry", "Qty", "Stop", "Target", "ExitBy",
         "Legs", "Status", "Last", "LastDate", "Exit", "ExitDate", "ExitReason", "PnL", "Note"]


NUM = {"Qty", "Entry", "Stop", "Target", "Last", "Exit", "PnL"}


def _load(path, cols):
    d = pd.DataFrame(columns=cols)
    if os.path.exists(path):
        try:
            d = pd.read_csv(path)
        except Exception:
            d = pd.DataFrame(columns=cols)
    for c in cols:
        if c not in d:
            d[c] = np.nan
    d = d[cols].copy()
    for c in cols:
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in NUM else d[c].astype(object).where(d[c].notna(), None)
    return d


def _next_id(df, prefix):
    n = 0
    for x in df["ID"].astype(str):
        try:
            n = max(n, int(x.split("-")[-1]))
        except ValueError:
            pass
    return f"{prefix}-{n + 1:04d}"


# ───────────────────────── SWING JOURNAL ─────────────────────────
def load_journal():
    return _load(JOURNAL, JCOLS)


def save_journal(df):
    df.to_csv(JOURNAL, index=False)


def journal_stats(df, cost_pct=0.15):
    """Adds PnL / R columns for closed trades and returns (closed_df, metrics dict)."""
    c = df[df["Status"] == "CLOSED"].copy()
    for col in ("Entry", "Exit", "Qty", "Stop"):
        c[col] = pd.to_numeric(c[col], errors="coerce")
    c = c.dropna(subset=["Entry", "Exit", "Qty"])
    if c.empty:
        return c, {}
    d = np.where(c["Side"] == "Short", -1, 1)
    gross = (c["Exit"] - c["Entry"]) * c["Qty"] * d
    c["Cost"] = (c["Entry"] + c["Exit"]) * c["Qty"] * cost_pct / 100
    c["PnL"] = (gross - c["Cost"]).round(2)
    risk = (c["Entry"] - c["Stop"]).abs() * c["Qty"]
    c["R"] = np.where(risk > 0, c["PnL"] / risk.replace(0, np.nan), np.nan).round(2)
    c = c.sort_values("ExitDate")
    eq = c["PnL"].cumsum()
    w, l = c[c.PnL > 0].PnL, c[c.PnL <= 0].PnL
    m = dict(trades=len(c), win=len(w) / len(c) * 100, net=c.PnL.sum(), avg_win=w.mean() if len(w) else 0, avg_loss=l.mean() if len(l) else 0,
             pf=(w.sum() / abs(l.sum())) if len(l) and l.sum() != 0 else float("inf"), exp_r=c.R.mean(),
             dd=float((eq - eq.cummax()).min()), best=c.PnL.max(), worst=c.PnL.min())
    return c, m


# ───────────────────────── PAPER TRADING ─────────────────────────
def load_paper():
    return _load(PAPER, PCOLS)


def save_paper(df):
    df.to_csv(PAPER, index=False)


def add_swing(df, symbol, entry, stop, target, qty, note=""):
    row = dict(ID=_next_id(df, "S"), Type="SWING", Symbol=symbol, Strategy="Long", Opened=str(dt.date.today()), Entry=float(entry), Qty=int(qty),
               Stop=float(stop), Target=float(target), Status="OPEN", Last=float(entry), LastDate=str(dt.date.today()), PnL=0.0, Note=note)
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)


def add_option(df, symbol, strategy, legs, qty, expiry, spot, target_pct=75, stop_pct=35, exit_dte=10, note=""):
    net = L.net_debit(legs)
    row = dict(ID=_next_id(df, "O"), Type="OPTION", Symbol=symbol, Strategy=strategy, Opened=str(dt.date.today()), Expiry=str(expiry),
               Strikes="/".join(f"{'+' if l['side'] > 0 else '-'}{l['strike']:g}{l['kind'][0]}" for l in legs), Entry=round(net, 2), Qty=int(qty),
               Stop=round(net * (1 - stop_pct / 100), 2), Target=round(net * (1 + target_pct / 100), 2),
               ExitBy=str(expiry - dt.timedelta(days=exit_dte)), Legs=json.dumps(legs), Status="OPEN", Last=round(net, 2),
               LastDate=str(dt.date.today()), PnL=0.0, Note=f"spot {spot:,.2f} at entry. {note}".strip())
    return pd.concat([df, pd.DataFrame([row])], ignore_index=True)


def _bars(sym, start):
    try:
        h = yf.Ticker(INDEX_TICKERS.get(sym, sym + ".NS")).history(start=start, auto_adjust=True).dropna(subset=["Close"])
        h.index = h.index.tz_localize(None).normalize()
        return h
    except Exception:
        return pd.DataFrame()


def update_paper(df, cost_pct=0.15, option_charges=40.0, max_days=5):
    """Mark open trades to the latest daily bar and apply stop / target / time exits. Returns (df, log)."""
    log = []
    df = df.copy()
    for i, r in df[df["Status"] == "OPEN"].iterrows():
        opened = pd.Timestamp(r["Opened"])
        h = _bars(r["Symbol"], (opened - pd.Timedelta(days=1)).date())
        if h.empty:
            log.append(f"{r['ID']} {r['Symbol']}: no price data, left unchanged.")
            continue
        if r["Type"] == "SWING":
            ex = None
            for n, (day, b) in enumerate(h[h.index > opened].iterrows(), 1):
                if b.Low <= r.Stop:
                    ex = (min(b.Open, r.Stop), day, "Stop hit")
                elif b.High >= r.Target:
                    ex = (max(b.Open, r.Target), day, "Target hit")
                elif n >= max_days:
                    ex = (b.Close, day, f"Time exit ({max_days} days)")
                if ex:
                    break
            px = ex[0] if ex else float(h.Close.iloc[-1])
            pnl = (px - r.Entry) * r.Qty - (r.Entry + px) * r.Qty * cost_pct / 100
            df.loc[i, ["Last", "LastDate", "PnL"]] = [round(px, 2), str(h.index[-1].date()), round(pnl, 2)]
            if ex:
                df.loc[i, ["Status", "Exit", "ExitDate", "ExitReason"]] = ["CLOSED", round(px, 2), str(ex[1].date()), ex[2]]
                log.append(f"{r['ID']} {r['Symbol']} closed: {ex[2]} at {px:.2f}, P&L Rs {pnl:,.0f}")
        else:
            legs = json.loads(r["Legs"])
            spot = float(h.Close.iloc[-1])
            vol = float(max(L.hv_series(h.Close if len(h) > 35 else _bars(r["Symbol"], opened - pd.Timedelta(days=120)).Close).iloc[-1] / 100, 0.12)) \
                if len(h) > 3 else 0.25
            today = dt.date.today()
            expiry = dt.date.fromisoformat(r["Expiry"])
            t = max((expiry - today).days, 0) / 365
            val = L.mark_value(legs, spot, t, vol)
            pnl = (val - r.Entry) * r.Qty - option_charges
            reason = None
            if today >= expiry:
                reason = "Expired"
            elif val >= r.Target:
                reason = "Target hit"
            elif val <= r.Stop:
                reason = "Stop hit"
            elif today >= dt.date.fromisoformat(r["ExitBy"]):
                reason = "Time exit (near expiry)"
            df.loc[i, ["Last", "LastDate", "PnL"]] = [round(val, 2), str(today), round(pnl, 2)]
            if reason:
                df.loc[i, ["Status", "Exit", "ExitDate", "ExitReason"]] = ["CLOSED", round(val, 2), str(today), reason]
                log.append(f"{r['ID']} {r['Symbol']} {r['Strategy']} closed: {reason}, est. P&L Rs {pnl:,.0f}")
    return df, log


def close_manual(df, trade_id, price, reason="Closed manually", cost_pct=0.15, option_charges=40.0):
    i = df.index[df["ID"] == trade_id][0]
    r = df.loc[i]
    pnl = ((price - r.Entry) * r.Qty - (r.Entry + price) * r.Qty * cost_pct / 100) if r.Type == "SWING" else (price - r.Entry) * r.Qty - option_charges
    df.loc[i, ["Status", "Exit", "ExitDate", "ExitReason", "PnL", "Last"]] = ["CLOSED", price, str(dt.date.today()), reason, round(pnl, 2), price]
    return df
