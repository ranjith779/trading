"""footprint.py - FII / DII footprint for Bank Nifty option buying.

Data (all free, from NSE; NSE sometimes blocks scripts, so every loader fails soft):
* Participant-wise F&O open interest (archive CSV, one file per day): FII / DII / Pro / Client positions in INDEX futures and
  INDEX options. IMPORTANT: NSE publishes this for all indices together (Nifty + Bank Nifty + others), NOT for Bank Nifty alone.
* FII / DII cash-market net buy/sell (NSE API; only the latest day is available, so history builds up in data/fii_dii_cash.csv).
* Bank Nifty option-chain OI (PCR, walls) and the bank heavyweights' delivery/turnover from the bhavcopy.
The combined bias score is a transparent checklist, NOT a proven predictor. Use it as a filter, never as the only reason to trade.
"""
import datetime as dt
import io
import os
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import requests
import streamlit as st

from engine import HEADERS, IDX_URL

os.makedirs("data", exist_ok=True)
PART_FILE = "data/participant_oi.csv"
CASH_FILE = "data/fii_dii_cash.csv"
ARCH = "https://nsearchives.nseindia.com/content/nsccl/fao_participant_oi_{d}.csv"
FALLBACK_BANKS = ["HDFCBANK", "ICICIBANK", "SBIN", "KOTAKBANK", "AXISBANK", "INDUSINDBK", "BANKBARODA", "PNB", "CANBK", "FEDERALBNK",
                  "IDFCFIRSTB", "AUBANK"]
PCOLS = ["Date", "Participant", "FutLong", "FutShort", "CallLong", "PutLong", "CallShort", "PutShort"]


# ───────────────────────── participant-wise OI ─────────────────────────
def parse_participant(text, day):
    """Parse one NSE participant-OI CSV. Returns rows for Client / DII / FII / Pro (empty frame if the format is unexpected)."""
    lines = [ln for ln in text.splitlines() if ln.strip()]
    start = next((i for i, ln in enumerate(lines) if ln.replace('"', "").strip().lower().startswith("client type")), None)
    if start is None:
        return pd.DataFrame(columns=PCOLS)
    df = pd.read_csv(io.StringIO("\n".join(lines[start:])))
    df.columns = [str(c).strip().lower().replace(" ", "") for c in df.columns]
    need = {"futureindexlong": "FutLong", "futureindexshort": "FutShort", "optionindexcalllong": "CallLong",
            "optionindexputlong": "PutLong", "optionindexcallshort": "CallShort", "optionindexputshort": "PutShort"}
    if not set(need).issubset(df.columns):
        return pd.DataFrame(columns=PCOLS)
    out = df.rename(columns=need).rename(columns={"clienttype": "Participant"})
    out["Participant"] = out["Participant"].astype(str).str.strip().str.upper()
    out = out[out.Participant.isin(["CLIENT", "DII", "FII", "PRO"])].copy()
    for c in need.values():
        out[c] = pd.to_numeric(out[c].astype(str).str.replace(",", ""), errors="coerce")
    out["Date"] = pd.Timestamp(day)
    return out[PCOLS]


@st.cache_data(ttl=3600, show_spinner=False)
def _fetch_day(ds):
    """ds = DDMMYYYY. Returns CSV text or None (weekend, holiday, not yet published, blocked)."""
    try:
        r = requests.get(ARCH.format(d=ds), headers=HEADERS, timeout=15)
        return r.text if r.status_code == 200 and "lient" in r.text[:400] else None
    except Exception:
        return None


def _load_part():
    if os.path.exists(PART_FILE):
        try:
            d = pd.read_csv(PART_FILE, parse_dates=["Date"])
            return d[PCOLS]
        except Exception:
            pass
    return pd.DataFrame(columns=PCOLS)


def participant_history(days=40):
    """Stored history plus any missing recent trading days (downloaded in parallel and saved to data/)."""
    old = _load_part()
    today = dt.date.today()
    first = today - dt.timedelta(days=int(days * 1.6) + 3)
    have = set(old.Date.dt.date) if len(old) else set()
    want = [first + dt.timedelta(days=i) for i in range((today - first).days + 1)]
    want = [d for d in want if d.weekday() < 5 and d not in have]

    def one(d):
        t = _fetch_day(d.strftime("%d%m%Y"))
        return parse_participant(t, d) if t else None
    with ThreadPoolExecutor(6) as ex:
        new = [x for x in ex.map(one, want) if x is not None and len(x)]
    if new:
        old = pd.concat([old] + new, ignore_index=True).drop_duplicates(["Date", "Participant"]).sort_values("Date")
        try:
            old.to_csv(PART_FILE, index=False)
        except Exception:
            pass
    return old[old.Date >= pd.Timestamp(first)].reset_index(drop=True)


def participant_series(part, who="FII"):
    d = part[part.Participant == who].set_index("Date").sort_index()
    if d.empty:
        return pd.DataFrame()
    out = pd.DataFrame(index=d.index)
    out["FutNet"] = d.FutLong - d.FutShort
    out["LongRatio"] = d.FutLong / (d.FutLong + d.FutShort).replace(0, np.nan) * 100
    out["CallNet"] = d.CallLong - d.CallShort
    out["PutNet"] = d.PutLong - d.PutShort
    out["OptStance"] = (out.CallNet - out.PutNet) / (out.CallNet.abs() + out.PutNet.abs()).replace(0, np.nan)
    return out


# ───────────────────────── FII / DII cash market ─────────────────────────
def _load_cash():
    if os.path.exists(CASH_FILE):
        try:
            return pd.read_csv(CASH_FILE, parse_dates=["Date"])
        except Exception:
            pass
    return pd.DataFrame(columns=["Date", "Who", "Buy", "Sell", "Net"])


def add_cash_row(df, day, who, net, buy=np.nan, sell=np.nan):
    row = pd.DataFrame([dict(Date=pd.Timestamp(day), Who=who, Buy=buy, Sell=sell, Net=float(net))])
    out = pd.concat([df, row], ignore_index=True).drop_duplicates(["Date", "Who"], keep="last").sort_values("Date")
    out.to_csv(CASH_FILE, index=False)
    return out


@st.cache_data(ttl=900, show_spinner=False)
def fetch_cash():
    """Latest FII/DII cash numbers (Rs crore) merged into the stored history. Returns the history DataFrame."""
    df = _load_cash()
    try:
        s = requests.Session()
        s.headers.update(HEADERS)
        s.get("https://www.nseindia.com", timeout=10)
        js = s.get("https://www.nseindia.com/api/fiidiiTradeReact", timeout=15).json()
        f = lambda x: float(str(x).replace(",", ""))
        for r in js:
            who = "FII" if ("FII" in r["category"].upper() or "FPI" in r["category"].upper()) else "DII"
            day = dt.datetime.strptime(r["date"], "%d-%b-%Y")
            df = add_cash_row(df, day, who, f(r["netValue"]), f(r["buyValue"]), f(r["sellValue"]))
    except Exception:
        pass
    return df


def cash_summary(cash, n=5):
    out = {}
    for who in ("FII", "DII"):
        d = cash[cash.Who == who].sort_values("Date")
        out[who] = dict(last=float(d.Net.iloc[-1]) if len(d) else None, sum_n=float(d.Net.tail(n).sum()) if len(d) else None, days=len(d))
    return out


# ───────────────────────── Bank Nifty heavyweights ─────────────────────────
@st.cache_data(ttl=86400, show_spinner=False)
def bank_symbols():
    try:
        r = requests.get(IDX_URL + "ind_niftybanklist.csv", headers=HEADERS, timeout=15)
        r.raise_for_status()
        s = [x.strip() for x in pd.read_csv(io.StringIO(r.text))["Symbol"].astype(str)]
        return s or FALLBACK_BANKS
    except Exception:
        return FALLBACK_BANKS


def bank_flow(panel, symbols):
    """Per-bank price move, delivery % vs its own recent average, turnover vs average (from the NSE bhavcopy panel)."""
    last_day = panel.DATE.max()
    rows = []
    for s in symbols:
        d = panel[panel.SYMBOL == s].sort_values("DATE")
        if d.empty or d.DATE.iloc[-1] != last_day:
            continue
        h, l = d.iloc[:-1], d.iloc[-1]
        rows.append(dict(Symbol=s, Close=round(float(l.CLOSE_PRICE), 2), Chg=round(float(l.CHG_PCT), 2), Deliv=round(float(l.DELIV_PER), 1),
                         DelivVsAvg=round(float(l.DELIV_PER - h.DELIV_PER.mean()), 1) if len(h) else 0.0,
                         TurnX=round(float(l.TURNOVER_LACS / h.TURNOVER_LACS.mean()), 2) if len(h) and h.TURNOVER_LACS.mean() else 1.0,
                         Turn=float(l.TURNOVER_LACS)))
    return pd.DataFrame(rows)


# ───────────────────────── bias score ─────────────────────────
def _clip(x, lo, hi):
    return float(max(lo, min(hi, x)))


def compute_bias(part, cash, chain_sum, banks):
    """Transparent checklist. Each component gives points in a fixed range; missing data gives 0 and is marked unavailable."""
    comps = []

    def add(name, reading, pts, mx, note, ok=True):
        comps.append(dict(Component=name, Reading=reading, Points=round(pts, 1) if ok else 0.0, Max=mx, Note=note, Available=ok))
    fii = participant_series(part, "FII") if len(part) else pd.DataFrame()
    if len(fii):
        lr = fii.LongRatio.dropna()
        r = float(lr.iloc[-1])
        add("FII index futures: long share", f"{r:.1f}% long", _clip((r - 50) * 2, -25, 25), 25,
            "Above 50% means FIIs hold more long than short index futures (bullish); below 50% bearish. All indices combined.")
        if len(lr) >= 6:
            ch = r - float(lr.iloc[-6])
            add("FII futures: 5-day change", f"{ch:+.1f} pts", _clip(ch * 2.5, -15, 15), 15, "Rising long share over 5 sessions means FIIs are adding longs.")
        else:
            add("FII futures: 5-day change", "need 6+ days", 0, 15, "Not enough participant history yet.", False)
        st_ = fii.OptStance.dropna()
        if len(st_):
            s = float(st_.iloc[-1])
            add("FII index options stance", f"{s:+.2f}", _clip(s * 20, -20, 20), 20,
                "Positive = net long calls and/or net short puts (bullish); negative = net long puts and/or short calls (bearish).")
        else:
            add("FII index options stance", "n/a", 0, 20, "Option positions not available.", False)
    else:
        for n, mx in (("FII index futures: long share", 25), ("FII futures: 5-day change", 15), ("FII index options stance", 20)):
            add(n, "no data", 0, mx, "NSE participant file not reachable.", False)
    cs = cash_summary(cash) if cash is not None and len(cash) else None
    if cs and cs["FII"]["days"]:
        v = cs["FII"]["sum_n"]
        add("FII cash flow (last 5 days)", f"₹{v:,.0f} Cr", _clip(v / 250, -20, 20), 20, "Net buying is supportive for banks (FIIs own a large share of private banks).")
    else:
        add("FII cash flow (last 5 days)", "no data", 0, 20, "NSE FII/DII API not reachable and no stored history.", False)
    if cs and cs["DII"]["days"]:
        v = cs["DII"]["sum_n"]
        add("DII cash flow (last 5 days)", f"₹{v:,.0f} Cr", _clip(v / 1000, -5, 5), 5, "DII buying cushions falls; small weight.")
    else:
        add("DII cash flow (last 5 days)", "no data", 0, 5, "Not available.", False)
    if chain_sum:
        p = chain_sum["PCR"]
        add("Bank Nifty put/call ratio", f"{p:.2f}", _clip((p - 1) * 50, -10, 10), 10, "Above 1 = more put OI (support, bullish bias); below 1 = more call OI (resistance).")
    else:
        add("Bank Nifty put/call ratio", "no data", 0, 10, "Option chain not reachable.", False)
    if banks is not None and len(banks):
        up = float((banks.Chg > 0).mean())
        w = float(np.average(banks.Chg, weights=banks.Turn))
        add("Bank heavyweights breadth", f"{up * 100:.0f}% up, turnover-weighted {w:+.2f}%", _clip((up - 0.5) * 20, -10, 10), 10,
            "Share of Bank Nifty stocks rising today.")
    else:
        add("Bank heavyweights breadth", "no data", 0, 10, "NSE bhavcopy not available.", False)
    df = pd.DataFrame(comps)
    score = int(round(_clip(df.Points.sum(), -100, 100)))
    used = int(df.Available.sum())
    label = "Bullish" if score >= 35 else "Bearish" if score <= -35 else "Mixed"
    advice = {"Bullish": "Favour Call or Bull Call Spread setups. Do not buy Puts against this flow.",
              "Bearish": "Favour Put or Bear Put Spread setups. Do not buy Calls against this flow.",
              "Mixed": "No clear institutional lean. Trade smaller, use spreads, or wait."}[label]
    return dict(score=score, label=label, advice=advice, comps=df, used=used, total=len(df))


# ───────────────────────── does it work? (historical check) ─────────────────────────
def footprint_study(part, bn_close, horizon=5):
    """How did Bank Nifty behave over the next `horizon` sessions after different FII futures long-share readings?"""
    s = participant_series(part, "FII")
    if s.empty or bn_close is None or len(bn_close) < 30:
        return None
    c = bn_close.copy()
    c.index = pd.to_datetime(c.index).tz_localize(None).normalize() if getattr(c.index, "tz", None) is not None else pd.to_datetime(c.index).normalize()
    fwd = (c.shift(-horizon) / c - 1) * 100
    j = s[["LongRatio", "FutNet"]].join(fwd.rename("Fwd"), how="inner").dropna()
    j["Chg5"] = j.LongRatio.diff(5)
    if len(j) < 15:
        return dict(n=len(j), table=None, corr=None, corr_chg=None)
    bins = pd.cut(j.LongRatio, [0, 45, 55, 100], labels=["Below 45% (bearish)", "45-55% (neutral)", "Above 55% (bullish)"])
    tab = j.groupby(bins, observed=True).Fwd.agg(Days="count", AvgNextMove="mean", HitUp=lambda x: (x > 0).mean() * 100).round(2)
    return dict(n=len(j), table=tab, corr=float(j.LongRatio.corr(j.Fwd, method="spearman")),
                corr_chg=float(j.Chg5.corr(j.Fwd, method="spearman")) if j.Chg5.notna().sum() > 10 else None)
