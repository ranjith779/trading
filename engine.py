"""engine.py - data + scoring layer (NSE bhavcopy, technicals, fundamentals, news, universes, market report, option chain).
No UI here. Score = 40% Technical + 25% Flow + 15% News sentiment + 20% Fundamentals."""
import io
import math
import datetime as dt
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from email.utils import parsedate_to_datetime
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import requests
import streamlit as st
import yfinance as yf
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer


HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/124.0 Safari/537.36",
    "Accept": "*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Referer": "https://www.nseindia.com/",
}
BHAV_URL = "https://nsearchives.nseindia.com/products/content/sec_bhavdata_full_{d}.csv"
BULK_URL = "https://nsearchives.nseindia.com/content/equities/bulk.csv"
BLOCK_URL = "https://nsearchives.nseindia.com/content/equities/block.csv"
W = dict(tech=0.40, flow=0.25, sent=0.15, fund=0.20)


# ───────────────────────── NSE DATA ─────────────────────────
def fetch_bhav(day):
    """One day's NSE bhavcopy with delivery data (EQ series). None on holiday/not-yet-published."""
    if day.weekday() >= 5:
        return None
    try:
        r = requests.get(BHAV_URL.format(d=day.strftime("%d%m%Y")), headers=HEADERS, timeout=25)
        if r.status_code != 200 or len(r.content) < 5000:
            return None
        df = pd.read_csv(io.StringIO(r.text), skipinitialspace=True)
    except Exception:
        return None
    df.columns = [c.strip() for c in df.columns]
    df["SERIES"] = df["SERIES"].astype(str).str.strip()
    df = df[df["SERIES"] == "EQ"].copy()
    df["SYMBOL"] = df["SYMBOL"].astype(str).str.strip()
    for c in ["PREV_CLOSE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE",
              "TTL_TRD_QNTY", "TURNOVER_LACS", "DELIV_QTY", "DELIV_PER"]:
        df[c] = pd.to_numeric(df[c].astype(str).str.strip().replace("-", np.nan), errors="coerce")
    df["DATE"] = pd.Timestamp(day)
    df["CHG_PCT"] = (df["CLOSE_PRICE"] / df["PREV_CLOSE"] - 1) * 100
    return df[["DATE", "SYMBOL", "PREV_CLOSE", "HIGH_PRICE", "LOW_PRICE", "CLOSE_PRICE", "CHG_PCT",
               "TTL_TRD_QNTY", "TURNOVER_LACS", "DELIV_QTY", "DELIV_PER"]]


@st.cache_data(ttl=1800, show_spinner=False)
def get_bhav_history(n=10, lookback=25):
    """Last n trading days of bhavcopy (newest first is not guaranteed after concat -> sort later)."""
    today = dt.date.today()
    days = [today - dt.timedelta(d) for d in range(lookback)]          # newest first
    with ThreadPoolExecutor(6) as ex:
        frames = [f for f in ex.map(fetch_bhav, days) if f is not None][:n]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def delivery_stats(panel):
    p = panel.sort_values("DATE")
    g = p.groupby("SYMBOL")["DELIV_PER"]
    last = p[p["DATE"] == p["DATE"].max()].set_index("SYMBOL").copy()
    last["DELIV_10D_AVG"] = g.mean()
    last["DAYS"] = g.count()
    last["DELIV_3D"] = g.apply(lambda s: s.tail(3).mean())
    last["DELIV_RATIO"] = last["DELIV_PER"] / last["DELIV_10D_AVG"]
    return last


def _norm_deals(df):
    df.columns = [c.strip() for c in df.columns]
    m = {}
    for c in df.columns:
        l = c.lower()
        if l == "date": m[c] = "Date"
        elif l == "symbol": m[c] = "Symbol"
        elif "security" in l: m[c] = "Name"
        elif "client" in l: m[c] = "Client"
        elif "buy" in l: m[c] = "Side"
        elif "quantity" in l: m[c] = "Qty"
        elif "price" in l: m[c] = "Price"
        elif "remark" in l: m[c] = "Remarks"
    df = df.rename(columns=m)
    df["Qty"] = pd.to_numeric(df["Qty"].astype(str).str.replace(",", ""), errors="coerce")
    df["Price"] = pd.to_numeric(df["Price"].astype(str).str.replace(",", ""), errors="coerce")
    df["Side"] = df["Side"].astype(str).str.strip().str.upper()
    df["Symbol"] = df["Symbol"].astype(str).str.strip()
    df["Value_Cr"] = (df["Qty"] * df["Price"] / 1e7).round(2)
    return df


@st.cache_data(ttl=900, show_spinner=False)
def get_deals(kind):
    try:
        r = requests.get(BULK_URL if kind == "bulk" else BLOCK_URL, headers=HEADERS, timeout=25)
        r.raise_for_status()
        df = pd.read_csv(io.StringIO(r.text))
        if df.empty:
            return pd.DataFrame()
        df = _norm_deals(df)
        df.insert(0, "Type", kind.upper())
        return df
    except Exception:
        return pd.DataFrame()


def deal_summary(frames):
    d = pd.concat([f for f in frames if f is not None and not f.empty], ignore_index=True) \
        if any(f is not None and not f.empty for f in frames) else pd.DataFrame()
    if d.empty:
        return pd.DataFrame(columns=["Buy", "Sell", "NetRatio"])
    is_buy = d["Side"].str.startswith("B")
    d["Buy"] = np.where(is_buy, d["Qty"], 0)
    d["Sell"] = np.where(~is_buy, d["Qty"], 0)
    g = d.groupby("Symbol")[["Buy", "Sell"]].sum()
    g["NetRatio"] = (g["Buy"] - g["Sell"]) / (g["Buy"] + g["Sell"]).replace(0, np.nan)
    return g


def bulk_history(symbol, days=45):
    """Best-effort per-symbol bulk-deal history from NSE's website API (needs cookies)."""
    try:
        s = requests.Session()
        s.headers.update(HEADERS)
        s.get("https://www.nseindia.com", timeout=10)
        to = dt.date.today()
        frm = to - dt.timedelta(days)
        url = (f"https://www.nseindia.com/api/historical/bulk-deals?symbol={symbol}"
               f"&from={frm:%d-%m-%Y}&to={to:%d-%m-%Y}")
        js = s.get(url, timeout=15).json().get("data", [])
        df = pd.DataFrame(js)
        return df.rename(columns={"BD_DT_DATE": "Date", "BD_CLIENT_NAME": "Client",
                                  "BD_BUY_SELL": "Side", "BD_QTY_TRD": "Qty",
                                  "BD_TP_WATP": "Price"})[["Date", "Client", "Side", "Qty", "Price"]]
    except Exception:
        return pd.DataFrame()


# ───────────────────────── TECHNICALS ─────────────────────────
def rsi(c, n=14):
    d = c.diff()
    up, dn = d.clip(lower=0), -d.clip(upper=0)
    rs = up.ewm(alpha=1 / n, adjust=False).mean() / dn.ewm(alpha=1 / n, adjust=False).mean()
    return 100 - 100 / (1 + rs)


def atr(df, n=14):
    pc = df["Close"].shift()
    tr = pd.concat([df["High"] - df["Low"], (df["High"] - pc).abs(), (df["Low"] - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def adx(df, n=14):
    up, dn = df["High"].diff(), -df["Low"].diff()
    plus = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=df.index)
    minus = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=df.index)
    a = atr(df, n)
    pdi = 100 * plus.ewm(alpha=1 / n, adjust=False).mean() / a
    mdi = 100 * minus.ewm(alpha=1 / n, adjust=False).mean() / a
    dx = 100 * (pdi - mdi).abs() / (pdi + mdi).replace(0, np.nan)
    return dx.ewm(alpha=1 / n, adjust=False).mean(), pdi, mdi


def supertrend(df, n=10, mult=3.0):
    h, l, c = df["High"].values, df["Low"].values, df["Close"].values
    a = atr(df, n).values
    hl2 = (h + l) / 2
    ub, lb = hl2 + mult * a, hl2 - mult * a
    fu, fl, tr = ub.copy(), lb.copy(), np.ones(len(c), dtype=int)
    for i in range(1, len(c)):
        fu[i] = ub[i] if (ub[i] < fu[i - 1] or c[i - 1] > fu[i - 1]) else fu[i - 1]
        fl[i] = lb[i] if (lb[i] > fl[i - 1] or c[i - 1] < fl[i - 1]) else fl[i - 1]
        if tr[i - 1] == -1 and c[i] > fu[i - 1]: tr[i] = 1
        elif tr[i - 1] == 1 and c[i] < fl[i - 1]: tr[i] = -1
        else: tr[i] = tr[i - 1]
    return pd.Series(np.where(tr == 1, fl, fu), index=df.index), pd.Series(tr, index=df.index)


def add_indicators(df):
    df = df.copy()
    c = df["Close"]
    df["EMA20"], df["EMA50"] = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
    df["SMA200"] = c.rolling(200).mean()
    df["RSI"] = rsi(c)
    ema12, ema26 = c.ewm(span=12, adjust=False).mean(), c.ewm(span=26, adjust=False).mean()
    df["MACD"] = ema12 - ema26
    df["MACD_SIG"] = df["MACD"].ewm(span=9, adjust=False).mean()
    df["MACD_H"] = df["MACD"] - df["MACD_SIG"]
    df["ATR"] = atr(df)
    df["ADX"], df["PDI"], df["MDI"] = adx(df)
    df["ST"], df["ST_DIR"] = supertrend(df)
    df["VOL_X"] = df["Volume"] / df["Volume"].rolling(20).mean()
    return df


def tech_score(df):
    r, p = df.iloc[-1], df.iloc[-2]
    rows = [
        ("Close > EMA20", r.Close > r.EMA20, 10),
        ("EMA20 > EMA50", r.EMA20 > r.EMA50, 10),
        ("Close > 200 SMA", (not np.isnan(r.SMA200)) and r.Close > r.SMA200, 10),
        ("Supertrend (10,3) up", r.ST_DIR == 1, 15),
        ("MACD hist > 0 & rising", r.MACD_H > 0 and r.MACD_H > p.MACD_H, 15),
        ("RSI 50-65 (sweet spot)", 50 <= r.RSI <= 65, 15),
        ("ADX > 20 & +DI > -DI", r.ADX > 20 and r.PDI > r.MDI, 10),
        ("Volume ≥ 1.5x 20d avg", r.VOL_X >= 1.5, 15),
    ]
    score = sum(w for _, ok, w in rows if ok)
    if not (50 <= r.RSI <= 65) and (45 <= r.RSI < 50 or 65 < r.RSI <= 70):
        score += 7                                                     # half credit at the edges
    return score, pd.DataFrame([(n, "✅" if ok else "❌", w) for n, ok, w in rows],
                               columns=["Check", "Pass", "Weight"])


def base_rate(df, tgt=0.05, hold=5):
    c, h = df["Close"].values, df["High"].values
    hits = [h[i + 1:i + 1 + hold].max() >= c[i] * (1 + tgt) for i in range(len(c) - hold)]
    return float(np.mean(hits)) if hits else float("nan")


# ───────────────────────── NEWS SENTIMENT ─────────────────────────
FIN_LEX = {"upgrade": 2.5, "outperform": 2.0, "beat": 1.5, "surge": 2.0, "jump": 1.5, "rally": 1.8,
           "order": 1.2, "wins": 1.8, "bags": 1.8, "record": 1.5, "buyback": 1.5, "dividend": 1.0,
           "downgrade": -2.5, "miss": -1.5, "fraud": -3.5, "probe": -2.0, "plunge": -2.5, "slump": -2.0,
           "loss": -1.5, "raid": -2.5, "default": -3.0, "penalty": -2.0, "resigns": -1.5, "pledge": -1.0}
SIA = SentimentIntensityAnalyzer()
SIA.lexicon.update(FIN_LEX)


def news_sentiment(query, days=7):
    url = f"https://news.google.com/rss/search?q={quote(f'{query} when:{days}d')}&hl=en-IN&gl=IN&ceid=IN:en"
    try:
        r = requests.get(url, headers=HEADERS, timeout=15)
        items = list(ET.fromstring(r.content).iter("item"))[:25]
    except Exception:
        return 50.0, 0.0, pd.DataFrame()
    rows, now = [], dt.datetime.now(dt.timezone.utc)
    for it in items:
        title = (it.findtext("title") or "").rsplit(" - ", 1)[0]
        try:
            age = max((now - parsedate_to_datetime(it.findtext("pubDate"))).total_seconds() / 86400, 0)
        except Exception:
            age = days
        rows.append(dict(Title=title, Source=it.findtext("source") or "", AgeDays=round(age, 1),
                         Score=SIA.polarity_scores(title)["compound"], Link=it.findtext("link")))
    df = pd.DataFrame(rows)
    if df.empty:
        return 50.0, 0.0, df
    w = np.exp(-df["AgeDays"] / 3)                                     # recent headlines count more
    mean = float((df["Score"] * w).sum() / w.sum())
    return round((mean + 1) * 50, 1), round(mean, 3), df


# ───────────────────────── FUNDAMENTALS ─────────────────────────
def fundamentals(sym):
    try:
        info = yf.Ticker(sym + ".NS").info or {}
    except Exception:
        info = {}

    def g(k):
        v = info.get(k)
        return v if isinstance(v, (int, float)) and not (isinstance(v, float) and math.isnan(v)) else None

    de, pe, cr = g("debtToEquity"), g("trailingPE"), g("currentRatio")
    rules = [
        ("ROE ≥ 15%", g("returnOnEquity"), lambda v: v >= 0.15, 20),
        ("Debt/Equity ≤ 100%", de, lambda v: v <= 100, 15),
        ("Revenue growth ≥ 10%", g("revenueGrowth"), lambda v: v >= 0.10, 15),
        ("Earnings growth ≥ 10%", g("earningsGrowth"), lambda v: v >= 0.10, 15),
        ("Profit margin ≥ 10%", g("profitMargins"), lambda v: v >= 0.10, 10),
        ("P/E between 0 and 35", pe, lambda v: 0 < v <= 35, 10),
        ("Current ratio ≥ 1.2", cr, lambda v: v >= 1.2, 5),
        ("Insider/promoter holding ≥ 30%", g("heldPercentInsiders"), lambda v: v >= 0.30, 10),
    ]
    tab, got, avail = [], 0, 0
    for name, v, f, wt in rules:
        if v is None:
            tab.append((name, None, "n/a", wt))
            continue
        ok = bool(f(v))
        avail += wt
        got += wt if ok else 0
        tab.append((name, round(v, 3), "✅" if ok else "❌", wt))
    score = round(got / avail * 100, 1) if avail else 50.0
    return score, avail, pd.DataFrame(tab, columns=["Metric", "Value", "Pass", "Weight"]), \
        info.get("longName") or info.get("shortName") or sym


# ───────────────────────── FLOW SCORE ─────────────────────────
def flow_score(row, deals):
    dp, ratio = row["DELIV_PER"], row["DELIV_RATIO"]
    s = 40 if dp >= 50 else 25 if dp >= 40 else 10 if dp >= 30 else 0
    s += 30 if ratio >= 1.3 else 20 if ratio >= 1.1 else 10 if ratio >= 1.0 else 0
    s += 10 if row["DELIV_3D"] > row["DELIV_10D_AVG"] else 0
    s += 20 if (row["CHG_PCT"] > 0 and ratio >= 1.0) else 0
    bulk_pts = 50.0
    if row.name in deals.index and not np.isnan(deals.loc[row.name, "NetRatio"]):
        bulk_pts = 50 + 50 * deals.loc[row.name, "NetRatio"]
    return round(0.7 * s + 0.3 * bulk_pts, 1)


# ───────────────────────── ANALYSIS ─────────────────────────
def analyze_symbol(sym, flow, capital, risk_pct):
    hist = yf.Ticker(sym + ".NS").history(period="1y", auto_adjust=True)
    if hist is None or len(hist) < 60:
        return None
    hist = hist.dropna(subset=["Close"])
    ind = add_indicators(hist)
    ts, tech_tab = tech_score(ind)
    fs, cover, fund_tab, name = fundamentals(sym)
    ss, sraw, news = news_sentiment(f'"{name}" OR {sym} stock')
    r = ind.iloc[-1]
    chg = (r.Close / ind.iloc[-2].Close - 1) * 100
    atr_pct = r.ATR / r.Close * 100

    entry = round(r.High * 1.001, 2)                                   # buy-stop above last high
    stop = max(entry - 1.5 * r.ATR, ind["Low"].tail(5).min() - 0.25 * r.ATR, entry * 0.97)
    if stop >= entry:
        stop = entry * 0.97
    stop, target = round(stop, 2), round(entry * 1.05, 2)
    rr = (target - entry) / (entry - stop)
    qty = int(max(min(capital * risk_pct / 100 / (entry - stop), capital / entry), 0))
    target_atr = (target - entry) / r.ATR

    gates = {
        "Close > EMA50": r.Close > r.EMA50,
        "RSI ≤ 70": r.RSI <= 70,
        "ATR ≥ 1.8% of price": atr_pct >= 1.8,
        "+5% within 3 ATR": target_atr <= 3.0,
        "Not an upper-circuit chase (<9.5% day)": chg < 9.5,
    }
    total = round(W["tech"] * ts + W["flow"] * flow + W["sent"] * ss + W["fund"] * fs, 1)
    failed = [k for k, v in gates.items() if not v]
    verdict = ("AVOID: " + ", ".join(failed)) if failed else \
        "BUY on trigger" if total >= 70 else "WATCH" if total >= 58 else "SKIP"
    return dict(Symbol=sym, Name=name, Close=round(r.Close, 2), Chg=round(chg, 2), Tech=ts, Flow=flow,
                Sent=ss, Fund=fs, FundCover=cover, Total=total, Verdict=verdict, Entry=entry, Stop=stop,
                Target=target, RR=round(rr, 2), Qty=qty, ATRpct=round(atr_pct, 2),
                TargetATRs=round(target_atr, 2), RSI=round(r.RSI, 1), ADX=round(r.ADX, 1),
                BaseRate=round(base_rate(hist) * 100, 1), hist=ind, tech_tab=tech_tab,
                fund_tab=fund_tab, news=news, sent_raw=sraw)


@st.cache_data(ttl=1800, show_spinner=False)
def run_screen(symbols, flows, capital, risk_pct):
    def one(a):
        try:
            return analyze_symbol(a[0], a[1], capital, risk_pct)
        except Exception:
            return None
    with ThreadPoolExecutor(5) as ex:
        res = list(ex.map(one, zip(symbols, flows)))
    return [r for r in res if r]


@st.cache_data(ttl=1800, show_spinner=False)
def run_one(sym, flow, capital, risk_pct):
    return analyze_symbol(sym, flow, capital, risk_pct)


def price_chart(res):
    d = res["hist"].tail(120)
    fig = go.Figure()
    fig.add_candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="Price")
    for col, color in [("EMA20", "orange"), ("EMA50", "royalblue"), ("ST", "purple")]:
        fig.add_scatter(x=d.index, y=d[col], name=col, line=dict(width=1.2, color=color))
    for lvl, color, nm in [(res["Entry"], "gray", "Entry"), (res["Stop"], "red", "Stop"), (res["Target"], "green", "Target")]:
        fig.add_hline(y=lvl, line_dash="dot", line_color=color, annotation_text=f"{nm} {lvl}")
    fig.update_layout(height=520, xaxis_rangeslider_visible=False, margin=dict(l=0, r=0, t=10, b=0))
    return fig


# ───────────────────────── UNIVERSES (Nifty 50 / Large / Mid / Small) ─────────────────────────
IDX_URL = "https://nsearchives.nseindia.com/content/indices/"
UNIVERSES = {"Nifty 50": "ind_nifty50list.csv", "Large Cap (Nifty 100)": "ind_nifty100list.csv",
             "Mid Cap (Midcap 150)": "ind_niftymidcap150list.csv", "Small Cap (Smallcap 250)": "ind_niftysmallcap250list.csv"}


@st.cache_data(ttl=86400, show_spinner=False)
def get_universe(name):
    """Constituent symbols from NSE index files. Empty list if NSE blocks the request."""
    try:
        r = requests.get(IDX_URL + UNIVERSES[name], headers=HEADERS, timeout=20)
        r.raise_for_status()
        return [s.strip() for s in pd.read_csv(io.StringIO(r.text))["Symbol"].astype(str)]
    except Exception:
        return []


def universe_symbols(name, stats):
    """(symbols, note). Falls back to turnover ranking when the NSE index file is unavailable."""
    if name == "All liquid stocks":
        return list(stats.index), ""
    syms = [s for s in get_universe(name) if s in stats.index]
    if syms:
        return syms, ""
    rk = stats.sort_values("TURNOVER_LACS", ascending=False).index
    cut = {"Nifty 50": rk[:50], "Large Cap (Nifty 100)": rk[:100], "Mid Cap (Midcap 150)": rk[100:250],
           "Small Cap (Smallcap 250)": rk[250:500]}[name]
    return list(cut), "NSE index list unavailable, so this group is approximated by turnover rank."


# ───────────────────────── MARKET REPORT ─────────────────────────
MARKETS = {"Nifty 50": "^NSEI", "Bank Nifty": "^NSEBANK", "India VIX": "^INDIAVIX", "Sensex": "^BSESN",
           "S&P 500": "^GSPC", "Nasdaq": "^IXIC", "USD/INR": "INR=X", "Gold ($)": "GC=F", "Brent ($)": "BZ=F"}


@st.cache_data(ttl=300, show_spinner=False)
def market_snapshot():
    def one(item):
        name, tk = item
        try:
            h = yf.Ticker(tk).history(period="1y", auto_adjust=True).dropna(subset=["Close"])
            c = h.Close
            return dict(Name=name, Last=round(float(c.iloc[-1]), 2), Chg=round(float(c.iloc[-1] / c.iloc[-2] - 1) * 100, 2),
                        Week=round(float(c.iloc[-1] / c.iloc[-6] - 1) * 100, 2), vs50=bool(c.iloc[-1] > c.tail(50).mean()),
                        vs200=bool(c.iloc[-1] > c.tail(200).mean()), hist=h)
        except Exception:
            return None
    with ThreadPoolExecutor(5) as ex:
        return [r for r in ex.map(one, MARKETS.items()) if r]


def market_mood(snap):
    d = {s["Name"]: s for s in snap}
    n, v = d.get("Nifty 50"), d.get("India VIX")
    if not n:
        return "Unknown", "Index data not available."
    pts = int(n["vs50"]) + int(n["vs200"]) + (1 if n["Week"] > 0 else 0)
    if v:
        pts += 1 if v["Last"] < 16 else -1 if v["Last"] > 22 else 0
    label = "Bullish" if pts >= 3 else "Neutral" if pts >= 1 else "Bearish"
    note = f"Nifty {'above' if n['vs50'] else 'below'} its 50-day and {'above' if n['vs200'] else 'below'} its 200-day average"
    if v:
        note += f"; India VIX {v['Last']} ({'calm' if v['Last'] < 16 else 'elevated' if v['Last'] > 22 else 'normal'})"
    return label, note + ". Good for " + ("buying calls/long swings." if label == "Bullish" else "selective, smaller positions." if label == "Neutral" else "caution; puts or staying out.")


def breadth(panel):
    last = panel[panel["DATE"] == panel["DATE"].max()]
    adv, dec = int((last.CHG_PCT > 0).sum()), int((last.CHG_PCT < 0).sum())
    liquid = last[last.TURNOVER_LACS >= 2000]
    return adv, dec, liquid.nlargest(10, "CHG_PCT"), liquid.nsmallest(10, "CHG_PCT")


MARKET_QUERIES = ["Nifty Sensex stock market India", "RBI inflation India economy", "FII DII flows India markets",
                  "crude oil rupee dollar India markets"]


BANK_QUERIES = ("Bank Nifty banking stocks", "RBI banks NPA credit growth", "HDFC Bank ICICI Bank SBI shares")


@st.cache_data(ttl=900, show_spinner=False)
def market_news(days=2, queries=None):
    rows, seen = [], set()
    for q in (queries or MARKET_QUERIES):
        _, _, df = news_sentiment(q, days)
        for r in df.to_dict("records"):
            if r["Title"] not in seen:
                seen.add(r["Title"])
                rows.append(r)
    out = pd.DataFrame(rows)
    return out.sort_values("AgeDays").head(30) if not out.empty else out


# ───────────────────────── OPEN INTEREST / OPTION CHAIN (best effort, NSE website API) ─────────────────────────
def _nse_session():
    s = requests.Session()
    s.headers.update({**HEADERS, "Referer": "https://www.nseindia.com/option-chain", "Accept": "application/json, text/plain, */*",
                      "Accept-Language": "en-US,en;q=0.9"})
    s.get("https://www.nseindia.com", timeout=12)             # cookies are required by the API
    s.get("https://www.nseindia.com/option-chain", timeout=12)
    return s


def _rows_from_json(js, expiry=None):
    rec = js.get("records", js)
    rows = []
    for r in rec.get("data", []):
        ce, pe = r.get("CE", {}) or {}, r.get("PE", {}) or {}
        rows.append(dict(Expiry=r.get("expiryDate") or r.get("expiryDates") or ce.get("expiryDate") or pe.get("expiryDate") or expiry,
                         Strike=r.get("strikePrice") or ce.get("strikePrice") or pe.get("strikePrice"),
                         CE_OI=ce.get("openInterest", 0), CE_chgOI=ce.get("changeinOpenInterest", 0), CE_IV=ce.get("impliedVolatility", 0), CE_LTP=ce.get("lastPrice", 0),
                         CE_chg=ce.get("change", 0), CE_vol=ce.get("totalTradedVolume", 0), CE_bid=ce.get("bidprice", 0), CE_ask=ce.get("askPrice", 0),
                         PE_OI=pe.get("openInterest", 0), PE_chgOI=pe.get("changeinOpenInterest", 0), PE_IV=pe.get("impliedVolatility", 0), PE_LTP=pe.get("lastPrice", 0),
                         PE_chg=pe.get("change", 0), PE_vol=pe.get("totalTradedVolume", 0), PE_bid=pe.get("bidprice", 0), PE_ask=pe.get("askPrice", 0)))
    spot = rec.get("underlyingValue") or (js.get("filtered", {}) or {}).get("underlyingValue") or 0
    return rows, float(spot or 0)


@st.cache_data(ttl=60, show_spinner=False)
def option_chain(symbol, index=False):
    """Returns (df, spot, expiries) or None. Uses NSE's current endpoints (option-chain-contract-info + option-chain-v3),
    then the old endpoint as a fallback. NSE may still block scripts; callers must handle None."""
    try:
        s = _nse_session()
        ci = s.get("https://www.nseindia.com/api/option-chain-contract-info", params={"symbol": symbol}, timeout=15).json()
        exps = sorted(ci.get("expiryDates", []), key=lambda x: dt.datetime.strptime(x, "%d-%b-%Y"))[:3]
        rows, spot = [], 0.0
        for ex in exps:
            for typ in (("indices", "Indices") if index else ("Equity",)):
                try:
                    js = s.get("https://www.nseindia.com/api/option-chain-v3", params={"type": typ, "symbol": symbol, "expiry": ex}, timeout=20).json()
                    rr, sp = _rows_from_json(js, ex)
                    if rr:
                        rows += rr
                        spot = spot or sp
                        break
                except Exception:
                    continue
        if rows:
            df = pd.DataFrame(rows).dropna(subset=["Strike"])
            return df, spot, exps
    except Exception:
        pass
    try:                                                       # old endpoint (kept as a fallback)
        s = _nse_session()
        kind = "indices" if index else "equities"
        js = s.get(f"https://www.nseindia.com/api/option-chain-{kind}?symbol={quote(symbol)}", timeout=15).json()
        rows, spot = _rows_from_json(js)
        if rows:
            return pd.DataFrame(rows), spot, list(js.get("records", {}).get("expiryDates", []))
    except Exception:
        pass
    return None


def parse_chain_csv(text):
    """Parse the CSV from the 'Download (.csv)' button on nseindia.com/option-chain. Returns a DataFrame (Expiry left blank) or None."""
    try:
        lines = text.lstrip("\ufeff").splitlines()
        start = next(i for i, ln in enumerate(lines) if "STRIKE" in ln.upper() and "OI" in ln.upper())
        d = pd.read_csv(io.StringIO("\n".join(lines[start:])))
        d.columns = [str(c).strip().upper() for c in d.columns]
        def num(c):
            x = d[c].astype(str).str.replace(",", "").str.strip()
            return pd.to_numeric(x.where(~x.isin(["-", "", "nan"]), "0"), errors="coerce").fillna(0)
        out = pd.DataFrame(dict(Strike=num("STRIKE"), CE_OI=num("OI"), CE_chgOI=num("CHNG IN OI"), CE_IV=num("IV"), CE_LTP=num("LTP"),
                                CE_chg=num("CHNG") if "CHNG" in d else 0, CE_vol=num("VOLUME") if "VOLUME" in d else 0,
                                PE_OI=num("OI.1"), PE_chgOI=num("CHNG IN OI.1"), PE_IV=num("IV.1"), PE_LTP=num("LTP.1"),
                                PE_chg=num("CHNG.1") if "CHNG.1" in d else 0, PE_vol=num("VOLUME.1") if "VOLUME.1" in d else 0,
                                CE_bid=num("BID") if "BID" in d else 0, CE_ask=num("ASK") if "ASK" in d else 0,
                                PE_bid=num("BID.1") if "BID.1" in d else 0, PE_ask=num("ASK.1") if "ASK.1" in d else 0))
        out = out[out.Strike > 0].reset_index(drop=True)
        return out if len(out) >= 5 else None
    except Exception:
        return None


def oi_summary(df, spot):
    """PCR, max pain, OI walls and ATM IV for one expiry's chain."""
    pcr = df.PE_OI.sum() / max(df.CE_OI.sum(), 1)
    ks = df.Strike.values
    pain = [(((k - ks).clip(min=0) * df.CE_OI.values).sum() + ((ks - k).clip(min=0) * df.PE_OI.values).sum(), k) for k in ks]
    atm = df.iloc[(df.Strike - spot).abs().argsort()[:1]]
    iv = float(np.nanmean([atm.CE_IV.iloc[0], atm.PE_IV.iloc[0]])) if len(atm) else 0.0
    return dict(PCR=round(pcr, 2), MaxPain=min(pain)[1], CallWall=df.loc[df.CE_OI.idxmax(), "Strike"],
                PutWall=df.loc[df.PE_OI.idxmax(), "Strike"], ATM_IV=round(iv, 1))


def oi_chart(df, spot):
    d = df[(df.Strike > spot * 0.88) & (df.Strike < spot * 1.12)]
    fig = go.Figure()
    fig.add_bar(x=d.Strike, y=d.CE_OI, name="Call OI (resistance)", marker_color="#e5534b")
    fig.add_bar(x=d.Strike, y=d.PE_OI, name="Put OI (support)", marker_color="#2da44e")
    fig.add_vline(x=spot, line_dash="dot", annotation_text=f"Spot {spot:,.0f}")
    fig.update_layout(barmode="group", height=360, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Strike")
    return fig
