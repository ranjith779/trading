"""backtest.py - historical test of the option-buying setup (Call / Put / optional Straddle).

IMPORTANT LIMITS (read before trusting any number):
* Historical option prices are not available from free sources, so premiums are SIMULATED with Black-Scholes using the
  stock's 30-day volatility (times iv_mult) as IV. Real IV crush, skew and bid-ask spreads are only approximated by the
  slippage setting. Treat option returns as a rough model. The model-free "direction test" is more trustworthy.
* The default universe is today's large caps (survivorship bias). Past results never guarantee future results.
Run:  python backtest.py            (needs internet for Yahoo Finance)
"""
import math
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

RATE = 0.065
DEFAULT_SYMBOLS = ("RELIANCE TCS HDFCBANK INFY ICICIBANK SBIN ITC LT AXISBANK KOTAKBANK BHARTIARTL HINDUNILVR MARUTI SUNPHARMA TITAN "
                   "ASIANPAINT BAJFINANCE NTPC ONGC POWERGRID TATASTEEL WIPRO HCLTECH ULTRACEMCO ADANIPORTS COALINDIA JSWSTEEL TECHM "
                   "BAJAJ-AUTO CIPLA DRREDDY").split()
PARAMS = dict(dte=35, target=0.75, stop=0.35, exit_before=10, time_days=10, time_min_gain=0.10, min_score=70,
              iv_mult=1.1, slippage=0.02, straddle=False, horizon=15, stake=3500.0, seed=11)


# ───────────────────────── signals (vectorised copy of options_setup.analyse) ─────────────────────────
def signals(df):
    c, h, l, v = df.Close, df.High, df.Low, df.Volume
    e20, e50 = c.ewm(span=20).mean(), c.ewm(span=50).mean()
    hi, lo = h.shift(1).rolling(20).max(), l.shift(1).rolling(20).min()
    vol_ok = (v > 1.5 * v.rolling(20).mean()) if v.sum() > 0 else pd.Series(True, index=df.index)  # indices have no volume
    up, dn = (c > e20) & (e20 > e50) & (e50 > e50.shift(9)), (c < e20) & (e20 < e50) & (e50 < e50.shift(9))
    bu, pu = (c >= hi) & vol_ok, ((l - e20).abs() / c < 0.015) & (c > e20)
    bd, pd_ = (c <= lo) & vol_ok, ((h - e20).abs() / c < 0.015) & (c < e20)
    bbw = 4 * c.rolling(20).std() / c.rolling(20).mean()
    squeeze = bbw <= bbw.rolling(120).quantile(0.2)
    call, put = up & (bu | pu), dn & (bd | pd_)
    score_c = 60 + 20 * bu.astype(int) + 10 * vol_ok.astype(int) + 10 * pu.astype(int)
    score_p = 60 + 20 * bd.astype(int) + 10 * vol_ok.astype(int) + 10 * pd_.astype(int)
    sig = pd.Series("NONE", index=df.index)
    score = pd.Series(0, index=df.index)
    sig[call], score[call] = "CALL", score_c[call].clip(upper=100)
    sig[put], score[put] = "PUT", score_p[put].clip(upper=100)
    st_ = (sig == "NONE") & squeeze & ~up & ~dn
    sig[st_], score[st_] = "STRADDLE", 55
    ret = np.log(c / c.shift())
    return pd.DataFrame(dict(sig=sig, score=score, hv=ret.rolling(30).std() * math.sqrt(252)))


# ───────────────────────── pricing ─────────────────────────
def _cdf(x):
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def bs(S, K, t, vol, kind):
    if t <= 1e-6:
        return max(S - K, 0.0) if kind == "CALL" else max(K - S, 0.0)
    d1 = (math.log(S / K) + (RATE + vol * vol / 2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    if kind == "CALL":
        return S * _cdf(d1) - K * math.exp(-RATE * t) * _cdf(d2)
    return K * math.exp(-RATE * t) * _cdf(-d2) - S * _cdf(-d1)


def step_for(S):
    return 5 if S < 500 else 10 if S < 1000 else 20 if S < 2500 else 50 if S < 10000 else 100


# ───────────────────────── trade simulation ─────────────────────────
def simulate(df, sym, entries, p):
    """entries: list of (signal_bar_index, kind). Enter at the NEXT bar's open (no look-ahead). One open trade per symbol."""
    idx, O, H, L_, C = df.index, df.Open.values, df.High.values, df.Low.values, df.Close.values
    hv = signals(df).hv.values if "hv" not in df else df.hv.values
    trades, free_from = [], 0
    for i, kind in sorted(entries):
        e = i + 1
        if e >= len(df) - 2 or e < free_from or not np.isfinite(hv[i]):
            continue
        S0, vol = O[e], max(hv[i] * p["iv_mult"], 0.12)
        K = round(S0 / step_for(S0)) * step_for(S0)
        legs = ["CALL", "PUT"] if kind == "STRADDLE" else [kind]
        val0 = sum(bs(S0, K, p["dte"] / 365, vol, k) for k in legs)
        if val0 <= 0.0:
            continue
        cost = val0 * (1 + p["slippage"])
        out = None
        for j in range(e, len(df)):
            cal = (idx[j] - idx[e]).days
            t = max(p["dte"] - cal, 0) / 365
            val = sum(bs(C[j], K, t, vol, k) for k in legs)
            if j > e and kind != "STRADDLE":                      # intraday worst / best case for single legs
                worst_S, best_S = (L_[j], H[j]) if kind == "CALL" else (H[j], L_[j])
                lo_v, hi_v = bs(worst_S, K, t, vol, kind), bs(best_S, K, t, vol, kind)
                if lo_v <= cost * (1 - p["stop"]):
                    out = (cost * (1 - p["stop"]), j, "Stop"); break
                if hi_v >= cost * (1 + p["target"]):
                    out = (cost * (1 + p["target"]), j, "Target"); break
            if val <= cost * (1 - p["stop"]) and j > e:
                out = (val, j, "Stop"); break
            if val >= cost * (1 + p["target"]):
                out = (val, j, "Target"); break
            if cal >= p["dte"] - p["exit_before"]:
                out = (val, j, "Near expiry"); break
            if cal >= p["time_days"] and val < cost * (1 + p["time_min_gain"]):
                out = (val, j, "No-progress exit"); break
        if out is None:
            out = (val, len(df) - 1, "Data end")
        proceeds = out[0] * (1 - p["slippage"])
        trades.append(dict(Symbol=sym, Signal=kind, Entry=idx[e], Exit=idx[out[1]], Days=(idx[out[1]] - idx[e]).days, Reason=out[2],
                           Ret=proceeds / cost - 1, Spot=S0, Prem_pct=val0 / S0 * 100))
        free_from = out[1] + 1
    return trades


# ───────────────────────── model-free direction test ─────────────────────────
def direction_test(df, sig, horizon):
    c = df.Close
    fwd = c.shift(-horizon) / c - 1
    out = {}
    for kind, sgn in (("CALL", 1), ("PUT", -1)):
        m = (sig.sig == kind) & fwd.notna()
        allm = fwd.notna()
        out[kind] = dict(n=int(m.sum()), hit=(sgn * fwd[m] > 0).sum(), move=(sgn * fwd[m]).sum(),
                         big=(sgn * fwd[m] > 0.03).sum(), n_all=int(allm.sum()), hit_all=(sgn * fwd[allm] > 0).sum(),
                         move_all=(sgn * fwd[allm]).sum(), big_all=(sgn * fwd[allm] > 0.03).sum())
    return out


# ───────────────────────── runner ─────────────────────────
def load_prices(symbols, period="5y"):
    import yfinance as yf

    def one(s):
        try:
            h = yf.Ticker(s if s.startswith("^") else s + ".NS").history(period=period, auto_adjust=True).dropna(subset=["Close"])
            h.index = h.index.tz_localize(None).normalize() if h.index.tz is not None else h.index
            return s, h[["Open", "High", "Low", "Close", "Volume"]] if len(h) > 320 else None
        except Exception:
            return s, None
    with ThreadPoolExecutor(6) as ex:
        return {s: d for s, d in ex.map(one, symbols) if d is not None}


def _metrics(r):
    if r.empty:
        return {}
    w, l = r[r.Ret > 0].Ret, r[r.Ret <= 0].Ret
    rng = np.random.default_rng(3)
    boots = [rng.choice(r.Ret.values, len(r)).mean() for _ in range(2000)]
    return dict(trades=len(r), win=len(w) / len(r) * 100, mean=r.Ret.mean() * 100, median=r.Ret.median() * 100, avg_win=w.mean() * 100 if len(w) else 0,
                avg_loss=l.mean() * 100 if len(l) else 0, pf=(w.sum() / abs(l.sum())) if l.sum() != 0 else float("inf"),
                ci_lo=np.percentile(boots, 2.5) * 100, ci_hi=np.percentile(boots, 97.5) * 100, days=r.Days.mean())


def run_backtest(prices, params=None, progress=None):
    p = {**PARAMS, **(params or {})}
    rng = np.random.default_rng(p["seed"])
    trades, rand, dirs = [], [], {"CALL": {}, "PUT": {}}
    for n, (sym, df) in enumerate(prices.items()):
        df = df.copy()
        sg = signals(df)
        df["hv"] = sg.hv
        kinds = ["CALL", "PUT"] + (["STRADDLE"] if p["straddle"] else [])
        ent = [(i, k) for i, (k, s) in enumerate(zip(sg.sig.values, sg.score.values)) if k in kinds and s >= p["min_score"]]
        trades += simulate(df, sym, ent, p)
        valid = np.arange(160, len(df) - 3)                                   # random entries: same count, same direction mix
        if ent and len(valid):
            rnd = [(int(rng.choice(valid)), k) for _, k in ent]
            rand += simulate(df, sym, rnd, p)
        for k, v in direction_test(df.iloc[160:], sg.iloc[160:], p["horizon"]).items():
            for kk, vv in v.items():
                dirs[k][kk] = dirs[k].get(kk, 0) + vv
        if progress:
            progress((n + 1) / len(prices))
    tr = pd.DataFrame(trades)
    rd = pd.DataFrame(rand)
    res = dict(params=p, trades=tr, random=rd, direction=dirs, metrics=_metrics(tr) if len(tr) else {}, rmetrics=_metrics(rd) if len(rd) else {})
    if len(tr):
        tr = tr.sort_values("Exit")
        tr["PnL_Rs"] = tr.Ret * p["stake"]
        tr["Cum_Rs"] = tr.PnL_Rs.cumsum()
        res["dd_rs"] = float((tr.Cum_Rs - tr.Cum_Rs.cummax()).min())
        res["trades"] = tr
        cut = tr.Entry.quantile(0.6)
        res["is"], res["oos"] = _metrics(tr[tr.Entry <= cut]), _metrics(tr[tr.Entry > cut])
        res["by_year"] = tr.assign(Year=tr.Entry.dt.year).groupby("Year").Ret.agg(Trades="count", Win=lambda s: (s > 0).mean() * 100,
                                                                                 Mean=lambda s: s.mean() * 100).round(1)
        res["by_signal"] = tr.groupby("Signal").Ret.agg(Trades="count", Win=lambda s: (s > 0).mean() * 100, Mean=lambda s: s.mean() * 100).round(1)
        res["reasons"] = tr.Reason.value_counts()
    return res


def verdict(res):
    m, rm = res.get("metrics"), res.get("rmetrics")
    if not m or m["trades"] < 30:
        return "Too few trades to conclude anything (need 30+, ideally 100+)."
    msg = []
    msg.append(f"Average return per trade {m['mean']:+.1f}% (95% range {m['ci_lo']:+.1f}% to {m['ci_hi']:+.1f}%).")
    if m["ci_lo"] > 0:
        msg.append("The whole range is above zero, so there is some evidence of an edge in this simulation.")
    elif m["ci_hi"] < 0:
        msg.append("The whole range is below zero: this setup lost money in the simulation.")
    else:
        msg.append("The range includes zero, so you cannot tell this apart from luck.")
    if rm:
        msg.append(f"Random entries with the same exit rules returned {rm['mean']:+.1f}% per trade, so the signal added {m['mean'] - rm['mean']:+.1f} points.")
    return " ".join(msg)


if __name__ == "__main__":
    syms = sys.argv[1:] or DEFAULT_SYMBOLS
    print(f"Downloading {len(syms)} symbols (5 years)...")
    px = load_prices(syms)
    r = run_backtest(px)
    print(f"{len(px)} symbols tested")
    for k in ("metrics", "rmetrics", "is", "oos"):
        print(k, {a: round(b, 2) for a, b in r.get(k, {}).items()})
    print(r.get("by_year"))
    print(verdict(r))
    r["trades"].to_csv("backtest_trades.csv", index=False)
    print("Saved backtest_trades.csv")
