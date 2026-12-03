"""bn_lab.py - Bank Nifty ONE-LOT trade lab (pure logic, no Streamlit, no network).

  * P/L at every index level and time horizon (net of slippage and charges)
  * time decay, theta, gamma, delta, vega and a Greek attribution of any scenario
  * technical analysis: EMA 20 / 50, MACD, Fibonacci retracement, volume
  * headline sentiment (news + analyst/expert commentary headlines)
  * strike ranking that PREFERS ITM / near-the-money strikes (delta floor 0.40) and respects your capital

Premiums are Black-Scholes ESTIMATES unless taken from the option chain. Educational tool, not investment advice."""
from __future__ import annotations

import datetime as dt
import math
import re
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np
import pandas as pd

import options_lab as L
from tp_options import implied_vol, parse_expiry
from tp_risk import CostModel

LOT_DEFAULT = 30
BN_TICKER = "^NSEBANK"
VOL_PROXY_TICKER = "BANKBEES.NS"            # Bank Nifty ETF: has real traded volume when the index itself reports none
IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
_ND = NormalDist()


def now_ist_naive() -> dt.datetime:
    return dt.datetime.now(IST).replace(tzinfo=None)


def days_to_expiry(expiry, now: dt.datetime | None = None) -> float:
    """Calendar days (fractional) from `now` (IST, naive) to 15:30 on the expiry date. Never negative."""
    exp = parse_expiry(expiry)
    if exp is None:
        return 0.0
    now = now or now_ist_naive()
    return max((dt.datetime.combine(exp, dt.time(15, 30)) - now).total_seconds() / 86400, 0.0)


# ═════════════════════════ contract, charges, P/L ═════════════════════════
@dataclass
class Contract:
    kind: str                      # "CALL" or "PUT"
    strike: float
    expiry: dt.date
    days_left: float               # calendar days to expiry at entry
    prem: float                    # entry premium per unit (what you pay)
    iv: float                      # decimal, e.g. 0.15
    spot: float                    # index level at entry
    lot: int = LOT_DEFAULT
    lots: int = 1
    source: str = "model"

    @property
    def units(self) -> int:
        return self.lot * self.lots

    @property
    def cost(self) -> float:
        return self.prem * self.units


def value_at(c: Contract, S, days_left: float, iv: float | None = None):
    """Option value per unit at index level(s) S with `days_left` calendar days to expiry (intrinsic when <= 0)."""
    return L.price(S, c.strike, max(days_left, 0.0) / 365, iv or c.iv, c.kind)


def _charges_vec(buy_px: float, sell_px, units: float, cm: CostModel):
    """Vectorised twin of tp_risk.round_trip_costs (same formulas)."""
    sell_px = np.asarray(sell_px, dtype=float)
    buy_t = max(buy_px, 0.0) * units
    sell_t = np.maximum(sell_px, 0.0) * units
    brk_b = min(cm.brokerage_per_order, buy_t * cm.brokerage_pct_cap / 100) if buy_t > 0 else 0.0
    brk_s = np.where(sell_t > 0, np.minimum(cm.brokerage_per_order, sell_t * cm.brokerage_pct_cap / 100), 0.0)
    brk = brk_b + brk_s
    stt = sell_t * cm.stt_sell_pct / 100
    exch = (buy_t + sell_t) * cm.exch_txn_pct / 100
    sebi = (buy_t + sell_t) * cm.sebi_pct / 100
    stamp = buy_t * cm.stamp_buy_pct / 100
    gst = (brk + exch + sebi) * cm.gst_pct / 100
    return brk + stt + exch + sebi + stamp + gst


def net_from_value(c: Contract, value, cm: CostModel | None = None):
    """(gross, net, charges) in rupees for the whole position when the option is worth `value` per unit and you exit.
    Net includes slippage on both sides and all statutory charges."""
    cm = cm or CostModel()
    value = np.asarray(value, dtype=float)
    buy = c.prem + cm.slippage_pts
    sell = np.maximum(value - cm.slippage_pts, 0.0)
    ch = _charges_vec(buy, sell, c.units, cm)
    gross = (value - c.prem) * c.units
    net = (sell - buy) * c.units - ch
    return gross, net, ch


def default_horizons(c: Contract) -> list[tuple[str, float]]:
    """[(label, days elapsed)] - only horizons that end before expiry, plus 'Expiry'."""
    out = [("Now", 0.0)]
    for d in (1, 3, 5, 10, 15, 20):
        if d < c.days_left - 0.5:
            out.append((f"+{d} day" + ("s" if d > 1 else ""), float(d)))
    out.append(("Expiry", c.days_left))
    return out


def index_levels(spot: float, span_pct: float = 6.0, step: float = 100.0) -> np.ndarray:
    """Round index levels from spot-span% to spot+span%, `step` points apart, always including the spot itself."""
    lo = math.floor(spot * (1 - span_pct / 100) / step) * step
    hi = math.ceil(spot * (1 + span_pct / 100) / step) * step
    lv = np.arange(lo, hi + step / 2, step)
    return np.unique(np.round(np.append(lv, spot), 2))


def pnl_grid(c: Contract, levels, horizons=None, cm: CostModel | None = None, iv_shift: float = 0.0) -> pd.DataFrame:
    """Long table: Level, Move_pts, Move_pct, Horizon, DaysElapsed, Value, Gross, Charges, Net, NetPct (Net / premium paid).
    `iv_shift` is added to the implied volatility at every horizon after entry (decimal, e.g. -0.02 = IV falls 2 points)."""
    cm = cm or CostModel()
    levels = np.asarray(levels, dtype=float)
    frames = []
    for label, elapsed in (horizons or default_horizons(c)):
        left = max(c.days_left - elapsed, 0.0)
        iv = max(c.iv + (iv_shift if elapsed > 0 else 0.0), 0.05)
        val = value_at(c, levels, left, iv)
        gross, net, ch = net_from_value(c, val, cm)
        frames.append(pd.DataFrame(dict(Level=levels, Move_pts=levels - c.spot, Move_pct=(levels / c.spot - 1) * 100, Horizon=label,
                                        DaysElapsed=elapsed, Value=val, Gross=gross, Charges=ch, Net=net,
                                        NetPct=net / (c.prem * c.units) * 100)))
    return pd.concat(frames, ignore_index=True)


def pnl_pivot(grid: pd.DataFrame, col: str = "Net") -> pd.DataFrame:
    """Level x Horizon table of `col` (horizon order preserved)."""
    order = list(dict.fromkeys(grid["Horizon"]))
    p = grid.pivot(index="Level", columns="Horizon", values=col)[order]
    return p.sort_index()


def breakeven(c: Contract, elapsed: float, cm: CostModel | None = None, iv_shift: float = 0.0):
    """Index level at which the position's NET P&L is zero after `elapsed` days (bisection), or None."""
    cm = cm or CostModel()
    left = max(c.days_left - elapsed, 0.0)
    iv = max(c.iv + (iv_shift if elapsed > 0 else 0.0), 0.05)
    f = lambda s: float(net_from_value(c, value_at(c, s, left, iv), cm)[1])
    lo, hi = c.strike * 0.4, c.strike * 1.8
    flo, fhi = f(lo), f(hi)
    if flo * fhi > 0:
        return None
    for _ in range(80):
        mid = (lo + hi) / 2
        fm = f(mid)
        if (fm < 0) == (flo < 0):
            lo, flo = mid, fm
        else:
            hi = mid
    return (lo + hi) / 2


def max_loss(c: Contract, cm: CostModel | None = None) -> float:
    """Worst case for a bought option: the whole premium plus charges (index ends where the option is worthless)."""
    far = 1.0 if c.kind == "CALL" else c.strike * 10
    return float(-net_from_value(c, value_at(c, far, 0.0), cm)[1])


# ═════════════════════════ Greeks and time decay ═════════════════════════
def greek_snapshot(c: Contract, S: float | None = None, days_left: float | None = None, iv: float | None = None) -> dict:
    """Per-unit and per-lot Greeks. Rupee columns are for the whole position (lots x lot size)."""
    S = S or c.spot
    d = c.days_left if days_left is None else days_left
    v = iv or c.iv
    g = L.greeks(S, c.strike, max(d, 0) / 365, v, c.kind)
    p = float(value_at(c, S, d, v))
    u = c.units
    # rent-paying move m: 0.5*gamma*m^2 + |delta|*m = |theta| (index points the market must travel in your favour per day to stand still)
    a, b, cc = 0.5 * g["gamma"], abs(g["delta"]), -abs(g["theta"])
    m = (-b + math.sqrt(b * b - 4 * a * cc)) / (2 * a) if a > 0 else (abs(g["theta"]) / b if b else float("nan"))
    return dict(premium=p, delta=g["delta"], gamma=g["gamma"], theta_unit=g["theta"], vega_unit=g["vega"],
                delta_rs_per_100=g["delta"] * 100 * u, gamma_delta_change_per_100=g["gamma"] * 100,
                gamma_extra_rs_100=0.5 * g["gamma"] * 100 ** 2 * u, theta_rs_day=g["theta"] * u, theta_pct_day=(abs(g["theta"]) / p * 100) if p > 0 else float("nan"),
                vega_rs_pt=g["vega"] * u, rent_move_pts=m, intrinsic=max(S - c.strike, 0) if c.kind == "CALL" else max(c.strike - S, 0),
                time_value=p - (max(S - c.strike, 0) if c.kind == "CALL" else max(c.strike - S, 0)))


def decay_curve(c: Contract, S: float | None = None, iv: float | None = None) -> pd.DataFrame:
    """If the index stays at S: premium, share of premium left and the rupees lost per day (whole position) for each day until expiry."""
    S = S or c.spot
    rows = []
    n = int(math.floor(c.days_left))
    p0 = float(value_at(c, S, c.days_left, iv))
    for d in range(0, n + 1):
        left = c.days_left - d
        v = float(value_at(c, S, left, iv))
        nxt = float(value_at(c, S, max(left - 1, 0), iv))
        rows.append(dict(DaysElapsed=d, DaysLeft=left, Value=v, PctLeft=v / p0 * 100 if p0 else float("nan"),
                         LossPerDay=(v - nxt) * c.units if left > 1e-9 else float("nan")))      # no 'next day' on the expiry row
    return pd.DataFrame(rows)


def theta_by_dte(c: Contract, S: float | None = None, dtes=(45, 30, 20, 10, 5, 2, 1)) -> pd.DataFrame:
    """What holding THIS strike costs per day at different times to expiry (index at S, IV unchanged)."""
    S = S or c.spot
    rows = []
    for d in dtes:
        v = float(value_at(c, S, d))
        nxt = float(value_at(c, S, d - 1))
        rows.append(dict(DaysToExpiry=d, Premium=v, ThetaRsPerDay=-(v - nxt) * c.units, ThetaPctPerDay=(v - nxt) / v * 100 if v > 0 else float("nan")))
    return pd.DataFrame(rows)


def gamma_curve(c: Contract, levels, days_left: float | None = None, iv: float | None = None) -> pd.DataFrame:
    d = c.days_left if days_left is None else days_left
    rows = []
    for s in levels:
        g = L.greeks(float(s), c.strike, max(d, 0) / 365, iv or c.iv, c.kind)
        rows.append(dict(Level=float(s), Delta=g["delta"], Gamma=g["gamma"], DeltaChangePer100=g["gamma"] * 100))
    return pd.DataFrame(rows)


def attribution(c: Contract, S1: float, days_elapsed: float, iv_change_pts: float = 0.0, cm: CostModel | None = None) -> pd.DataFrame:
    """Split the P&L of a scenario into delta, gamma, theta, vega, higher-order remainder and charges (whole position, rupees)."""
    cm = cm or CostModel()
    g = L.greeks(c.spot, c.strike, max(c.days_left, 0) / 365, c.iv, c.kind)
    u = c.units
    dS = S1 - c.spot
    left = max(c.days_left - days_elapsed, 0.0)
    iv1 = max(c.iv + iv_change_pts / 100, 0.05)
    v1 = float(value_at(c, S1, left, iv1))
    total_gross = (v1 - c.prem) * u
    parts = dict(Delta=g["delta"] * dS * u, Gamma=0.5 * g["gamma"] * dS ** 2 * u, Theta=g["theta"] * days_elapsed * u, Vega=g["vega"] * iv_change_pts * u)
    other = total_gross - sum(parts.values())
    gross, net, ch = net_from_value(c, v1, cm)
    rows = [(k, v) for k, v in parts.items()] + [("Other (higher order)", other), ("Slippage and charges", float(net) - float(gross))]
    out = pd.DataFrame(rows, columns=["Effect", "Rs"])
    out.attrs["net"] = float(net)
    out.attrs["gross"] = float(gross)
    out.attrs["value"] = v1
    return out


# ═════════════════════════ technical analysis ═════════════════════════
def ema(s: pd.Series, n: int) -> pd.Series:
    return s.ewm(span=n, adjust=False).mean()


def macd_frame(close: pd.Series, fast=12, slow=26, sig=9) -> pd.DataFrame:
    line = ema(close, fast) - ema(close, slow)
    signal = ema(line, sig)
    return pd.DataFrame(dict(MACD=line, Signal=signal, Hist=line - signal))


def swing_points(df: pd.DataFrame, n: int = 5):
    """Confirmed fractal swing highs / lows as lists of (position, price). A swing needs n bars on each side."""
    h, l = df["High"].to_numpy(float), df["Low"].to_numpy(float)
    highs, lows = [], []
    for i in range(n, len(df) - n):
        if h[i] == h[i - n:i + n + 1].max():
            highs.append((i, float(h[i])))
        if l[i] == l[i - n:i + n + 1].min():
            lows.append((i, float(l[i])))
    return highs, lows


FIB_RATIOS = (0.236, 0.382, 0.5, 0.618, 0.786)


def fib_leg(df: pd.DataFrame, lookback: int = 120, n: int = 5):
    """The most recent completed swing leg. Returns dict(up, lo, hi, levels{ratio:price}, targets{ext:price}) or None."""
    d = df.tail(lookback).reset_index(drop=True)
    highs, lows = swing_points(d, n)
    if not highs or not lows:
        return None
    ih, ph = highs[-1]
    il, pl = lows[-1]
    if ih > il:                                              # last leg is UP: from the latest low before the high
        prev = [x for x in lows if x[0] < ih]
        if not prev:
            return None
        lo, hi = prev[-1][1], max(ph, float(d["High"].iloc[ih:].max()))
        up = True
    else:                                                    # last leg is DOWN
        prev = [x for x in highs if x[0] < il]
        if not prev:
            return None
        hi, lo = prev[-1][1], min(pl, float(d["Low"].iloc[il:].min()))
        up = False
    if hi <= lo:
        return None
    rng = hi - lo
    levels = {r: (hi - r * rng) if up else (lo + r * rng) for r in FIB_RATIOS}
    targets = {e: (hi + e * rng) if up else (lo - e * rng) for e in (0.272, 0.618)}
    return dict(up=up, lo=lo, hi=hi, levels=levels, targets=targets)


def _volume_state(d: pd.DataFrame, proxy: pd.DataFrame | None):
    """Pick a reliable volume series: the index's own, else the ETF proxy, else None."""
    def reliable(x):
        return x is not None and len(x) >= 30 and "Volume" in x and float((x["Volume"].tail(30) > 0).mean()) >= 0.8
    if reliable(d):
        return d["Volume"].astype(float), "index volume"
    if reliable(proxy):
        return proxy["Volume"].astype(float).reindex(d.index).ffill(), "BANKBEES ETF volume (proxy)"
    return None, "unavailable"


def ta_report(d: pd.DataFrame, proxy: pd.DataFrame | None = None, lookback: int = 120) -> dict:
    """Score the daily Bank Nifty chart from -100 (bearish) to +100 (bullish): EMA 20/50, MACD, Fibonacci, volume.
    Rules whose data is unavailable (usually volume) are left out and the score is rescaled, so it stays on a +-100 scale."""
    need = {"Open", "High", "Low", "Close"}
    if d is None or len(d) < 60 or not need.issubset(d.columns):
        return dict(ok=False, reason="Need at least 60 daily candles (Open, High, Low, Close).", score=None, bias="UNKNOWN", rules=[])
    d = d.dropna(subset=["Close"]).copy()
    c = d["Close"].astype(float)
    e20, e50 = ema(c, 20), ema(c, 50)
    m = macd_frame(c)
    last, rules = float(c.iloc[-1]), []

    def rule(name, pts, mx, detail):
        rules.append(dict(Rule=name, Points=int(pts), Max=int(mx), Detail=detail))

    pts = (8 if last > e20.iloc[-1] else -8) + (8 if last > e50.iloc[-1] else -8) + (8 if e20.iloc[-1] > e50.iloc[-1] else -8) + (6 if e20.iloc[-1] > e20.iloc[-6] else -6)
    rule("EMA 20 / EMA 50", pts, 30,
         f"Close {last:,.0f} is {'above' if last > e20.iloc[-1] else 'below'} EMA20 {e20.iloc[-1]:,.0f} and {'above' if last > e50.iloc[-1] else 'below'} EMA50 {e50.iloc[-1]:,.0f}; "
         f"EMA20 is {'above' if e20.iloc[-1] > e50.iloc[-1] else 'below'} EMA50 and {'rising' if e20.iloc[-1] > e20.iloc[-6] else 'falling'}.")
    ml, ms, mh, mh1 = float(m.MACD.iloc[-1]), float(m.Signal.iloc[-1]), float(m.Hist.iloc[-1]), float(m.Hist.iloc[-2])
    pts = (10 if ml > ms else -10) + (10 if ml > 0 else -10) + (10 if mh > mh1 else -10)
    rule("MACD (12, 26, 9)", pts, 30,
         f"MACD {ml:,.0f} is {'above' if ml > ms else 'below'} its signal {ms:,.0f} and {'above' if ml > 0 else 'below'} zero; histogram is {'rising' if mh > mh1 else 'falling'}.")
    fib = fib_leg(d, lookback)
    if fib is None:
        rule("Fibonacci", 0, 0, "No clear completed swing leg in the last %d candles; Fibonacci skipped." % lookback)
    else:
        rng = fib["hi"] - fib["lo"]
        if fib["up"]:
            r = (fib["hi"] - last) / rng
            if r <= 0.01:
                pts, txt = 10, "at the swing high: breakout zone"
            elif r <= 0.236:
                pts, txt = 12, "shallow pullback from the swing high (strong)"
            elif r <= 0.382:
                pts, txt = 16, "pullback to the 23.6-38.2% zone (healthy)"
            elif r <= 0.618:
                pts, txt = 20, "pullback to the 38.2-61.8% 'golden zone' (classic buy-the-dip area)"
            elif r <= 0.786:
                pts, txt = -5, "deep pullback past 61.8%: the up-move is weakening"
            else:
                pts, txt = -15, "retraced beyond 78.6%: the up-move is failing"
            rule("Fibonacci", pts, 20, f"Last leg UP {fib['lo']:,.0f} to {fib['hi']:,.0f}; price has retraced {r * 100:.0f}% ({txt}).")
        else:
            r = (last - fib["lo"]) / rng
            if r <= 0.01:
                pts, txt = -10, "at the swing low: breakdown zone"
            elif r <= 0.236:
                pts, txt = -12, "weak bounce from the swing low (strong downtrend)"
            elif r <= 0.382:
                pts, txt = -16, "bounce to the 23.6-38.2% zone (healthy for sellers)"
            elif r <= 0.618:
                pts, txt = -20, "bounce into the 38.2-61.8% zone (classic sell-the-rally area)"
            elif r <= 0.786:
                pts, txt = 5, "bounce past 61.8%: the down-move is weakening"
            else:
                pts, txt = 15, "retraced beyond 78.6%: the down-move is failing"
            rule("Fibonacci", pts, 20, f"Last leg DOWN {fib['hi']:,.0f} to {fib['lo']:,.0f}; price has bounced {r * 100:.0f}% ({txt}).")
    vol, vsrc = _volume_state(d, proxy)
    vinfo = dict(source=vsrc, reliable=vol is not None)
    if vol is None:
        rule("Volume", 0, 0, "Volume is not available (Yahoo reports zero for the index and the ETF proxy failed): volume rule skipped.")
    else:
        rv = float(vol.iloc[-1] / vol.iloc[-21:-1].mean()) if vol.iloc[-21:-1].mean() > 0 else float("nan")
        up_day = last >= float(c.iloc[-2])
        obv = (np.sign(c.diff().fillna(0)) * vol).cumsum()
        obv_up = float(obv.iloc[-1]) > float(obv.iloc[-11])
        pts = 0
        if rv >= 1.2:
            pts += 10 if up_day else -10
        pts += 10 if obv_up else -10
        vinfo.update(rel_vol=rv, obv_up=obv_up)
        rule("Volume", pts, 20,
             f"Latest volume is {rv:.2f}x its 20-day average on a {'up' if up_day else 'down'} day ({'confirms' if rv >= 1.2 else 'no strong confirmation'}); "
             f"on-balance volume is {'rising' if obv_up else 'falling'} over 10 days. Source: {vsrc}.")
    mx = sum(r["Max"] for r in rules)
    score = 100.0 * sum(r["Points"] for r in rules) / mx if mx else 0.0
    bias = "BULLISH" if score >= 25 else "BEARISH" if score <= -25 else "NEUTRAL"
    frame = pd.DataFrame(dict(Close=c, EMA20=e20, EMA50=e50)).join(m)
    return dict(ok=True, score=round(score, 1), bias=bias, rules=rules, fib=fib, volume=vinfo, frame=frame, last=last,
                asof=d.index[-1] if len(d) else None)


# ═════════════════════════ sentiment (news + analyst commentary headlines) ═════════════════════════
EXPERT_RE = re.compile(r"\b(expert|analyst|analysts|brokerage|strategist|says|view|views|outlook|target|recommends?|top picks?|technical|chart|support|resistance|"
                       r"motilal|kotak|jefferies|nomura|goldman|morgan stanley|clsa|ubs|citi|icici securities|axis securities|sharekhan|angel one|hdfc securities)\b", re.I)
FIN_LEXICON = {"rally": 2.0, "rallies": 2.0, "surge": 2.0, "surges": 2.0, "soar": 2.2, "soars": 2.2, "jump": 1.5, "jumps": 1.5, "gain": 1.5, "gains": 1.5,
               "bullish": 2.5, "bearish": -2.5, "slump": -2.2, "slumps": -2.2, "plunge": -2.6, "plunges": -2.6, "tumble": -2.2, "tumbles": -2.2,
               "selloff": -2.2, "sell-off": -2.2, "crash": -3.0, "slide": -1.5, "slides": -1.5, "upgrade": 1.5, "downgrade": -1.5, "npa": -1.0, "npas": -1.0,
               "slowdown": -1.5, "outflow": -1.5, "outflows": -1.5, "inflow": 1.5, "inflows": 1.5, "cut": 0.5, "hike": -0.5, "falls": -1.8, "fall": -1.5,
               "rises": 1.5, "rise": 1.3, "drops": -1.8, "drop": -1.5, "weak": -1.5, "strong": 1.5, "uptrend": 2.0, "downtrend": -2.0}
_SIA = None


def _sia():
    global _SIA
    if _SIA is None:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        _SIA = SentimentIntensityAnalyzer()
        _SIA.lexicon.update(FIN_LEXICON)
    return _SIA


SENT_SCALE = 250.0          # average VADER compound of +0.4 maps to +100 (headlines are rarely extreme)


def score_headlines(df: pd.DataFrame | None, half_life_days: float = 3.0) -> dict:
    """df needs Title (and optionally Source, AgeDays). Returns news / expert / combined scores in -100..+100 plus a per-headline table."""
    if df is None or len(df) == 0 or "Title" not in df:
        return dict(ok=False, reason="No headlines could be fetched.", news=None, expert=None, combined=None, table=pd.DataFrame(), n_news=0, n_expert=0)
    d = df.drop_duplicates("Title").copy()
    sia = _sia()
    d["Score"] = d["Title"].map(lambda t: sia.polarity_scores(str(t))["compound"])
    d["Kind"] = np.where(d["Title"].map(lambda t: bool(EXPERT_RE.search(str(t)))), "Expert / analyst", "News")
    age = d["AgeDays"].astype(float) if "AgeDays" in d else pd.Series(0.0, index=d.index)
    d["Weight"] = np.exp(-age / half_life_days)

    def wmean(x):
        return float((x["Score"] * x["Weight"]).sum() / x["Weight"].sum()) if len(x) and x["Weight"].sum() > 0 else None

    n, e = wmean(d[d.Kind == "News"]), wmean(d[d.Kind == "Expert / analyst"])
    scale = lambda v: None if v is None else float(np.clip(v * SENT_SCALE, -100, 100))
    sn, se = scale(n), scale(e)
    if sn is not None and se is not None:
        comb = 0.6 * sn + 0.4 * se
    else:
        comb = sn if sn is not None else se
    return dict(ok=True, news=sn, expert=se, combined=comb, n_news=int((d.Kind == "News").sum()), n_expert=int((d.Kind != "News").sum()),
                table=d.sort_values("Weight", ascending=False)[[c for c in ("Title", "Source", "AgeDays", "Kind", "Score") if c in d]].reset_index(drop=True))


def combine(ta_score: float | None, sent_score: float | None, w_ta: float = 0.7, w_sent: float = 0.3, thr: float = 20.0) -> dict:
    """Merge technical and sentiment scores into a direction. A heuristic: not a probability and not a prediction."""
    parts = [(ta_score, w_ta), (sent_score, w_sent)]
    avail = [(s, w) for s, w in parts if s is not None]
    if not avail:
        return dict(bias=None, direction="WAIT", conviction="none", conflict=False, notes=["No technical or sentiment data."])
    bias = sum(s * w for s, w in avail) / sum(w for _, w in avail)
    direction = "CALL" if bias >= thr else "PUT" if bias <= -thr else "WAIT"
    ab = abs(bias)
    levels = ["none", "low", "moderate", "high"]
    lvl = 0 if ab < thr else 1 if ab < 40 else 2 if ab < 60 else 3
    conflict = ta_score is not None and sent_score is not None and ta_score * sent_score < 0 and min(abs(ta_score), abs(sent_score)) >= 15
    notes = []
    if conflict:
        lvl = max(lvl - 1, 0)
        notes.append("Technicals and news disagree: lower conviction. Consider waiting or keeping size small.")
    if ta_score is None:
        notes.append("No technical score (data missing): direction rests on sentiment alone.")
    if sent_score is None:
        notes.append("No sentiment score (headlines unavailable): direction rests on technicals alone.")
    if direction != "WAIT" and lvl == 0:
        direction = "WAIT"
    return dict(bias=bias, direction=direction, conviction=levels[lvl], conflict=conflict, notes=notes)


# ═════════════════════════ strike ranking (ITM-first) ═════════════════════════
@dataclass
class RankRules:
    policy: str = "ITM"                  # "ITM" (ITM and ATM only), "ATM_ITM" (ATM +-1 step and ITM), "ANY"
    step: int = 100                      # Bank Nifty strike interval
    max_itm_steps: int = 8
    delta_min: float = 0.40              # hard floor: no lottery tickets
    delta_band: tuple = (0.55, 0.80)     # the zone that scores full marks
    min_dte: float = 5.0
    min_premium: float = 15.0
    max_cost_pct: float = 80.0           # one lot may cost at most this % of capital
    stop_pct: float = 30.0               # planned premium stop-loss
    max_stop_loss_pct: float = 30.0      # loss at the stop, as % of capital
    max_spread_pct: float = 3.0
    min_volume: float = 100.0
    min_oi: float = 500.0
    hold_days: float = 5.0               # holding period used for expected-value scenarios
    max_tilt: float = 0.35               # biggest drift (in sigma of the holding period) the combined view can assume
    lots: int = 1


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except Exception:
        return None


def _quantile_z(n: int = 400) -> np.ndarray:
    return np.array([_ND.inv_cdf((i + 0.5) / n) for i in range(n)])


_Z = _quantile_z()


def _p_profit_expiry(spot: float, be: float, kind: str, t: float, atm_iv: float) -> float:
    """Chance of finishing beyond break-even at expiry (lognormal, risk-neutral drift)."""
    if t <= 0:
        return float("nan")
    z = (math.log(be / spot) - (L.RATE - atm_iv ** 2 / 2) * t) / (atm_iv * math.sqrt(t))
    p_above = 1 - _ND.cdf(z)
    return p_above if kind == "CALL" else 1 - p_above


def _ev(c: Contract, atm_iv: float, hold: float, tilt: float, cm: CostModel, stop_pct: float) -> dict:
    """Expected net P&L at the end of the holding period (IV unchanged), index drift tilted by `tilt` sigmas of the period."""
    T = hold / 365
    s = atm_iv * math.sqrt(T)
    S_h = c.spot * np.exp((L.RATE - atm_iv ** 2 / 2) * T + tilt * s + s * _Z)
    val = value_at(c, S_h, c.days_left - hold)
    _, net, _ = net_from_value(c, val, cm)
    cost = c.prem * c.units
    pct = net / cost * 100
    return dict(ev_rs=float(net.mean()), ev_pct=float(pct.mean()), p_gain=float((net > 0).mean() * 100), p_stop=float((pct <= -stop_pct).mean() * 100),
                median_pct=float(np.median(pct)))


def _ramp(x, a, b):
    """0 at a, 1 at b, linear in between (works for a > b too)."""
    if b == a:
        return 1.0
    return float(min(max((x - a) / (b - a), 0.0), 1.0))


def _delta_zone(d: float, band) -> float:
    lo, hi = band
    if lo <= d <= hi:
        return 1.0
    return _ramp(d, 0.40, lo) if d < lo else _ramp(d, 0.95, hi)


def _moneyness(kind: str, spot: float, k: float, step: float) -> str:
    itm = (spot - k) if kind == "CALL" else (k - spot)
    if abs(itm) <= step / 2:
        return "ATM"
    return "ITM" if itm > 0 else "OTM"


@dataclass
class Ranking:
    table: pd.DataFrame
    best: dict | None
    warnings: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    alt: dict | None = None            # lower-cash alternative: the passing strike closest to the money


def _candidates_from_chain(chain: pd.DataFrame, expiry, kind: str):
    pre = "CE" if kind == "CALL" else "PE"
    d = chain.copy()
    if "Expiry" in d and d["Expiry"].notna().any():
        d["_e"] = d["Expiry"].map(parse_expiry)
        d = d[d["_e"] == parse_expiry(expiry)]
    out = []
    for _, r in d.iterrows():
        k = _f(r.get("Strike"))
        if k is None:
            continue
        bid, ask, ltp = _f(r.get(f"{pre}_bid")), _f(r.get(f"{pre}_ask")), _f(r.get(f"{pre}_LTP"))
        if ask and ask > 0:
            prem, src = ask, "chain ask"
        elif ltp and ltp > 0:
            prem, src = ltp, "chain LTP (no quote)"
        else:
            prem, src = None, "no price"
        spread = None
        if bid and ask and bid > 0 and ask > 0 and ask >= bid:
            spread = (ask - bid) / ((ask + bid) / 2) * 100
        out.append(dict(k=k, prem=prem, src=src, spread=spread, iv_chain=(_f(r.get(f"{pre}_IV")) or 0) / 100 or None,
                        vol=_f(r.get(f"{pre}_vol")), oi=_f(r.get(f"{pre}_OI"))))
    return out


def rank_strikes(chain: pd.DataFrame | None, spot: float, expiry, days_left: float, kind: str, capital: float, atm_iv: float, bias: float = 0.0,
                 rules: RankRules | None = None, lot: int = LOT_DEFAULT, cm: CostModel | None = None) -> Ranking:
    """Rank strikes for ONE lot. Hard rules reject a strike (reason shown); the rest are scored 0-100. The best row is the top-scoring row that passes."""
    rules = rules or RankRules()
    cm = cm or CostModel()
    warns, notes = [], []
    if not (spot and spot > 0) or not (atm_iv and atm_iv > 0):
        return Ranking(pd.DataFrame(), None, ["Index level or volatility missing: ranking disabled."], [])
    if days_left < rules.min_dte:
        warns.append(f"Only {days_left:.1f} days to expiry (minimum {rules.min_dte:g}): decay and gamma are extreme in the last days; ranking disabled.")
        return Ranking(pd.DataFrame(), None, warns, notes)
    if chain is not None and len(chain) and _candidates_from_chain(chain, expiry, kind):
        cands = _candidates_from_chain(chain, expiry, kind)
        notes.append("Premiums are the chain's ask prices (LTP when no quote); IV is backed out from each premium.")
    else:
        step = rules.step
        atm = round(spot / step) * step
        sgn = 1 if kind == "CALL" else -1
        ks = [atm - sgn * i * step for i in range(-14, rules.max_itm_steps + 3)]            # i<0 is OTM, i>0 is ITM
        cands = [dict(k=float(k), prem=float(L.price(spot, k, days_left / 365, atm_iv, kind)), src="model (flat IV)", spread=None, iv_chain=None, vol=None, oi=None) for k in ks]
        notes.append("No option chain: premiums are Black-Scholes estimates at one flat IV (real chains have a volatility skew). Confirm on your broker.")
    tilt = float(np.clip(bias / 100.0, -1, 1)) * rules.max_tilt
    exp_move_pct = atm_iv * math.sqrt(days_left / 365) * 100
    rows = []
    for cd in cands:
        k, prem = cd["k"], cd["prem"]
        mny = _moneyness(kind, spot, k, rules.step)
        row = dict(Strike=k, Type=mny, Prem=prem, Source=cd["src"])
        reject = []
        if prem is None or prem <= 0:
            row["Reject"] = "no usable price"
            rows.append(row)
            continue
        iv = implied_vol(prem, spot, k, days_left / 365, kind) or cd["iv_chain"] or atm_iv
        c = Contract(kind, k, parse_expiry(expiry) or dt.date.today(), days_left, float(prem), float(iv), spot, lot, rules.lots, cd["src"])
        g = greek_snapshot(c)
        ev = _ev(c, atm_iv, min(rules.hold_days, max(days_left - 1, 0.5)), tilt, cm, rules.stop_pct)
        ev0 = _ev(c, atm_iv, min(rules.hold_days, max(days_left - 1, 0.5)), 0.0, cm, rules.stop_pct)
        be = k + prem if kind == "CALL" else k - prem
        cost = prem * c.units
        stop_loss = cost * rules.stop_pct / 100
        ad = abs(g["delta"])
        tv_share = g["time_value"] / g["premium"] * 100 if g["premium"] > 0 else float("nan")
        row.update(IV=iv * 100, LotCost=cost, CostPct=cost / capital * 100, Delta=ad, Gamma=g["gamma"], ThetaRsDay=g["theta_rs_day"], ThetaPctDay=g["theta_pct_day"],
                   TimeValuePct=tv_share, BE=be, BEmovePct=(be / spot - 1) * 100 * (1 if kind == "CALL" else -1) , PprofitExpiry=_p_profit_expiry(spot, be, kind, days_left / 365, atm_iv) * 100,
                   EVpct=ev["ev_pct"], EVrs=ev["ev_rs"], EV0pct=ev0["ev_pct"], Pgain=ev["p_gain"], Pstop=ev["p_stop"], StopLossRs=stop_loss, SpreadPct=cd["spread"])
        if prem < rules.min_premium:
            reject.append(f"premium below {rules.min_premium:g}")
        if ad < rules.delta_min:
            reject.append(f"delta {ad:.3f} below the {rules.delta_min:.2f} floor (too far out of the money)")
        if rules.policy == "ITM" and mny == "OTM":
            reject.append("OTM is excluded by the ITM policy")
        if rules.policy == "ATM_ITM" and mny == "OTM" and abs(spot - k) > rules.step * 1.5:
            reject.append("more than one step out of the money")
        if mny == "ITM" and abs(spot - k) > rules.max_itm_steps * rules.step:
            reject.append(f"deeper than {rules.max_itm_steps} steps in the money")
        if cost > capital:
            reject.append(f"lot costs Rs {cost:,.0f}, more than your capital")
        elif cost > capital * rules.max_cost_pct / 100:
            reject.append(f"lot costs {cost / capital * 100:.0f}% of capital (limit {rules.max_cost_pct:.0f}%)")
        if stop_loss > capital * rules.max_stop_loss_pct / 100:
            reject.append(f"loss at the {rules.stop_pct:.0f}% stop is Rs {stop_loss:,.0f} = {stop_loss / capital * 100:.0f}% of capital (limit {rules.max_stop_loss_pct:.0f}%)")
        if cd["spread"] is not None and cd["spread"] > rules.max_spread_pct:
            reject.append(f"bid-ask spread {cd['spread']:.1f}% is too wide")
        if cd["vol"] is not None and cd["vol"] < rules.min_volume:
            reject.append(f"traded volume {cd['vol']:.0f} is too low")
        if cd["oi"] is not None and cd["oi"] < rules.min_oi:
            reject.append(f"open interest {cd['oi']:.0f} is too low")
        liq = 0.5 if cd["spread"] is None else _ramp(cd["spread"], 3.0, 1.0)
        comps = dict(delta_zone=_delta_zone(ad, rules.delta_band), theta_drag=_ramp(g["theta_pct_day"], 5.0, 1.5), time_value=_ramp(tv_share, 100.0, 20.0),
                     ev=_ramp(ev["ev_pct"], -25.0, 10.0), breakeven=_ramp(max(row["BEmovePct"], 0.0) / exp_move_pct if exp_move_pct else 1, 1.0, 0.35),
                     liquidity=liq, capital_fit=_ramp(cost / capital * 100, 100.0, 50.0))
        w = dict(delta_zone=0.25, theta_drag=0.20, time_value=0.05, ev=0.25, breakeven=0.10, liquidity=0.05, capital_fit=0.10)
        row["Score"] = 100 * sum(w[k_] * comps[k_] for k_ in w)
        row["Reject"] = "; ".join(reject)
        rows.append(row)
    t = pd.DataFrame(rows)
    if t.empty:
        return Ranking(t, None, warns + ["No strikes to rank."], notes)
    t["_pass"] = t["Reject"].eq("")
    t = t.sort_values(["_pass", "Score"], ascending=[False, False], na_position="last").drop(columns="_pass").reset_index(drop=True)
    ok = t[t["Reject"].eq("") & t["Score"].notna()]
    best = ok.iloc[0].to_dict() if len(ok) else None
    alt = None
    if best is not None and len(ok) > 1:
        near = ok.iloc[(ok["Strike"] - spot).abs().argsort().iloc[0]].to_dict()
        if near["Strike"] != best["Strike"] and near["LotCost"] < best["LotCost"]:
            alt = near
    if best is None:
        warns.append("No strike passes your rules (policy, delta floor, capital and risk limits). See the Reject column, and consider a debit spread or a smaller-premium expiry; do not fall back to a far OTM strike.")
    return Ranking(t, best, warns, notes, alt)


def contract_from_row(row: dict, kind: str, spot: float, expiry, days_left: float, lot: int = LOT_DEFAULT, lots: int = 1) -> Contract:
    return Contract(kind, float(row["Strike"]), parse_expiry(expiry) or dt.date.today(), days_left, float(row["Prem"]), float(row["IV"]) / 100, spot, lot, lots, str(row.get("Source", "model")))


def spread_alternative(kind: str, spot: float, days_left: float, iv: float, buy_strike: float, width: float = 1000.0, lot: int = LOT_DEFAULT) -> dict:
    """Debit spread that keeps near-the-money delta for less cash: buy `buy_strike`, sell the strike `width` points further out. Model prices."""
    sell_strike = buy_strike + width if kind == "CALL" else buy_strike - width
    t = days_left / 365
    pb, ps = float(L.price(spot, buy_strike, t, iv, kind)), float(L.price(spot, sell_strike, t, iv, kind))
    debit = pb - ps
    return dict(kind=kind, buy=buy_strike, sell=sell_strike, debit=debit, cost_lot=debit * lot, max_profit_lot=(width - debit) * lot,
                breakeven=buy_strike + debit if kind == "CALL" else buy_strike - debit, max_loss_lot=debit * lot)
