"""trend_pullback_strategy.py - Professional option-buyer strategy: Trend + Pullback + Momentum confirmation.

Pure logic (no Streamlit, no network) so it can be unit-tested with mocked candles.
It produces EDUCATIONAL signals on the UNDERLYING index (NIFTY / BANKNIFTY) from 5-minute candles:

  CE BUY  - 15m structure bullish (HH+HL), price > session VWAP, EMA20 > EMA50 (15m), not sideways / not too volatile,
            a pullback to VWAP / EMA20 / broken resistance that keeps the structure intact,
            then a COMPLETED 5m bullish candle closing above the previous candle's high.
  PE BUY  - the mirror image.
  NO TRADE - anything else, with the reasons.

Integrity rules built in
  * Only COMPLETED candles are used (the still-forming candle is dropped).
  * 15m indicators are joined to 5m rows by candle END time, so a 5m decision never sees a 15m candle that was not finished yet
    (no look-ahead; the same code path is used live and in the backtest).
  * Index volume from Yahoo is usually 0. When volume is not reliable, VWAP falls back to an equal-weight typical-price average
    (flagged `vwap_proxy`) and the volume rule is skipped (and said so).
  * The rule-confluence score is a HEURISTIC count of satisfied rules. It is not a probability of profit.
Educational tool, not investment advice."""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field, asdict

import numpy as np
import pandas as pd

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))
TZ_NAME = "Asia/Kolkata"
REQUIRED = ["Open", "High", "Low", "Close"]


@dataclass
class StrategyConfig:
    bar_minutes: int = 5
    session_open: dt.time = dt.time(9, 15)
    session_close: dt.time = dt.time(15, 30)
    ema_fast: int = 20
    ema_slow: int = 50
    atr_len: int = 14
    swing_n: int = 2                    # fractal width (bars each side) for 15m swing highs / lows
    min_trend_atr: float = 0.5          # |EMA20-EMA50| must be at least this many 15m ATRs, else "sideways"
    er_len: int = 20                    # 15m bars for the efficiency ratio (net move / total path length)
    min_efficiency: float = 0.25        # below this the market is choppy / sideways even if the EMAs are apart (pure noise averages ~0.18)
    max_atr_pct: float = 0.8            # 15m ATR above this % of price = "excessively volatile"
    touch_atr: float = 0.35             # pullback must come within this many 5m ATRs of the level
    pullback_lookback: int = 12         # 5m bars (1 hour) searched for the pullback
    min_pullback_atr: float = 0.5       # pullback depth, in 5m ATRs, to count as a real retracement
    max_extension_atr: float = 2.5      # close may not be further than this from the pullback extreme (5m ATRs)
    max_ema_dist_atr: float = 2.0       # ... nor from EMA20 (5m)
    use_volume: bool = True
    min_rel_volume: float = 1.0         # signal-bar volume / mean of previous 20 bars
    rel_vol_len: int = 20
    earliest_entry: dt.time = dt.time(9, 30)
    latest_entry: dt.time = dt.time(14, 45)
    cooldown_bars: int = 12             # bars before a second signal on the same side
    max_signals_per_day: int = 3
    stop_buffer_atr: float = 0.25       # invalidation = pullback extreme -/+ this many 5m ATRs
    max_data_lag_min: float = 15.0      # stale-data limit while the market is open
    min_bars: int = 200                 # 5m bars needed so the 15m EMA50 is warmed up
    volume_reliable_share: float = 0.9  # share of bars with volume > 0 needed to trust volume


# ───────────────────────────── data ─────────────────────────────
@dataclass
class DataCheck:
    ok: bool
    issues: list = field(default_factory=list)
    warnings: list = field(default_factory=list)
    last_bar_end: pd.Timestamp | None = None
    lag_min: float | None = None
    volume_reliable: bool = False
    bars: int = 0


def to_ist_naive(df: pd.DataFrame) -> pd.DataFrame:
    d = df.copy()
    if getattr(d.index, "tz", None) is not None:
        d.index = d.index.tz_convert(TZ_NAME).tz_localize(None)
    return d


def naive_ist(now: dt.datetime | None = None) -> pd.Timestamp:
    """'now' as a timezone-naive IST timestamp (the convention of every candle index in this project)."""
    if now is None:
        now = dt.datetime.now(IST)
    if now.tzinfo is not None:
        now = now.astimezone(IST).replace(tzinfo=None)
    return pd.Timestamp(now)


def clean_candles(df: pd.DataFrame, cfg: StrategyConfig, now: dt.datetime | None = None) -> pd.DataFrame:
    """Sort, de-duplicate, keep only regular-session candles and drop the candle that is still forming.
    `now` None = keep everything that is in the frame (used by the backtest and tests)."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=REQUIRED + ["Volume"])
    d = to_ist_naive(df)
    d = d[~d.index.duplicated(keep="last")].sort_index()
    t = d.index.time
    d = d[[cfg.session_open <= x < cfg.session_close for x in t]]
    if "Volume" not in d:
        d["Volume"] = 0.0
    if now is not None:
        n = naive_ist(now)
        d = d[d.index + pd.Timedelta(minutes=cfg.bar_minutes) <= n]
    return d


def validate_candles(df: pd.DataFrame, cfg: StrategyConfig, now: dt.datetime | None = None, market_open: bool | None = None) -> DataCheck:
    """Decide whether signals may be generated. `df` should already be cleaned. Stale data blocks signals only while the market is open."""
    chk = DataCheck(ok=False, bars=0 if df is None else len(df))
    if df is None or len(df) == 0:
        chk.issues.append("No candle data received.")
        return chk
    miss = [c for c in REQUIRED if c not in df]
    if miss:
        chk.issues.append(f"Missing columns: {', '.join(miss)}.")
        return chk
    if df[REQUIRED].isna().any().any():
        chk.issues.append("Candles contain missing (NaN) prices.")
    if (df.High < df.Low).any() or (df[REQUIRED] <= 0).any().any():
        chk.issues.append("Candles contain invalid prices (High < Low or price <= 0).")
    if len(df) < cfg.min_bars:
        chk.issues.append(f"Only {len(df)} five-minute candles; at least {cfg.min_bars} are needed to warm up the 15m EMA50.")
    vol = df["Volume"] if "Volume" in df else pd.Series(0, index=df.index)
    chk.volume_reliable = bool((vol.fillna(0) > 0).mean() >= cfg.volume_reliable_share)
    if not chk.volume_reliable:
        chk.warnings.append("Index volume is not reliable (mostly zero): VWAP uses an equal-weight proxy and the volume rule is skipped.")
    chk.last_bar_end = df.index[-1] + pd.Timedelta(minutes=cfg.bar_minutes)
    if now is not None:
        chk.lag_min = max(0.0, (naive_ist(now) - chk.last_bar_end).total_seconds() / 60)
        if market_open and chk.lag_min > cfg.max_data_lag_min:
            chk.issues.append(f"Data is stale: last completed candle ended {chk.lag_min:.0f} min ago (limit {cfg.max_data_lag_min:.0f} min).")
        elif not market_open:
            chk.warnings.append("Market is closed: showing the analysis of the last completed candle. It is not actionable.")
    chk.ok = not chk.issues
    return chk


# ───────────────────────────── indicators ─────────────────────────────
def wilder_atr(h, l, c, n):
    tr = pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False, min_periods=n).mean()


def session_vwap(d: pd.DataFrame, volume_reliable: bool) -> pd.Series:
    """Session (per-day) VWAP of typical price. Without reliable volume: running mean of typical price (proxy)."""
    tp = (d.High + d.Low + d.Close) / 3
    day = pd.Series(d.index.date, index=d.index)
    if volume_reliable:
        v = d.Volume.fillna(0)
        return (tp * v).groupby(day).cumsum() / v.groupby(day).cumsum().replace(0, np.nan)
    return tp.groupby(day).cumsum() / (tp.groupby(day).cumcount() + 1)


def make_15m(d5: pd.DataFrame, cfg: StrategyConfig) -> pd.DataFrame:
    """Complete 15m candles built from 5m candles (anchored at the session open). Index = candle START; column `end` = candle END."""
    k = cfg.bar_minutes
    per = 15 // k
    mins = (d5.index.hour * 60 + d5.index.minute) - (cfg.session_open.hour * 60 + cfg.session_open.minute)
    key = pd.DataFrame({"date": d5.index.date, "slot": mins // 15}, index=d5.index)
    g = d5.groupby([key["date"], key["slot"]])
    out = g.agg(Open=("Open", "first"), High=("High", "max"), Low=("Low", "min"), Close=("Close", "last"), Volume=("Volume", "sum"),
                n=("Close", "size"), start=("Close", lambda s: s.index[0]))
    out = out[out.n == per].copy()
    out.index = pd.DatetimeIndex(out.pop("start"))
    out["end"] = out.index + pd.Timedelta(minutes=15)
    return out.drop(columns="n").sort_index()


def swing_events(d15: pd.DataFrame, n: int) -> pd.DataFrame:
    """Confirmed fractal swings. A swing at bar j is only KNOWN n bars later (confirm_end = end of bar j+n)."""
    rows = []
    h, l, e = d15.High.values, d15.Low.values, d15.end.values
    for j in range(n, len(d15) - n):
        if all(h[j] > h[j - m] for m in range(1, n + 1)) and all(h[j] >= h[j + m] for m in range(1, n + 1)):
            rows.append((pd.Timestamp(e[j + n]), "H", float(h[j]), pd.Timestamp(d15.index[j])))
        if all(l[j] < l[j - m] for m in range(1, n + 1)) and all(l[j] <= l[j + m] for m in range(1, n + 1)):
            rows.append((pd.Timestamp(e[j + n]), "L", float(l[j]), pd.Timestamp(d15.index[j])))
    return pd.DataFrame(rows, columns=["confirm_end", "type", "price", "bar_start"]).sort_values("confirm_end").reset_index(drop=True)


def structure_at(sw: pd.DataFrame, t: pd.Timestamp):
    """('bull' | 'bear' | 'mixed' | 'unknown', last swing high, last swing low) known at time t."""
    k = sw[sw.confirm_end <= t]
    hs, ls = k[k.type == "H"].price.values, k[k.type == "L"].price.values
    if len(hs) < 2 or len(ls) < 2:
        return "unknown", (hs[-1] if len(hs) else np.nan), (ls[-1] if len(ls) else np.nan)
    if hs[-1] > hs[-2] and ls[-1] > ls[-2]:
        s = "bull"
    elif hs[-1] < hs[-2] and ls[-1] < ls[-2]:
        s = "bear"
    else:
        s = "mixed"
    return s, hs[-1], ls[-1]


@dataclass
class Features:
    f: pd.DataFrame             # one row per completed 5m candle, indexed by candle START
    sw: pd.DataFrame            # confirmed 15m swings
    d15: pd.DataFrame
    volume_reliable: bool
    cfg: StrategyConfig


def build_features(d5: pd.DataFrame, cfg: StrategyConfig | None = None, volume_reliable: bool | None = None) -> Features:
    """All indicators for every completed 5m candle. Everything is causal: row i only uses information available at the END of candle i."""
    cfg = cfg or StrategyConfig()
    d = d5[[c for c in ["Open", "High", "Low", "Close", "Volume"] if c in d5]].copy()
    if "Volume" not in d:
        d["Volume"] = 0.0
    if volume_reliable is None:
        volume_reliable = bool((d.Volume.fillna(0) > 0).mean() >= cfg.volume_reliable_share)
    d["end"] = d.index + pd.Timedelta(minutes=cfg.bar_minutes)
    d["date"] = d.index.date
    d["vwap"] = session_vwap(d, volume_reliable)
    d["ema20_5"] = d.Close.ewm(span=cfg.ema_fast, adjust=False).mean()
    d["atr5"] = wilder_atr(d.High, d.Low, d.Close, cfg.atr_len)
    d["rel_vol"] = d.Volume / d.Volume.rolling(cfg.rel_vol_len).mean().shift(1).replace(0, np.nan) if volume_reliable else np.nan
    day_hi, day_lo = d.groupby("date").High.max(), d.groupby("date").Low.max() * 0 + d.groupby("date").Low.min()
    dates = list(day_hi.index)
    prev = {dates[i]: dates[i - 1] for i in range(1, len(dates))}
    d["pdh"] = d["date"].map(lambda x: day_hi[prev[x]] if x in prev else np.nan)
    d["pdl"] = d["date"].map(lambda x: day_lo[prev[x]] if x in prev else np.nan)

    d15 = make_15m(d, cfg)
    if len(d15):
        d15["ema20"] = d15.Close.ewm(span=cfg.ema_fast, adjust=False).mean()
        d15["ema50"] = d15.Close.ewm(span=cfg.ema_slow, adjust=False).mean()
        d15["atr15"] = wilder_atr(d15.High, d15.Low, d15.Close, cfg.atr_len)
        path = d15.Close.diff().abs().rolling(cfg.er_len).sum()
        d15["er15"] = (d15.Close - d15.Close.shift(cfg.er_len)).abs() / path.replace(0, np.nan)
        right = d15[["end", "ema20", "ema50", "atr15", "er15"]].rename(columns={"ema20": "ema20_15", "ema50": "ema50_15"}).sort_values("end")
        m = pd.merge_asof(d.reset_index().rename(columns={d.index.name or "index": "start"}).sort_values("end"), right, on="end", direction="backward")
        d = m.set_index("start").sort_index()
    else:
        for c in ("ema20_15", "ema50_15", "atr15", "er15"):
            d[c] = np.nan
    d["trend_strength"] = (d.ema20_15 - d.ema50_15) / d.atr15
    d["atr15_pct"] = d.atr15 / d.Close * 100
    sw = swing_events(d15, cfg.swing_n) if len(d15) else pd.DataFrame(columns=["confirm_end", "type", "price", "bar_start"])
    return Features(d, sw, d15, volume_reliable, cfg)


# ───────────────────────────── signals ─────────────────────────────
@dataclass
class Signal:
    side: str                    # "CE BUY" | "PE BUY" | "NO TRADE"
    ts: pd.Timestamp             # decision time = END of the signal candle
    bar_start: pd.Timestamp
    price: float                 # index close of the signal candle
    passed: list = field(default_factory=list)
    failed: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    invalidation: float | None = None
    risk_points: float | None = None
    atr5: float | None = None
    score: int = 0
    pullback_level: str = ""
    pullback_extreme: float | None = None
    confirmation: str = ""
    trend_strength: float | None = None
    atr15_pct: float | None = None
    vwap_proxy: bool = False

    @property
    def direction(self):
        return 1 if self.side == "CE BUY" else -1 if self.side == "PE BUY" else 0

    def as_dict(self):
        return asdict(self)


def _rule(res, name, ok, detail):
    res.append((name, bool(ok), detail))
    return ok


def evaluate(F: Features, i: int) -> Signal:
    """Evaluate the strategy on completed 5m candle number i (0-based). Uses only data up to the end of candle i."""
    cfg, f = F.cfg, F.f
    r = f.iloc[i]
    ts_end, start, close = r.end, f.index[i], float(r.Close)
    sig = Signal("NO TRADE", ts_end, start, close, atr5=float(r.atr5) if pd.notna(r.atr5) else None, vwap_proxy=not F.volume_reliable,
                 trend_strength=None if pd.isna(r.trend_strength) else float(r.trend_strength),
                 atr15_pct=None if pd.isna(r.atr15_pct) else float(r.atr15_pct))
    if pd.isna(r.atr5) or pd.isna(r.ema50_15) or pd.isna(r.atr15) or pd.isna(r.vwap):
        sig.failed.append("Indicators not warmed up yet (need more candles).")
        return sig
    struct, last_sh, last_sl = structure_at(F.sw, ts_end)
    if struct in ("unknown", "mixed"):
        sig.failed.append("15m market structure is " + ("not established yet" if struct == "unknown" else "mixed (no clean HH+HL or LH+LL)") + ".")
        return sig
    s = 1 if struct == "bull" else -1
    side = "CE BUY" if s > 0 else "PE BUY"
    rules: list = []
    atr = float(r.atr5)
    _rule(rules, "15m structure", True, "higher highs + higher lows" if s > 0 else "lower highs + lower lows")
    _rule(rules, "Price vs VWAP", s * (close - r.vwap) > 0, f"close {close:,.0f} {'above' if s > 0 else 'below'} VWAP {r.vwap:,.0f}")
    _rule(rules, "EMA20 vs EMA50 (15m)", s * (r.ema20_15 - r.ema50_15) > 0, f"EMA20 {r.ema20_15:,.0f} {'>' if s > 0 else '<'} EMA50 {r.ema50_15:,.0f}")
    er = float(r.er15) if pd.notna(r.er15) else 0.0
    _rule(rules, "Not sideways", abs(r.trend_strength) >= cfg.min_trend_atr and er >= cfg.min_efficiency,
          f"EMA gap {abs(r.trend_strength):.2f} ATR (min {cfg.min_trend_atr}), efficiency {er:.2f} (min {cfg.min_efficiency})")
    _rule(rules, "Not too volatile", r.atr15_pct <= cfg.max_atr_pct, f"15m ATR {r.atr15_pct:.2f}% of price (max {cfg.max_atr_pct}%)")
    _rule(rules, "Entry time window", cfg.earliest_entry <= ts_end.time() <= cfg.latest_entry,
          f"{ts_end:%H:%M} (allowed {cfg.earliest_entry:%H:%M}-{cfg.latest_entry:%H:%M})")

    # pullback: look back over the last N candles of the same session
    lo_i = max(0, i - cfg.pullback_lookback)
    w = f.iloc[lo_i:i + 1]
    w = w[w.date == r.date]
    broken = [p for p in F.sw[(F.sw.confirm_end <= ts_end) & (F.sw.type == ("H" if s > 0 else "L"))].price.values[-6:] if (p < close if s > 0 else p > close)]
    touched = []
    if s > 0:
        ext_idx = int(np.argmin(w.Low.values)); ext = float(w.Low.values[ext_idx])
    else:
        ext_idx = int(np.argmax(w.High.values)); ext = float(w.High.values[ext_idx])
    ext_row = w.iloc[ext_idx]
    tol = cfg.touch_atr * atr
    broken_name = "broken resistance" if s > 0 else "broken support"
    for name, lvl in (("VWAP", float(ext_row.vwap)), ("EMA20 (5m)", float(ext_row.ema20_5))):
        if s > 0 and ext <= lvl + tol and float(ext_row.Close) >= lvl - tol:
            touched.append(name)
        if s < 0 and ext >= lvl - tol and float(ext_row.Close) <= lvl + tol:
            touched.append(name)
    for lvl in broken:                                          # any previously broken swing level counts
        if (s > 0 and ext <= lvl + tol and lvl - tol <= close) or (s < 0 and ext >= lvl - tol and lvl + tol >= close):
            touched.append(broken_name)
            break
    far = (w.High.values[:ext_idx + 1].max() if s > 0 else w.Low.values[:ext_idx + 1].min())
    depth = (far - ext) if s > 0 else (ext - far)
    _rule(rules, "Pullback to a level", bool(touched), ("touched " + " + ".join(touched)) if touched else "no touch of VWAP / EMA20 / broken level in the last hour")
    _rule(rules, "Pullback depth", depth >= cfg.min_pullback_atr * atr, f"retraced {depth:,.0f} pts = {depth / atr:.1f} ATR (min {cfg.min_pullback_atr})")
    intact = (ext > last_sl) if s > 0 else (ext < last_sh)
    _rule(rules, "Structure intact", intact, f"pullback extreme {ext:,.0f} {'above' if s > 0 else 'below'} last 15m swing {'low' if s > 0 else 'high'} {(last_sl if s > 0 else last_sh):,.0f}")
    _rule(rules, "Stabilised", ext_idx < len(w) - 1, "extreme was made before the signal candle" if ext_idx < len(w) - 1 else "signal candle itself made a new extreme")

    # momentum confirmation on the completed signal candle
    prev = f.iloc[i - 1] if i > 0 else None
    if s > 0:
        mom = prev is not None and r.Close > r.Open and r.Close > prev.High
        _rule(rules, "Momentum candle", mom, "bullish 5m candle closed above the previous high" if mom else "no bullish close above the previous candle's high")
    else:
        mom = prev is not None and r.Close < r.Open and r.Close < prev.Low
        _rule(rules, "Momentum candle", mom, "bearish 5m candle closed below the previous low" if mom else "no bearish close below the previous candle's low")
    vol_ok = None
    if cfg.use_volume and F.volume_reliable and pd.notna(r.rel_vol):
        vol_ok = r.rel_vol >= cfg.min_rel_volume
        _rule(rules, "Volume", vol_ok, f"relative volume {r.rel_vol:.2f}x (min {cfg.min_rel_volume})")
    else:
        sig.notes.append("Volume rule skipped: index volume is not reliable." if not F.volume_reliable else "Volume rule disabled.")
    ext_dist = abs(close - ext)
    _rule(rules, "Not extended", ext_dist <= cfg.max_extension_atr * atr and abs(close - r.ema20_5) <= cfg.max_ema_dist_atr * atr,
          f"{ext_dist / atr:.1f} ATR from pullback extreme, {abs(close - r.ema20_5) / atr:.1f} ATR from EMA20 (limits {cfg.max_extension_atr}/{cfg.max_ema_dist_atr})")

    sig.passed = [f"{n}: {d}" for n, ok, d in rules if ok]
    sig.failed = [f"{n}: {d}" for n, ok, d in rules if not ok]
    sig.pullback_level = " + ".join(touched)
    sig.pullback_extreme = ext
    sig.invalidation = ext - s * cfg.stop_buffer_atr * atr
    sig.risk_points = abs(close - sig.invalidation)
    if not sig.failed:
        sig.side = side
        score = 60
        if vol_ok:
            score += 10
        if len(touched) >= 2:
            score += 10
        if abs(r.trend_strength) >= 1.0:
            score += 10
        lvl = r.pdh if s > 0 else r.pdl
        if pd.notna(lvl) and (s * (lvl - close) >= 1.5 * atr or s * (lvl - close) < 0):
            score += 10                                          # room to the previous-day level, or it is already cleared
        sig.score = min(score, 100)
        sig.confirmation = f"Completed 5m candle ending {ts_end:%H:%M} closed at {close:,.0f} {'above the previous high' if s > 0 else 'below the previous low'} after a pullback to {sig.pullback_level}."
    else:
        sig.score = int(round(60 * len(sig.passed) / max(len(rules), 1)))
        sig.notes.append("Score shown is setup readiness (share of rules met), not a signal.")
    return sig


def generate_signals(F: Features, start_idx: int = 0, end_idx: int | None = None) -> list[Signal]:
    """All actionable signals in a range, with duplicate prevention: one signal per pullback, a cooldown per side, a daily cap."""
    cfg = F.cfg
    out, last_i, last_ext, per_day = [], {}, {}, {}
    end_idx = len(F.f) if end_idx is None else end_idx
    for i in range(start_idx, end_idx):
        sg = evaluate(F, i)
        if sg.side == "NO TRADE":
            continue
        day = F.f.index[i].date()
        if per_day.get(day, 0) >= cfg.max_signals_per_day:
            continue
        if sg.side in last_i and (i - last_i[sg.side] < cfg.cooldown_bars or abs(last_ext[sg.side] - sg.pullback_extreme) < 1e-9):
            continue
        last_i[sg.side], last_ext[sg.side] = i, sg.pullback_extreme
        per_day[day] = per_day.get(day, 0) + 1
        out.append(sg)
    return out


def analyse_latest(raw: pd.DataFrame, cfg: StrategyConfig | None = None, now: dt.datetime | None = None, market_open: bool | None = None):
    """One call for the live page: clean -> validate -> features -> evaluate the last completed candle.
    Returns (signal or None, DataCheck, Features or None). The signal is None when the data checks fail."""
    cfg = cfg or StrategyConfig()
    now = now or dt.datetime.now(IST)
    d = clean_candles(raw, cfg, now)
    chk = validate_candles(d, cfg, now, market_open)
    if not chk.ok:
        return None, chk, None
    F = build_features(d, cfg, chk.volume_reliable)
    return evaluate(F, len(F.f) - 1), chk, F


def support_resistance(F: Features, k: int = 4) -> dict:
    """Levels for the chart: recent confirmed 15m swing highs (resistance) / lows (support) plus previous-day high / low."""
    sw = F.sw
    res = {"resistance": [float(x) for x in sw[sw.type == "H"].price.values[-k:]], "support": [float(x) for x in sw[sw.type == "L"].price.values[-k:]]}
    if len(F.f):
        last = F.f.iloc[-1]
        res["pdh"], res["pdl"] = (None if pd.isna(last.pdh) else float(last.pdh)), (None if pd.isna(last.pdl) else float(last.pdl))
    return res
