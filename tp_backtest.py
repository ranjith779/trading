"""tp_backtest.py - backtest of the Trend-Pullback-Momentum signals on historical 5-minute index candles.

WHAT THIS IS - AND IS NOT
  * It is an UNDERLYING-SIGNAL backtest: every trade is measured in index points and in R (multiples of the initial risk).
  * Option rupees are MODELLED (Black-Scholes at an assumed IV and expiry distance, plus slippage and charges) because free sources do not
    provide historical option premiums. Treat the rupee columns as an illustration. This is NOT a valid test of option profitability.
  * No look-ahead: the signal on candle i uses data up to the END of candle i; the trade enters at the OPEN of candle i+1. Exits use the
    same walker as paper trading (tp_exits.walk_trade). One position at a time, no averaging down, daily trade cap and daily R-loss cap.
  * Parameters are fixed, not optimised. Trades are split by calendar day into training / validation / test segments so you can see
    whether results hold on unseen days. A good history is never proof of a good future.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np
import pandas as pd

import options_lab as L
import trend_pullback_strategy as S
from tp_exits import ExitPolicy, walk_trade
from tp_risk import CostModel, apply_slippage, round_trip_costs


@dataclass
class BTConfig:
    lot: int = 30
    strike_step: int = 100
    assumed_iv: float = 0.15                 # annual volatility used to MODEL option premiums
    assumed_dte: float = 30.0                # days to expiry used for the modelled option
    target_delta: float = 0.55
    quote_spread_pts: float = 1.0            # half-spread assumed on the modelled quote, in premium points
    max_daily_loss_r: float = 2.0            # stop trading a day after losing this many R
    train_share: float = 0.5
    valid_share: float = 0.25                # the rest is the out-of-sample test


def modelled_strike(spot: float, kind: str, cfg: BTConfig) -> float:
    t = cfg.assumed_dte / 365
    v = cfg.assumed_iv
    nd = NormalDist()
    d1 = nd.inv_cdf(cfg.target_delta if kind == "CALL" else 1 - cfg.target_delta)
    k = spot * math.exp((L.RATE + v * v / 2) * t - d1 * v * math.sqrt(t))
    return round(k / cfg.strike_step) * cfg.strike_step


def model_trade_money(sig_side: str, entry_under: float, exit_under: float, hold_minutes: float, cfg: BTConfig, cm: CostModel) -> dict:
    """Modelled option P&L in rupees for ONE lot (assumed IV, no IV change). Illustrative only."""
    kind = "CALL" if sig_side == "CE BUY" else "PUT"
    k = modelled_strike(entry_under, kind, cfg)
    t0 = cfg.assumed_dte / 365
    t1 = max(cfg.assumed_dte - hold_minutes / 1440, 0.1) / 365
    p0 = float(L.price(entry_under, k, t0, cfg.assumed_iv, kind))
    p1 = float(L.price(exit_under, k, t1, cfg.assumed_iv, kind))
    buy, sell = apply_slippage(p0 + cfg.quote_spread_pts, max(p1 - cfg.quote_spread_pts, 0), cm)
    costs = round_trip_costs(buy, sell, cfg.lot, cm)["total"]
    gross = (p1 - p0) * cfg.lot
    net = (sell - buy) * cfg.lot - costs
    return dict(strike=k, prem_in=p0, prem_out=p1, gross=gross, costs=gross - net, net=net)   # costs = slippage + spread + charges


def assign_segments(days: list, train_share: float, valid_share: float) -> dict:
    days = sorted(days)
    n = len(days)
    a = int(round(n * train_share))
    b = int(round(n * (train_share + valid_share)))
    return {d: ("train" if i < a else "validation" if i < b else "test") for i, d in enumerate(days)}


def run_backtest(d5: pd.DataFrame, scfg: S.StrategyConfig | None = None, pol: ExitPolicy | None = None, bcfg: BTConfig | None = None,
                 cm: CostModel | None = None) -> dict:
    """Backtest on raw 5-minute candles. Returns dict(trades DataFrame, F features, notes, cfgs). Trades may be empty."""
    scfg, pol, bcfg, cm = scfg or S.StrategyConfig(), pol or ExitPolicy(), bcfg or BTConfig(), cm or CostModel()
    d = S.clean_candles(d5, scfg, now=None)
    notes = []
    if len(d) < scfg.min_bars:
        return dict(trades=pd.DataFrame(), F=None, notes=[f"Only {len(d)} candles: need at least {scfg.min_bars}."], bcfg=bcfg, scfg=scfg, pol=pol)
    vol_ok = bool((d.Volume.fillna(0) > 0).mean() >= scfg.volume_reliable_share)
    if not vol_ok:
        notes.append("Index volume is not reliable: VWAP is an equal-weight proxy and the volume rule is skipped.")
    F = S.build_features(d, scfg, vol_ok)
    f = F.f
    signals = S.generate_signals(F)
    rows, free_idx, day_r = [], 0, {}
    for sg in signals:
        i = f.index.get_loc(sg.bar_start)
        if i + 1 >= len(f) or i + 1 < free_idx:              # one position at a time; the next candle must exist
            continue
        day = f.index[i].date()
        if day_r.get(day, 0.0) <= -bcfg.max_daily_loss_r:
            continue
        w = walk_trade(f, i + 1, sg.direction, sg.invalidation, pol)
        if w["status"] != "CLOSED" or w.get("bars", 0) == 0:
            continue
        free_idx = w["exit_idx"] + 1
        day_r[day] = day_r.get(day, 0.0) + w["r"]
        hold_min = w["bars"] * scfg.bar_minutes
        m = model_trade_money(sg.side, w["entry_px"], w["exit_px"], hold_min, bcfg, cm)
        rt = f.iloc[i]
        rows.append(dict(signal_time=sg.ts, entry_time=f.index[i + 1], exit_time=w["exit_ts"], date=day, side=sg.side, score=sg.score,
                         entry_under=w["entry_px"], exit_under=w["exit_px"], invalidation=sg.invalidation, risk_pts=w["risk_pts"],
                         pts=w["pts"], R=w["r"], bars=w["bars"], reason=w["reason"], mfe_pts=w["mfe"], mae_pts=w["mae"],
                         trend_strength=abs(sg.trend_strength) if sg.trend_strength is not None else np.nan, atr15_pct=sg.atr15_pct,
                         model_strike=m["strike"], model_prem_in=m["prem_in"], model_prem_out=m["prem_out"],
                         gross=m["gross"], costs=m["costs"], net=m["net"]))
    tr = pd.DataFrame(rows)
    if tr.empty:
        return dict(trades=tr, F=F, notes=notes + ["No signals produced a completed trade in this data."], bcfg=bcfg, scfg=scfg, pol=pol)
    seg = assign_segments(sorted(set(f.index.date)), bcfg.train_share, bcfg.valid_share)
    tr["segment"] = tr["date"].map(seg)
    med_vol = float(f["atr15_pct"].dropna().median()) if f["atr15_pct"].notna().any() else np.nan
    tr["regime_trend"] = np.where(tr.trend_strength >= 1.0, "Strong trend (>=1 ATR)", "Weak trend (<1 ATR)")
    tr["regime_vol"] = np.where(tr.atr15_pct >= med_vol, "High volatility", "Low volatility")
    return dict(trades=tr, F=F, notes=notes, bcfg=bcfg, scfg=scfg, pol=pol, n_days=len(set(f.index.date)))


# ───────────────────────────── metrics ─────────────────────────────
def _max_dd(x: np.ndarray) -> float:
    if len(x) == 0:
        return 0.0
    c = np.cumsum(x)
    peak = np.maximum.accumulate(np.concatenate([[0.0], c]))[1:]
    return float((c - peak).min())


def _max_streak(loss: np.ndarray) -> int:
    best = cur = 0
    for v in loss:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def metrics(tr: pd.DataFrame, col_r: str = "R", col_money: str = "net", seed: int = 11) -> dict:
    """Performance of a set of trades in R (underlying) and in modelled rupees (1 lot, after modelled charges)."""
    if tr is None or len(tr) == 0:
        return dict(trades=0)
    r, m = tr[col_r].to_numpy(float), tr[col_money].to_numpy(float)
    wins, losses = r > 0, r <= 0
    gp, gl = m[m > 0].sum(), -m[m < 0].sum()
    rp, rl = r[r > 0].sum(), -r[r < 0].sum()
    out = dict(trades=int(len(r)), wins=int(wins.sum()), losses=int(losses.sum()), win_rate=float(wins.mean() * 100),
               avg_win_R=float(r[wins].mean()) if wins.any() else 0.0, avg_loss_R=float(r[losses].mean()) if losses.any() else 0.0,
               expectancy_R=float(r.mean()), total_R=float(r.sum()), profit_factor_R=float(rp / rl) if rl > 0 else float("inf") if rp > 0 else 0.0,
               max_dd_R=_max_dd(r), max_consec_losses=_max_streak(losses),
               gross_money=float(tr["gross"].sum()), net_money=float(m.sum()), costs_money=float(tr["costs"].sum()),
               avg_win_money=float(m[m > 0].mean()) if (m > 0).any() else 0.0, avg_loss_money=float(m[m < 0].mean()) if (m < 0).any() else 0.0,
               profit_factor_money=float(gp / gl) if gl > 0 else float("inf") if gp > 0 else 0.0,
               expectancy_money=float(m.mean()), max_dd_money=_max_dd(m))
    sd = r.std(ddof=1) if len(r) > 1 else 0.0
    out["sqn"] = float(math.sqrt(len(r)) * r.mean() / sd) if sd > 0 else 0.0
    if len(r) >= 5:
        rng = np.random.default_rng(seed)
        boot = rng.choice(r, size=(2000, len(r)), replace=True).mean(axis=1)
        out["exp_R_ci90"] = (float(np.percentile(boot, 5)), float(np.percentile(boot, 95)))
    else:
        out["exp_R_ci90"] = (float("nan"), float("nan"))
    return out


def segment_table(tr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for name, g in [("All", tr)] + [(s, tr[tr.segment == s]) for s in ("train", "validation", "test")]:
        m = metrics(g)
        rows.append(dict(Segment=name, **{k: m.get(k) for k in ("trades", "win_rate", "expectancy_R", "total_R", "profit_factor_R", "max_dd_R", "max_consec_losses", "net_money")}))
    return pd.DataFrame(rows)


def regime_table(tr: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for col in ("regime_trend", "regime_vol", "side"):
        for k, g in tr.groupby(col):
            m = metrics(g)
            rows.append(dict(Group=col.replace("regime_", "").title(), Bucket=k, trades=m["trades"], win_rate=m["win_rate"],
                             expectancy_R=m["expectancy_R"], total_R=m["total_R"], net_money=m["net_money"]))
    return pd.DataFrame(rows)


def verdict(tr: pd.DataFrame) -> list:
    """Plain-language caveats and warnings. Never a promise of profit."""
    out = ["This is an UNDERLYING-signal backtest. Rupee figures use modelled option premiums (assumed IV), so it is not proof that buying options would have made money."]
    if tr is None or len(tr) == 0:
        return out + ["No trades: nothing to evaluate."]
    n = len(tr)
    m = metrics(tr)
    if n < 30:
        out.append(f"Only {n} trades: far too few to conclude anything (aim for 100+ across different market phases).")
    lo, hi = m["exp_R_ci90"]
    if not math.isnan(lo):
        out.append(f"Average result per trade {m['expectancy_R']:+.2f}R, 90% bootstrap range {lo:+.2f}R to {hi:+.2f}R."
                   + (" The range includes zero: the edge is not statistically distinguishable from luck." if lo <= 0 <= hi else ""))
    te = tr[tr.segment == "test"]
    if len(te) >= 5:
        mt = metrics(te)
        out.append(f"Unseen test days: {mt['trades']} trades, {mt['expectancy_R']:+.2f}R per trade, win rate {mt['win_rate']:.0f}%."
                   + (" Worse than the earlier segments: be careful." if mt["expectancy_R"] < m["expectancy_R"] - 0.2 else ""))
    else:
        out.append("The out-of-sample test segment has fewer than 5 trades: it says nothing yet.")
    if m["costs_money"] > 0 and m["gross_money"] > 0 and m["costs_money"] / m["gross_money"] > 0.3:
        out.append("Charges take more than 30% of modelled gross profit: costs are a major hurdle at small size.")
    out.append("Past results do not predict future results. Paper trade for at least a few weeks before risking money.")
    return out


def parse_candle_csv(text_or_bytes) -> pd.DataFrame | None:
    """Parse a 5-minute candle CSV (columns: Datetime/Date/Timestamp, Open, High, Low, Close[, Volume]).
    Timestamps are read as Asia/Kolkata (a timezone offset in the text is converted). Returns None if the file cannot be understood."""
    import io
    try:
        raw = text_or_bytes.decode("utf-8-sig") if isinstance(text_or_bytes, (bytes, bytearray)) else str(text_or_bytes)
        d = pd.read_csv(io.StringIO(raw))
        d.columns = [str(c).strip().title() for c in d.columns]
        tcol = next((c for c in ("Datetime", "Date", "Timestamp", "Time") if c in d.columns), None)
        if tcol is None or not all(c in d.columns for c in ("Open", "High", "Low", "Close")):
            return None
        ts = pd.to_datetime(d[tcol], errors="coerce", utc=False)
        if getattr(ts.dt, "tz", None) is not None:
            ts = ts.dt.tz_convert("Asia/Kolkata").dt.tz_localize(None)
        d = d.assign(_t=ts).dropna(subset=["_t"]).set_index("_t").sort_index()
        if "Volume" not in d.columns:
            d["Volume"] = 0.0
        d = d[["Open", "High", "Low", "Close", "Volume"]].apply(pd.to_numeric, errors="coerce").dropna(subset=["Open", "High", "Low", "Close"])
        d.index.name = None
        return d if len(d) else None
    except Exception:
        return None
