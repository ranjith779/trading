"""tp_exits.py - exit policy and the bar-by-bar trade walker used by BOTH the backtest and the paper-trading monitor.

The walker only ever looks at a bar when that bar is complete, and any stop / trail level that changes after a bar closes only
applies from the NEXT bar. If a stop and a target could both have been hit inside one candle, the stop is assumed to be hit first
(conservative). A gap through the stop fills at the open (worse than the stop), a gap through the target does not get extra credit.
"""
from __future__ import annotations

import datetime as dt
from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class ExitPolicy:
    rr_target: float = 2.0                   # profit target = this many multiples of the initial underlying risk
    use_target: bool = True
    trail_start_r: float = 1.0               # once the trade has moved this many R in favour, move the stop to break-even
    use_trailing: bool = True
    trail_atr_mult: float = 1.5              # after trail_start_r, trail the stop this many 5m ATRs behind the best price
    max_hold_bars: int = 24                  # time exit (24 x 5m = 2 hours); 0 disables
    session_exit: dt.time = dt.time(15, 15)  # flat before the close, no overnight holding
    use_premium_stop: bool = True            # also exit when the option premium reaches the planned stop (needs a premium feed)


def walk_trade(f: pd.DataFrame, entry_idx: int, side: int, invalidation: float, pol: ExitPolicy | None = None,
               session_exit: dt.time | None = None) -> dict:
    """Walk a trade forward over the completed 5m candles in `f` (columns Open, High, Low, Close, atr5, end; index = candle start).

    side: +1 long underlying exposure (CE), -1 short exposure (PE). Entry fills at the OPEN of candle `entry_idx`
    (the candle after the signal candle). Returns a dict with status 'CLOSED' or 'OPEN' (still running at the last bar) or 'PENDING'
    (entry candle not available yet).
    """
    pol = pol or ExitPolicy()
    sess = session_exit or pol.session_exit
    n = len(f)
    if entry_idx >= n:
        return dict(status="PENDING")
    s = 1 if side > 0 else -1
    o, h, l, c = f.Open.values, f.High.values, f.Low.values, f.Close.values
    atr = f.atr5.values
    ends = f.end.values
    entry = float(o[entry_idx])
    risk = (entry - invalidation) * s
    if not np.isfinite(risk) or risk <= 0:
        return dict(status="CLOSED", entry_idx=entry_idx, entry_px=entry, exit_idx=entry_idx, exit_px=entry, exit_ts=pd.Timestamp(ends[entry_idx]),
                    reason="Price already beyond invalidation at the entry candle's open: no trade", bars=0, risk_pts=float(risk), pts=0.0, r=0.0, mfe=0.0, mae=0.0)
    stop = float(invalidation)
    moved = False                            # stop has been moved to break-even / trailed
    target = entry + s * pol.rr_target * risk if pol.use_target else None
    best = entry                             # best price in our favour (close-based extreme for trailing, from completed bars only)
    mfe = mae = 0.0
    day = pd.Timestamp(f.index[entry_idx]).date()
    for j in range(entry_idx, n):
        bars = j - entry_idx + 1
        mfe = max(mfe, (h[j] - entry) * s if s > 0 else (entry - l[j]))
        mae = min(mae, (l[j] - entry) * s if s > 0 else (entry - h[j]))
        # 1. stop first (conservative); gap through the stop fills at the open
        hit_stop = (l[j] <= stop) if s > 0 else (h[j] >= stop)
        if hit_stop:
            px = min(stop, o[j]) if s > 0 else max(stop, o[j])
            return _closed(f, entry_idx, entry, j, px, s, risk, "Trailing / break-even stop hit" if moved else "Underlying invalidation hit", bars, mfe, mae)
        # 2. target
        if target is not None and ((h[j] >= target) if s > 0 else (l[j] <= target)):
            return _closed(f, entry_idx, entry, j, target, s, risk, f"Profit target ({pol.rr_target:g}R) reached", bars, mfe, mae)
        # 3. time / session exits at this candle's close
        t_end = pd.Timestamp(ends[j])
        last_of_day = (j + 1 >= n) or (pd.Timestamp(f.index[j + 1]).date() != day)
        if t_end.time() >= sess:
            return _closed(f, entry_idx, entry, j, float(c[j]), s, risk, "Session-end exit", bars, mfe, mae)
        if pol.max_hold_bars and bars >= pol.max_hold_bars:
            return _closed(f, entry_idx, entry, j, float(c[j]), s, risk, f"Time exit ({pol.max_hold_bars} bars)", bars, mfe, mae)
        if last_of_day and (j + 1 < n):
            return _closed(f, entry_idx, entry, j, float(c[j]), s, risk, "Session-end exit (no overnight)", bars, mfe, mae)
        # 4. ratchet the stop for the NEXT candle using this completed candle only
        if pol.use_trailing:
            best = max(best, c[j]) if s > 0 else min(best, c[j])
            if (best - entry) * s >= pol.trail_start_r * risk:
                new = entry
                if np.isfinite(atr[j]):
                    new = max(entry, best - pol.trail_atr_mult * atr[j]) if s > 0 else min(entry, best + pol.trail_atr_mult * atr[j])
                if (new - stop) * s > 0:
                    stop, moved = new, True
    j = n - 1
    mark = float(c[j])
    pts = (mark - entry) * s
    return dict(status="OPEN", entry_idx=entry_idx, entry_px=entry, mark_px=mark, bars=n - entry_idx, risk_pts=float(risk), pts=float(pts),
                r=float(pts / risk), mfe=float(mfe), mae=float(mae), stop=float(stop), target=None if target is None else float(target))


def _closed(f, entry_idx, entry, j, px, s, risk, reason, bars, mfe, mae):
    pts = (px - entry) * s
    return dict(status="CLOSED", entry_idx=entry_idx, entry_px=float(entry), exit_idx=j, exit_px=float(px), exit_ts=pd.Timestamp(f.end.values[j]),
                reason=reason, bars=bars, risk_pts=float(risk), pts=float(pts), r=float(pts / risk), mfe=float(mfe), mae=float(mae))
