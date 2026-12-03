"""tp_options.py - option contract selection and premium-risk estimates for the Trend-Pullback-Momentum strategy.

Input is the option-chain DataFrame produced by engine.option_chain() / engine.parse_chain_csv() with columns
Expiry, Strike, CE_/PE_ OI, IV, LTP, vol, bid, ask. Nothing is invented: a contract with a missing quote, IV or liquidity figure is
REJECTED with a reason (it is never filled in with zeros or guesses). All rejected strikes are returned so you can see why.

The premium-risk estimate re-prices the option with Black-Scholes at the underlying's invalidation level, keeping IV constant. That
ignores IV changes, gaps and the bid-ask spread at exit, so treat it as a rough guide, not a guaranteed loss.
"""
from __future__ import annotations

import datetime as dt
import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import options_lab as L


@dataclass
class OptionRules:
    delta_min: float = 0.40
    delta_max: float = 0.70
    delta_target: float = 0.55
    min_dte: int = 5                        # avoid the final days of the contract (fast theta, wild gamma)
    max_dte: int = 45
    allow_expiry_day: bool = False          # expiry-day options are extremely fragile; off by default
    max_spread_pct: float = 3.0             # (ask - bid) / mid, in percent
    min_premium: float = 15.0               # avoid far-OTM lottery tickets
    min_volume: float = 100.0               # contracts traded today
    min_oi: float = 500.0                   # open interest, contracts
    require_quote: bool = True              # bid and ask must both be present
    allow_ltp_without_quote: bool = False   # if True and bid/ask are missing, use LTP (spread unknown, flagged)
    max_quote_age_s: float = 180.0          # chain older than this is stale
    min_iv: float = 5.0                     # IV below this (percent) is treated as a bad quote


def implied_vol(price: float, spot: float, strike: float, t: float, kind: str):
    """Implied volatility (decimal) by bisection, or None if the price is outside the model's range."""
    if price is None or price <= 0 or spot <= 0 or strike <= 0 or t <= 0:
        return None
    lo, hi = 0.01, 3.0
    f = lambda v: float(L.price(spot, strike, t, v, kind)) - price
    if f(lo) > 0 or f(hi) < 0:
        return None
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) < 0 else (lo, mid)
    return (lo + hi) / 2


def parse_expiry(x) -> dt.date | None:
    if isinstance(x, dt.datetime):
        return x.date()
    if isinstance(x, dt.date):
        return x
    for fmt in ("%d-%b-%Y", "%Y-%m-%d", "%d-%m-%Y"):
        try:
            return dt.datetime.strptime(str(x).strip(), fmt).date()
        except Exception:
            pass
    return None


@dataclass
class Selection:
    pick: dict | None
    table: pd.DataFrame                      # every strike considered, with a Reject column ("" = passed)
    warnings: list = field(default_factory=list)
    reasons: list = field(default_factory=list)


def select_contract(chain: pd.DataFrame, spot: float, side: str, expiry, rules: OptionRules | None = None, today: dt.date | None = None,
                    fetched_at: dt.datetime | None = None, now: dt.datetime | None = None, lot: int | None = None) -> Selection:
    """Choose the CE (side 'CE BUY') or PE ('PE BUY') strike that passes every filter and is closest to the target delta."""
    rules = rules or OptionRules()
    warns, reasons = [], []
    empty = pd.DataFrame()
    if chain is None or len(chain) == 0:
        return Selection(None, empty, warns, ["No option-chain data: contract selection disabled."])
    if not (spot and spot > 0):
        return Selection(None, empty, warns, ["Underlying price unavailable: contract selection disabled."])
    kind = "CALL" if side == "CE BUY" else "PUT"
    pre = "CE" if kind == "CALL" else "PE"
    today = today or dt.date.today()
    exp = parse_expiry(expiry)
    if exp is None:
        return Selection(None, empty, warns, ["Expiry not recognised."])
    d = chain.copy()
    if "Expiry" in d and d["Expiry"].notna().any():
        d["_exp"] = d["Expiry"].map(parse_expiry)
        d = d[d["_exp"] == exp]
        if d.empty:
            return Selection(None, empty, warns, [f"Chain has no rows for expiry {exp:%d-%b-%Y}."])
    else:
        warns.append("The chain has no expiry column (uploaded CSV): assuming the expiry you selected.")
    if fetched_at is not None:
        n = now or dt.datetime.now()
        age = (n - fetched_at).total_seconds()
        if age > rules.max_quote_age_s:
            return Selection(None, empty, warns, [f"Option chain is stale ({age:.0f}s old, limit {rules.max_quote_age_s:.0f}s): selection disabled."])
    else:
        warns.append("Chain timestamp unknown (uploaded file): confirm the quotes are current before using them.")
    dte = (exp - today).days
    rows = []
    for _, r in d.iterrows():
        k = float(r["Strike"])
        bid, ask = _f(r.get(f"{pre}_bid")), _f(r.get(f"{pre}_ask"))
        ltp, iv_pct = _f(r.get(f"{pre}_LTP")), _f(r.get(f"{pre}_IV"))
        vol, oi = _f(r.get(f"{pre}_vol")), _f(r.get(f"{pre}_OI"))
        why = []
        if dte < 0:
            why.append("expired")
        elif dte == 0 and not rules.allow_expiry_day:
            why.append("expiry day (disabled)")
        elif dte < rules.min_dte and dte > 0:
            why.append(f"only {dte} days to expiry (min {rules.min_dte})")
        if dte > rules.max_dte:
            why.append(f"{dte} days to expiry (max {rules.max_dte})")
        has_quote = bid is not None and ask is not None and bid > 0 and ask > 0
        if has_quote and ask < bid:
            why.append("crossed quote (ask < bid)")
            has_quote = False
        mid = (bid + ask) / 2 if has_quote else None
        spread_pct = (ask - bid) / mid * 100 if has_quote else None
        if not has_quote:
            if rules.require_quote and not rules.allow_ltp_without_quote:
                why.append("no bid/ask quote")
            elif ltp is None or ltp <= 0:
                why.append("no price")
        elif spread_pct > rules.max_spread_pct:
            why.append(f"spread {spread_pct:.1f}% (max {rules.max_spread_pct:g}%)")
        buy_px = ask if has_quote else (ltp if (ltp and ltp > 0) else None)
        if buy_px is not None and buy_px < rules.min_premium:
            why.append(f"premium ₹{buy_px:.1f} below ₹{rules.min_premium:g}")
        if vol is None or vol < rules.min_volume:
            why.append("volume missing" if vol is None else f"volume {vol:,.0f} < {rules.min_volume:,.0f}")
        if oi is None or oi < rules.min_oi:
            why.append("OI missing" if oi is None else f"OI {oi:,.0f} < {rules.min_oi:,.0f}")
        t = max(dte, 0.25) / 365
        iv = iv_pct / 100 if (iv_pct is not None and iv_pct >= rules.min_iv) else None
        if iv is None and buy_px:
            iv = implied_vol(mid if mid else buy_px, spot, k, t, kind)
            iv_src = "solved from premium"
        else:
            iv_src = "chain"
        delta = theta = None
        if iv is None:
            why.append("IV unavailable")
        else:
            g = L.greeks(spot, k, t, iv, kind)
            delta, theta = g["delta"], g["theta"]
            if not (rules.delta_min <= abs(delta) <= rules.delta_max):
                why.append(f"|delta| {abs(delta):.2f} outside {rules.delta_min:g}-{rules.delta_max:g}")
        rows.append(dict(Strike=k, Type=pre, Expiry=exp, DTE=dte, Bid=bid, Ask=ask, LTP=ltp, BuyPrice=buy_px, SpreadPct=spread_pct,
                         IV=None if iv is None else iv * 100, IVSource=iv_src, Delta=delta, Theta=theta, Volume=vol, OI=oi,
                         QuoteType="bid/ask" if has_quote else "LTP only", Reject="; ".join(why)))
    tab = pd.DataFrame(rows).sort_values("Strike").reset_index(drop=True)
    ok = tab[tab.Reject == ""].copy()
    if ok.empty:
        near = tab.iloc[(tab.Strike - spot).abs().argsort()[:1]]
        reasons.append("No contract passed every filter. Nearest-to-spot strike was rejected for: " + (near.Reject.iloc[0] or "n/a") + ".")
        return Selection(None, tab, warns, reasons)
    ok["_dist"] = (ok.Delta.abs() - rules.delta_target).abs()
    ok["_sp"] = ok.SpreadPct.fillna(99)
    best = ok.sort_values(["_dist", "_sp"]).iloc[0]
    pick = {k: (None if (isinstance(v, float) and math.isnan(v)) else v) for k, v in best.drop(["_dist", "_sp", "Reject"]).to_dict().items()}
    pick["Kind"], pick["Side"], pick["Lot"] = kind, side, lot
    if pick["QuoteType"] == "LTP only":
        warns.append("Using LTP because bid/ask are missing: the real spread is unknown, so the fill may be worse.")
    if pick.get("IVSource") != "chain":
        warns.append("IV was solved from the premium because the chain IV was missing.")
    reasons.append(f"Selected {pre} {pick['Strike']:,.0f}: |delta| {abs(pick['Delta']):.2f} (target {rules.delta_target:g}), premium ₹{pick['BuyPrice']:.2f}, "
                   + (f"spread {pick['SpreadPct']:.1f}%" if pick["SpreadPct"] is not None else "spread unknown") + f", {int(pick['Volume']):,} contracts traded.")
    return Selection(pick, tab, warns, reasons)


def _f(x):
    try:
        v = float(x)
        return None if math.isnan(v) else v
    except Exception:
        return None


# ───────────────────────────── premium risk estimate ─────────────────────────────
def est_premium_at(under_px: float, pick: dict, spot_now: float, hours_elapsed: float = 0.5) -> float | None:
    """Black-Scholes premium if the underlying were at `under_px`, same IV, `hours_elapsed` later. None when inputs are missing."""
    try:
        iv = pick["IV"] / 100
        t = max(pick["DTE"] - hours_elapsed / 24, 0.1) / 365
        return float(L.price(under_px, pick["Strike"], t, iv, pick["Kind"]))
    except Exception:
        return None


@dataclass
class PremiumPlan:
    entry: float                  # quoted ask
    stop: float                   # estimated premium at the underlying invalidation level
    target: float                 # estimated premium at the underlying target level
    stop_loss_pct: float
    note: str


def premium_plan(pick: dict, sig_price: float, invalidation: float, rr: float, side: int, hours: float = 0.5) -> PremiumPlan | None:
    """Translate the underlying invalidation / target into estimated option-premium levels (Black-Scholes, constant IV)."""
    entry = pick.get("BuyPrice")
    if not entry:
        return None
    risk_pts = abs(sig_price - invalidation)
    tgt_px = sig_price + side * rr * risk_pts
    stop = est_premium_at(invalidation, pick, sig_price, hours)
    tgt = est_premium_at(tgt_px, pick, sig_price, hours)
    if stop is None or tgt is None:
        return None
    stop = min(stop, entry * 0.995)                 # the stop can never sit above the entry
    return PremiumPlan(entry=entry, stop=max(stop, 0.05), target=tgt, stop_loss_pct=(1 - max(stop, 0.05) / entry) * 100,
                       note="Estimated with Black-Scholes at constant IV. It ignores IV changes, gaps and the exit spread: the real fill can be worse.")
