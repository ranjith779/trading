"""tp_risk.py - trading costs, position sizing and risk limits for the Trend-Pullback-Momentum option-buying strategy.

Everything here is plain Python (no Streamlit, no network) so it can be unit-tested.

Important honesty rules
  * "Estimated risk" is NOT a guaranteed maximum loss. Gaps, slippage, a wide spread or a halted feed can make a real loss bigger
    than the planned stop. The only hard cap on an option BUYER's loss is the premium paid.
  * Cost defaults are public rates as understood when this was written (STT on option premium sold 0.15% from 1 Apr 2026).
    Rates change - compare with your broker's contract note and edit CostModel if they differ.
  * Live order execution is NOT part of this app. The kill switch below disables signal generation and paper entries.
"""
from __future__ import annotations

import datetime as dt
import math
import os
from dataclasses import dataclass, field

KILL_FILE = os.path.join("data", "KILL_SWITCH")        # create this file (any content) to disable new entries
KILL_ENV = "TP_KILL_SWITCH"                             # or set this environment variable to 1


def kill_switch_on(ui_flag: bool = False) -> bool:
    """True if the emergency switch is on via the UI flag, the environment variable or the KILL_SWITCH file."""
    return bool(ui_flag) or os.environ.get(KILL_ENV, "").strip() in ("1", "true", "TRUE", "yes") or os.path.exists(KILL_FILE)


# ───────────────────────────── costs ─────────────────────────────
@dataclass
class CostModel:
    brokerage_per_order: float = 20.0       # flat rupees per executed order (capped at brokerage_pct of turnover)
    brokerage_pct_cap: float = 0.03         # % of turnover; the lower of the two applies (typical discount broker)
    stt_sell_pct: float = 0.15              # % of premium on the SELL leg (options), from 1 Apr 2026
    exch_txn_pct: float = 0.03503           # % of premium turnover, both legs (NSE options)
    sebi_pct: float = 0.0001                # % of turnover
    stamp_buy_pct: float = 0.003            # % of premium on the BUY leg
    gst_pct: float = 18.0                   # on brokerage + exchange charges + SEBI fee
    slippage_pts: float = 1.0               # premium points lost per side versus the quoted price


def _brokerage(turnover: float, cm: CostModel) -> float:
    return min(cm.brokerage_per_order, turnover * cm.brokerage_pct_cap / 100) if turnover > 0 else 0.0


def round_trip_costs(buy_px: float, sell_px: float, units: float, cm: CostModel | None = None) -> dict:
    """Charges for buying then selling `units` (= lots x lot size) of an option at the given FILL prices. Slippage is NOT included here."""
    cm = cm or CostModel()
    buy_t, sell_t = max(buy_px, 0) * units, max(sell_px, 0) * units
    brk = _brokerage(buy_t, cm) + _brokerage(sell_t, cm)
    stt = sell_t * cm.stt_sell_pct / 100
    exch = (buy_t + sell_t) * cm.exch_txn_pct / 100
    sebi = (buy_t + sell_t) * cm.sebi_pct / 100
    stamp = buy_t * cm.stamp_buy_pct / 100
    gst = (brk + exch + sebi) * cm.gst_pct / 100
    total = brk + stt + exch + sebi + stamp + gst
    return dict(brokerage=brk, stt=stt, exchange=exch, sebi=sebi, stamp=stamp, gst=gst, total=total)


def apply_slippage(quote_buy: float, quote_sell: float, cm: CostModel | None = None) -> tuple[float, float]:
    """(buy fill, sell fill): you buy a little above the quote and sell a little below it. Sell fill never goes below zero."""
    cm = cm or CostModel()
    return quote_buy + cm.slippage_pts, max(quote_sell - cm.slippage_pts, 0.0)


# ───────────────────────────── limits and sizing ─────────────────────────────
@dataclass
class RiskConfig:
    capital: float = 10000.0
    risk_pct: float = 2.0               # % of capital risked per trade
    max_daily_loss: float = 600.0       # rupees; new entries stop once realised losses today reach this
    max_trades_per_day: int = 3
    max_open_risk: float = 400.0        # rupees of estimated risk allowed across all open trades
    max_lots: int = 20
    kill_switch: bool = False


@dataclass
class RiskState:
    """Today's running numbers (rebuild from the paper ledger with state_from_ledger)."""
    day: dt.date | None = None
    realised_pnl: float = 0.0           # net rupees today
    trades_today: int = 0
    open_risk: float = 0.0              # estimated rupees at risk in open trades
    open_positions: int = 0


def can_trade(rc: RiskConfig, st: RiskState) -> tuple[bool, list]:
    """Hard gates checked before every new entry. Returns (allowed, reasons it is blocked)."""
    why = []
    if kill_switch_on(rc.kill_switch):
        why.append("Emergency kill switch is ON: new entries are disabled.")
    loss_today = max(-st.realised_pnl, 0.0)
    if loss_today >= rc.max_daily_loss:
        why.append(f"Daily loss limit reached (lost ₹{loss_today:,.0f}, limit ₹{rc.max_daily_loss:,.0f}). No more entries today.")
    if st.trades_today >= rc.max_trades_per_day:
        why.append(f"Maximum trades per day reached ({st.trades_today}/{rc.max_trades_per_day}).")
    if st.open_positions > 0:
        why.append("A paper position is already open on this strategy: no stacking, no averaging down.")
    return (not why), why


@dataclass
class Sizing:
    ok: bool
    lots: int = 0
    units: int = 0
    risk_budget: float = 0.0            # capital x risk %
    effective_budget: float = 0.0       # after the daily-loss and open-risk caps
    risk_per_lot: float = 0.0           # estimated rupees lost per lot if the planned stop is hit (incl. slippage + charges)
    outlay: float = 0.0                 # premium paid for the chosen lots (this is the true worst case if the option expires worthless)
    est_loss: float = 0.0               # lots x risk_per_lot
    binding: str = ""
    reasons: list = field(default_factory=list)


def size_position(entry_quote: float, stop_quote: float, lot: int, rc: RiskConfig, cm: CostModel | None = None,
                  st: RiskState | None = None) -> Sizing:
    """Lots = floor(effective risk budget / estimated risk per lot), limited by cash and max_lots. Zero lots means the trade is rejected.

    risk per lot = (buy fill - sell fill at the stop) x lot size + round-trip charges
    where buy fill = entry quote + slippage and sell fill = stop quote - slippage.
    """
    cm, st = cm or CostModel(), st or RiskState()
    out = Sizing(False, risk_budget=rc.capital * rc.risk_pct / 100)
    if not (entry_quote and entry_quote > 0) or stop_quote is None or lot <= 0:
        out.reasons.append("Missing or invalid entry premium / stop premium / lot size: cannot size the trade.")
        return out
    if stop_quote >= entry_quote:
        out.reasons.append("Stop premium is not below the entry premium: the trade has no defined risk.")
        return out
    allowed, why = can_trade(rc, st)
    if not allowed:
        out.reasons += why
        return out
    buy_fill, sell_fill = apply_slippage(entry_quote, stop_quote, cm)
    costs = round_trip_costs(buy_fill, sell_fill, lot, cm)["total"]
    out.risk_per_lot = (buy_fill - sell_fill) * lot + costs
    rem_daily = rc.max_daily_loss - max(-st.realised_pnl, 0.0)
    rem_open = rc.max_open_risk - st.open_risk
    caps = {"per-trade risk budget": out.risk_budget, "remaining daily loss allowance": rem_daily, "remaining open-risk allowance": rem_open}
    binding = min(caps, key=caps.get)
    out.effective_budget = max(min(caps.values()), 0.0)
    by_risk = math.floor(out.effective_budget / out.risk_per_lot)
    cost_lot = buy_fill * lot
    by_cash = math.floor(rc.capital / cost_lot) if cost_lot > 0 else 0
    lots = min(by_risk, by_cash, rc.max_lots)
    if lots < by_risk:
        binding = "cash available" if by_cash <= rc.max_lots else "max lots setting"
    out.binding = binding
    if lots <= 0:
        out.reasons.append(f"One lot risks about ₹{out.risk_per_lot:,.0f} (premium ₹{cost_lot:,.0f}); the {binding} is only ₹{out.effective_budget:,.0f} "
                           f"(cash ₹{rc.capital:,.0f}). Zero lots: trade rejected. Never round up to force a trade.")
        return out
    out.ok, out.lots, out.units = True, int(lots), int(lots * lot)
    out.outlay = lots * cost_lot
    out.est_loss = lots * out.risk_per_lot
    out.reasons.append(f"{lots} lot(s): estimated loss at the stop ₹{out.est_loss:,.0f} (limit set by {binding}); premium outlay ₹{out.outlay:,.0f}.")
    out.reasons.append("Estimated, not guaranteed: a gap, a fast move or a wide spread can fill you worse than the stop. The most you can lose is the premium paid.")
    return out


def state_from_ledger(df, today: dt.date | None = None) -> RiskState:
    """Rebuild today's RiskState from the paper-trade ledger (see tp_paper)."""
    import pandas as pd
    today = today or dt.date.today()
    st = RiskState(day=today)
    if df is None or len(df) == 0:
        return st
    ent = pd.to_datetime(df["EntryTime"], errors="coerce").dt.date
    ext = pd.to_datetime(df["ExitTime"], errors="coerce").dt.date
    st.trades_today = int((ent == today).sum())
    closed_today = df[(df["Status"] == "CLOSED") & (ext == today)]
    st.realised_pnl = float(pd.to_numeric(closed_today["Net"], errors="coerce").fillna(0).sum())
    op = df[df["Status"] == "OPEN"]
    st.open_positions = int(len(op))
    st.open_risk = float(pd.to_numeric(op["EstRisk"], errors="coerce").fillna(0).sum())
    return st
