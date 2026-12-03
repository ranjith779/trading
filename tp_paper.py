"""tp_paper.py - persistent PAPER trading for the Trend-Pullback-Momentum strategy (CSV in ./data, no real orders are ever placed).

Honesty about fills
  * An entry is filled at the chain's quoted ASK plus the slippage setting. An exit is filled at the quoted BID minus slippage ONLY when the
    exit happened on the latest completed candle and a live quote is available. Otherwise the exit premium is MODELLED (Black-Scholes at the
    entry IV) and the row is labelled "MODELLED": it is not an executable market price.
  * Exits are decided by the same walker as the backtest (tp_exits.walk_trade): underlying invalidation, target, break-even / trailing stop,
    time exit and session-end exit.
"""
from __future__ import annotations

import datetime as dt
import json
import os

import numpy as np
import pandas as pd

import options_lab as L
from tp_exits import ExitPolicy, walk_trade
from tp_risk import CostModel, apply_slippage, round_trip_costs

PAPER_FILE = os.path.join("data", "tp_paper.csv")
CHART_DIR = os.path.join("data", "tp_charts")
COLS = ["ID", "Mode", "Index", "Side", "SignalTime", "EntryTime", "UnderEntry", "Invalidation", "UnderTarget", "Expiry", "Strike", "Kind", "DTE", "EntryIV",
        "Lot", "Lots", "EntryPrem", "EntrySource", "StopPrem", "TargetPrem", "EstRisk", "Status", "MarkPrem", "MarkSource", "ExitTime", "UnderExit",
        "ExitPrem", "ExitSource", "ExitReason", "R", "Gross", "Costs", "Net", "Score", "Compliance", "Rules", "ChartRef"]
NUM = {"UnderEntry", "Invalidation", "UnderTarget", "Strike", "DTE", "EntryIV", "Lot", "Lots", "EntryPrem", "StopPrem", "TargetPrem", "EstRisk", "MarkPrem",
       "UnderExit", "ExitPrem", "R", "Gross", "Costs", "Net", "Score"}


def load(path: str = PAPER_FILE) -> pd.DataFrame:
    d = pd.DataFrame(columns=COLS)
    if os.path.exists(path):
        try:
            d = pd.read_csv(path)
        except Exception:
            d = pd.DataFrame(columns=COLS)
    for c in COLS:
        if c not in d:
            d[c] = np.nan
    d = d[COLS].copy()
    for c in COLS:
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in NUM else d[c].astype(object).where(d[c].notna(), None)
    return d


def _norm(df: pd.DataFrame) -> pd.DataFrame:
    """Force the ledger dtypes (numbers as float, everything else as object) so assigning text into an empty column never fails."""
    d = df.copy()
    for c in COLS:
        if c not in d:
            d[c] = np.nan
        d[c] = pd.to_numeric(d[c], errors="coerce") if c in NUM else d[c].astype(object).where(d[c].notna(), None)
    return d[COLS]


def save(df: pd.DataFrame, path: str = PAPER_FILE) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    df.to_csv(path, index=False)


def _next_id(df: pd.DataFrame) -> str:
    n = 1 + max([int(str(x).split("-")[-1]) for x in df.ID.dropna() if str(x).split("-")[-1].isdigit()] or [0])
    return f"TP-{n:04d}"


def open_trade(df: pd.DataFrame, index: str, sig, pick: dict, plan, sizing, entry_time: dt.datetime, spot: float, cm: CostModel,
               compliance: str, chart_ref: str = "", rr: float = 2.0) -> tuple[pd.DataFrame, str]:
    """Record a new paper position from an actionable signal, a selected contract, its premium plan and the sizing result."""
    if not sizing.ok or sizing.lots <= 0:
        raise ValueError("Sizing did not approve any lots: refusing to open a paper trade.")
    buy_fill, _ = apply_slippage(pick["BuyPrice"], 0, cm)
    tid = _next_id(df)
    tgt_under = sig.price + sig.direction * (abs(sig.price - sig.invalidation)) * rr
    row = dict(ID=tid, Mode="PAPER", Index=index, Side=sig.side, SignalTime=str(sig.ts), EntryTime=str(pd.Timestamp(entry_time)), UnderEntry=sig.price,
               Invalidation=sig.invalidation, UnderTarget=tgt_under, Expiry=str(pick["Expiry"]), Strike=pick["Strike"], Kind=pick["Kind"], DTE=pick["DTE"],
               EntryIV=pick["IV"], Lot=int(pick["Lot"]), Lots=int(sizing.lots), EntryPrem=buy_fill,
               EntrySource=f"{pick['QuoteType']} ask + {cm.slippage_pts:g} slippage (paper fill)", StopPrem=plan.stop if plan else None,
               TargetPrem=plan.target if plan else None, EstRisk=sizing.est_loss, Status="OPEN", Score=sig.score, Compliance=compliance,
               Rules=json.dumps(dict(passed=sig.passed, notes=sig.notes)), ChartRef=chart_ref)
    new = _norm(pd.DataFrame([row]).reindex(columns=COLS))
    out = pd.concat([_norm(df), new], ignore_index=True) if len(df) else new
    return _norm(out), tid


def model_premium(row, under: float, at: pd.Timestamp) -> float | None:
    """Black-Scholes premium of an open position's contract at underlying `under` and time `at` (entry IV held constant)."""
    try:
        exp = pd.Timestamp(row["Expiry"]).to_pydatetime().replace(hour=15, minute=30)
        days = max((exp - pd.Timestamp(at).to_pydatetime()).total_seconds() / 86400, 0.1)
        return float(L.price(under, float(row["Strike"]), days / 365, float(row["EntryIV"]) / 100, row["Kind"]))
    except Exception:
        return None


def update_open(df: pd.DataFrame, index: str, f: pd.DataFrame, now: dt.datetime, quote_for, pol: ExitPolicy | None = None,
                cm: CostModel | None = None, fresh_minutes: float = 6.0) -> tuple[pd.DataFrame, list]:
    """Re-evaluate every OPEN trade on `index` against the completed candles in `f`.

    quote_for(row) -> (bid, ask) from the live chain for that contract, or (None, None). Returns (updated df, event messages).
    """
    pol, cm = pol or ExitPolicy(), cm or CostModel()
    df, events = _norm(df), []
    now_ts = pd.Timestamp(now).tz_localize(None) if pd.Timestamp(now).tzinfo else pd.Timestamp(now)
    for ix in df.index[(df.Status == "OPEN") & (df.Index == index)]:
        row = df.loc[ix]
        side = 1 if row.Side == "CE BUY" else -1
        entry_idx = int(f.index.searchsorted(pd.Timestamp(row.SignalTime)))
        w = walk_trade(f, entry_idx, side, float(row.Invalidation), pol)
        bid, _ask = quote_for(row)
        units = int(row.Lots) * int(row.Lot)
        if w["status"] == "PENDING":
            events.append(f"{row.ID}: waiting for the entry candle to complete.")
            continue
        df.loc[ix, "UnderEntry"] = w["entry_px"]
        closed, reason, under_exit, exit_ts, src = False, "", None, None, ""
        if w["status"] == "CLOSED" and w.get("bars", 0) > 0:
            closed, reason, under_exit, exit_ts = True, w["reason"], w["exit_px"], w["exit_ts"]
            fresh = (now_ts - exit_ts).total_seconds() / 60 <= fresh_minutes
            if bid and fresh:
                px, src = max(bid - cm.slippage_pts, 0.0), "chain bid - slippage (paper fill)"
            else:
                m = model_premium(row, under_exit, exit_ts)
                px, src = (None, "") if m is None else (max(m - cm.slippage_pts, 0.0), "MODELLED (not an executable price)")
        elif w["status"] == "CLOSED":
            closed, reason, under_exit, exit_ts = True, w["reason"], w["exit_px"], w["exit_ts"]
            px, src = None, ""
        else:
            under_now = w["mark_px"]
            if bid and pd.notna(row.StopPrem) and bid <= float(row.StopPrem) and pol.use_premium_stop:
                closed, reason, under_exit, exit_ts = True, "Premium stop hit (live quote)", under_now, now_ts
                px, src = max(bid - cm.slippage_pts, 0.0), "chain bid - slippage (paper fill)"
            else:
                if bid:
                    mark, msrc = bid, "chain bid"
                else:
                    mark, msrc = model_premium(row, under_now, f.end.iloc[-1]), "MODELLED"
                df.loc[ix, "MarkPrem"], df.loc[ix, "MarkSource"] = mark, msrc
                df.loc[ix, "R"] = w["r"]
                continue
        if not closed:
            continue
        if px is None:
            events.append(f"{row.ID}: exit triggered ({reason}) but no premium could be priced: left open, check manually.")
            continue
        entry_fill = float(row.EntryPrem)
        costs = round_trip_costs(entry_fill, px, units, cm)["total"]
        net = (px - entry_fill) * units - costs
        gross = (px + cm.slippage_pts - (entry_fill - cm.slippage_pts)) * units
        df.loc[ix, ["Status", "ExitTime", "UnderExit", "ExitPrem", "ExitSource", "ExitReason", "R", "Gross", "Costs", "Net"]] = [
            "CLOSED", str(exit_ts), under_exit, px, src, reason, w["r"], gross, gross - net, net]
        events.append(f"{row.ID} closed: {reason}. Net ₹{net:,.0f} ({src}).")
    return df, events


def close_manual(df: pd.DataFrame, tid: str, exit_prem_quote: float, under_px: float, now: dt.datetime, cm: CostModel | None = None) -> pd.DataFrame:
    """Close a paper trade by hand at a premium you type (recorded as MANUAL, quote - slippage)."""
    cm = cm or CostModel()
    df = _norm(df)
    ix = df.index[df.ID == tid]
    if len(ix) == 0 or df.loc[ix[0], "Status"] != "OPEN":
        return df
    ix = ix[0]
    row = df.loc[ix]
    units = int(row.Lots) * int(row.Lot)
    px = max(exit_prem_quote - cm.slippage_pts, 0.0)
    costs = round_trip_costs(float(row.EntryPrem), px, units, cm)["total"]
    net = (px - float(row.EntryPrem)) * units - costs
    gross = (exit_prem_quote - (float(row.EntryPrem) - cm.slippage_pts)) * units
    side = 1 if row.Side == "CE BUY" else -1
    risk = abs(float(row.UnderEntry) - float(row.Invalidation))
    df.loc[ix, ["Status", "ExitTime", "UnderExit", "ExitPrem", "ExitSource", "ExitReason", "R", "Gross", "Costs", "Net"]] = [
        "CLOSED", str(pd.Timestamp(now)), under_px, px, "manual entry minus slippage", "Closed manually", (under_px - float(row.UnderEntry)) * side / risk if risk else 0.0,
        gross, gross - net, net]
    return df


def unrealised(df: pd.DataFrame, cm: CostModel | None = None) -> pd.DataFrame:
    """Open positions with an estimated unrealised P&L (mark minus entry fill, before exit charges)."""
    cm = cm or CostModel()
    o = df[df.Status == "OPEN"].copy()
    if o.empty:
        return o
    o["Unrealised"] = (o.MarkPrem - cm.slippage_pts - o.EntryPrem) * o.Lots * o.Lot
    return o


def save_chart_html(fig, tid: str) -> str:
    """Save the entry chart as a standalone HTML file (the 'screenshot' reference). Returns the path or ''."""
    try:
        os.makedirs(CHART_DIR, exist_ok=True)
        p = os.path.join(CHART_DIR, f"{tid}.html")
        fig.write_html(p, include_plotlyjs="cdn")
        return p
    except Exception:
        return ""
