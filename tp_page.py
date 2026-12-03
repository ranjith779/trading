"""tp_page.py - Streamlit page for the Trend + Pullback + Momentum option-buyer strategy (NIFTY / BANKNIFTY).

Educational tool: signals are produced from rules, not predictions. Nothing here places real orders (PAPER TRADING only).
Data: Yahoo Finance 5-minute index candles (free, unofficial, can be delayed) and the NSE option chain (when reachable or uploaded).
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import live_chart as LC
import options_setup as ops
import tp_backtest as BT
import tp_options as TO
import tp_paper as TP
import tp_risk as TR
import trend_pullback_strategy as S
import ui
from tp_exits import ExitPolicy

TICKERS = {"BANKNIFTY": "^NSEBANK", "NIFTY": "^NSEI"}
STEPS = {"BANKNIFTY": 100, "NIFTY": 50}
GREEN, RED, AMBER = "#2da44e", "#e5534b", "#f0883e"


def _stretch_kwargs() -> dict:
    """Full-width kwargs that work on old and new Streamlit (use_container_width is deprecated from 1.50)."""
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
    except Exception:
        return {"use_container_width": True}
    return {"width": "stretch"} if (major, minor) >= (1, 50) else {"use_container_width": True}


_FULL = _stretch_kwargs()


# ───────────────────────────── helpers ─────────────────────────────
def _k(name: str) -> str:
    return f"tp_{name}"


def _num(label, key, default, lo, hi, step):
    """number_input whose arguments all share the type of `default` (Streamlit rejects mixed int/float) and whose value lives in session_state."""
    cast = int if isinstance(default, int) and not isinstance(default, bool) else float
    st.session_state.setdefault(_k(key), cast(default))
    return st.number_input(label, min_value=cast(lo), max_value=cast(hi), step=cast(step), key=_k(key))


def _settings():
    """Collect every setting in one expander. Returns the config objects."""
    with st.expander("⚙️ Settings: strategy, exits, risk, option filters and charges", expanded=False):
        t1, t2, t3, t4, t5 = st.tabs(["Strategy", "Exits", "Risk", "Option filters", "Charges"])
        sc = S.StrategyConfig()
        with t1:
            c = st.columns(3)
            with c[0]:
                sc.min_trend_atr = _num("Min trend strength (15m ATRs)", "min_trend", sc.min_trend_atr, 0.0, 3.0, 0.1)
                sc.max_atr_pct = _num("Max 15m ATR (% of price)", "max_atr", sc.max_atr_pct, 0.1, 3.0, 0.1)
            with c[1]:
                sc.touch_atr = _num("Pullback touch tolerance (5m ATRs)", "touch", sc.touch_atr, 0.05, 2.0, 0.05)
                sc.min_pullback_atr = _num("Min pullback depth (5m ATRs)", "pb_depth", sc.min_pullback_atr, 0.0, 5.0, 0.1)
            with c[2]:
                sc.max_extension_atr = _num("Max extension from pullback (5m ATRs)", "ext", sc.max_extension_atr, 0.5, 6.0, 0.1)
                sc.max_signals_per_day = int(_num("Max signals per day", "sig_day", sc.max_signals_per_day, 1, 10, 1))
            sc.use_volume = st.checkbox("Use the volume rule when volume is reliable (index volume from Yahoo usually is not)", True, key=_k("use_vol"))
        pol = ExitPolicy()
        with t2:
            c = st.columns(3)
            with c[0]:
                pol.rr_target = _num("Profit target (R multiple)", "rr", pol.rr_target, 0.5, 6.0, 0.25)
                pol.trail_start_r = _num("Move stop to break-even after (R)", "trail_r", pol.trail_start_r, 0.25, 4.0, 0.25)
            with c[1]:
                pol.trail_atr_mult = _num("Trail distance (5m ATRs)", "trail_atr", pol.trail_atr_mult, 0.5, 5.0, 0.25)
                pol.max_hold_bars = int(_num("Time exit after (5m bars, 0 = off)", "hold", pol.max_hold_bars, 0, 75, 1))
            with c[2]:
                pol.use_trailing = st.checkbox("Use break-even / trailing stop", True, key=_k("use_trail"))
                pol.use_premium_stop = st.checkbox("Also exit on the premium stop (needs a live quote)", True, key=_k("use_pstop"))
        rc = TR.RiskConfig()
        with t3:
            c = st.columns(3)
            with c[0]:
                rc.capital = float(_num("Option capital (₹)", "cap", float(st.session_state.get("_tp_default_cap", 10000)), 1000.0, 10_000_000.0, 1000.0))
                rc.risk_pct = float(_num("Risk per trade (% of capital)", "risk_pct", rc.risk_pct, 0.25, 10.0, 0.25))
            with c[1]:
                rc.max_daily_loss = float(_num("Max daily loss (₹)", "dloss", rc.max_daily_loss, 100.0, 5_000_000.0, 100.0))
                rc.max_open_risk = float(_num("Max open risk (₹)", "oprisk", rc.max_open_risk, 100.0, 5_000_000.0, 100.0))
            with c[2]:
                rc.max_trades_per_day = int(_num("Max trades per day", "maxtr", rc.max_trades_per_day, 1, 20, 1))
                rc.max_lots = int(_num("Max lots per trade", "maxlots", rc.max_lots, 1, 500, 1))
        orl = TO.OptionRules()
        with t4:
            c = st.columns(4)
            with c[0]:
                orl.delta_min = _num("Min |delta|", "dmin", orl.delta_min, 0.05, 0.95, 0.05)
                orl.delta_max = _num("Max |delta|", "dmax", orl.delta_max, 0.1, 1.0, 0.05)
            with c[1]:
                orl.delta_target = _num("Preferred |delta|", "dtgt", orl.delta_target, 0.1, 0.95, 0.05)
                orl.max_spread_pct = _num("Max bid-ask spread (%)", "spread", orl.max_spread_pct, 0.1, 20.0, 0.1)
            with c[2]:
                orl.min_dte = int(_num("Min days to expiry", "mindte", orl.min_dte, 0, 60, 1))
                orl.max_dte = int(_num("Max days to expiry", "maxdte", orl.max_dte, 1, 90, 1))
            with c[3]:
                orl.min_volume = _num("Min volume (contracts)", "minvol", orl.min_volume, 0.0, 1e9, 50.0)
                orl.min_oi = _num("Min open interest (contracts)", "minoi", orl.min_oi, 0.0, 1e9, 100.0)
            orl.allow_expiry_day = st.checkbox("Allow expiry-day contracts (very risky; off by default)", False, key=_k("expday"))
            orl.allow_ltp_without_quote = st.checkbox("Allow LTP when bid/ask are missing (spread unknown; not recommended)", False, key=_k("ltpok"))
        cm = TR.CostModel()
        with t5:
            c = st.columns(4)
            with c[0]:
                cm.brokerage_per_order = _num("Brokerage per order (₹)", "brk", cm.brokerage_per_order, 0.0, 200.0, 1.0)
                cm.slippage_pts = _num("Slippage per side (premium points)", "slip", cm.slippage_pts, 0.0, 20.0, 0.5)
            with c[1]:
                cm.stt_sell_pct = _num("STT on premium sold (%)", "stt", cm.stt_sell_pct, 0.0, 1.0, 0.01)
                cm.exch_txn_pct = _num("Exchange charge (%)", "exch", cm.exch_txn_pct, 0.0, 1.0, 0.001)
            with c[2]:
                cm.stamp_buy_pct = _num("Stamp duty on buy (%)", "stamp", cm.stamp_buy_pct, 0.0, 1.0, 0.001)
                cm.gst_pct = _num("GST (%)", "gst", cm.gst_pct, 0.0, 30.0, 1.0)
            c[3].caption("Defaults are public rates as understood when this was written (STT on option premium sold 0.15% from 1 Apr 2026). "
                         "Compare with your broker's contract note and edit if different.")
    return sc, pol, rc, orl, cm


def _status_chips(index, chk, now):
    stt, col, det = ui.market_status(now)
    chips = ui.chip("PAPER TRADING ONLY", "amber") + ui.chip(f"Market {stt}", col)
    chips += ui.chip("Data: Yahoo Finance (unofficial, may be delayed)", "grey")
    if chk is not None and chk.last_bar_end is not None:
        lag = "" if chk.lag_min is None else f" · lag {chk.lag_min:.0f} min"
        chips += ui.chip(f"Last completed 5m candle ended {chk.last_bar_end:%d %b %H:%M} IST{lag}", "green" if chk.ok else "red")
    st.markdown(chips, unsafe_allow_html=True)


# ───────────────────────────── charts ─────────────────────────────
def make_chart(F, tf: str, signals=None, active=None, bars: int = 225, title: str = ""):
    """5m or 15m candlestick chart with VWAP, EMA20/EMA50, previous-day levels, swing support/resistance and signal markers."""
    fig = go.Figure()
    if tf == "15m":
        d = F.d15.tail(max(bars // 3, 60))
        fig.add_trace(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="15m", increasing_line_color=GREEN, decreasing_line_color=RED))
        fig.add_scatter(x=d.index, y=d.ema20, name="EMA 20", line=dict(color="#1f6feb", width=1.3))
        fig.add_scatter(x=d.index, y=d.ema50, name="EMA 50", line=dict(color=AMBER, width=1.3))
        sw = F.sw[F.sw.bar_start >= d.index[0]] if len(F.sw) else F.sw
        if len(sw):
            h, l = sw[sw.type == "H"], sw[sw.type == "L"]
            fig.add_scatter(x=h.bar_start, y=h.price, mode="markers", name="Swing high", marker=dict(symbol="triangle-down", color=RED, size=9))
            fig.add_scatter(x=l.bar_start, y=l.price, mode="markers", name="Swing low", marker=dict(symbol="triangle-up", color=GREEN, size=9))
        lo, hi = float(d.Low.min()), float(d.High.max())
    else:
        d = F.f.tail(bars)
        fig.add_trace(go.Candlestick(x=d.index, open=d.Open, high=d.High, low=d.Low, close=d.Close, name="5m", increasing_line_color=GREEN, decreasing_line_color=RED))
        vname = "VWAP (equal-weight proxy)" if not F.volume_reliable else "VWAP"
        fig.add_scatter(x=d.index, y=d.vwap, name=vname, line=dict(color="#8957e5", width=1.4))
        fig.add_scatter(x=d.index, y=d.ema20_15, name="EMA 20 (15m)", line=dict(color="#1f6feb", width=1.2))
        fig.add_scatter(x=d.index, y=d.ema50_15, name="EMA 50 (15m)", line=dict(color=AMBER, width=1.2))
        lo, hi = float(d.Low.min()), float(d.High.max())
        for sg in signals or []:
            if sg.bar_start in d.index:
                up = sg.side == "CE BUY"
                fig.add_scatter(x=[sg.bar_start], y=[sg.price], mode="markers", name=sg.side, showlegend=False,
                                marker=dict(symbol="triangle-up" if up else "triangle-down", color=GREEN if up else RED, size=14, line=dict(width=1, color="white")),
                                hovertext=f"{sg.side} score {sg.score}: {sg.confirmation}")
    sr = S.support_resistance(F)
    pad = (hi - lo) * 0.25
    lv = {"PDH": (sr.get("pdh"), AMBER), "PDL": (sr.get("pdl"), AMBER)}
    for i, p in enumerate(sr["resistance"][-3:]):
        lv[f"Resistance {i + 1}"] = (p, RED)
    for i, p in enumerate(sr["support"][-3:]):
        lv[f"Support {i + 1}"] = (p, GREEN)
    if active is not None and active.invalidation:
        lv["Invalidation"] = (active.invalidation, RED)
    for name, (p, colr) in lv.items():
        if p is not None and lo - pad <= p <= hi + pad:
            fig.add_hline(y=p, line_dash="dot", line_color=colr, line_width=1, opacity=0.7, annotation_text=f"{name} {p:,.0f}", annotation_position="right")
    fig.update_layout(height=520, margin=dict(l=0, r=60, t=30, b=0), xaxis_rangeslider_visible=False, title=title, legend=dict(orientation="h", y=1.04))
    fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"]), dict(bounds=[15.5, 9.25], pattern="hour")])
    return fig


def equity_chart(tr: pd.DataFrame):
    fig = go.Figure()
    fig.add_scatter(x=tr.exit_time, y=tr.R.cumsum(), name="Cumulative R (underlying, no option model)", line=dict(color="#1f6feb"))
    fig.add_scatter(x=tr.exit_time, y=tr.net.cumsum(), name="Cumulative modelled net ₹ (1 lot)", yaxis="y2", line=dict(color=AMBER, dash="dot"))
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), yaxis=dict(title="R"), yaxis2=dict(title="₹ (modelled)", overlaying="y", side="right"),
                      legend=dict(orientation="h", y=1.1))
    return fig


# ───────────────────────────── data access ─────────────────────────────
def _fetch(index: str, period: str):
    return LC.fetch_bars(TICKERS[index], "5m", period)


def _chain(chain_getter, index: str):
    """(df, spot, expiries, is_live) or None."""
    ch = chain_getter(index, index=True)
    if not ch:
        return None
    uploaded = ch is st.session_state.get("chain_upload", {}).get(index)
    return ch[0], ch[1], list(ch[2]), (not uploaded)


def _quote_lookup(chain):
    """Function (ledger row) -> (bid, ask) from the live chain; (None, None) when unavailable or the chain is an upload."""
    if not chain or not chain[3]:
        return lambda row: (None, None)
    df = chain[0]

    def look(row):
        try:
            d = df[(df.Strike == float(row.Strike))]
            if "Expiry" in d and d["Expiry"].notna().any():
                d = d[d["Expiry"].map(TO.parse_expiry) == TO.parse_expiry(row.Expiry)]
            pre = "CE" if row.Kind == "CALL" else "PE"
            r = d.iloc[0]
            b, a = float(r[f"{pre}_bid"]), float(r[f"{pre}_ask"])
            return (b if b > 0 else None), (a if a > 0 else None)
        except Exception:
            return None, None
    return look


# ───────────────────────────── main render ─────────────────────────────
def render(chain_getter, default_capital: float = 10000.0, default_index: str = "BANKNIFTY"):
    st.session_state["_tp_default_cap"] = default_capital
    st.title("🧭 Trend + Pullback + Momentum")
    st.caption("A rule-based option-buying checklist for NIFTY and BANK NIFTY: trade WITH the 15-minute trend, buy the dip to VWAP / EMA20 / a broken level, "
               "and only after a completed 5-minute candle confirms. Educational, not advice. **Paper trading only: this app never places real orders.**")
    c0 = st.columns([1, 1, 1, 2])
    index = c0[0].selectbox("Index", list(TICKERS), index=list(TICKERS).index(default_index), key=_k("index"))
    auto = c0[1].toggle("Auto-refresh 30 s", False, key=_k("auto"), help="Re-reads the candles every 30 seconds while the market is open.")
    kill_ui = c0[2].toggle("🛑 Kill switch", False, key=_k("kill"), help="Disables signal generation and new paper entries. You can also create the file data/KILL_SWITCH or set TP_KILL_SWITCH=1.")
    sc, pol, rc, orl, cm = _settings()
    rc.kill_switch = kill_ui
    if TR.kill_switch_on(kill_ui):
        st.error("🛑 Emergency kill switch is ON. Signal generation and new paper entries are disabled.")
        _paper_tab_only(index, chain_getter, pol, cm, rc)
        return
    def body():
        _body(index, chain_getter, sc, pol, rc, orl, cm)

    if auto and ui.market_status()[0] == "Open":
        st.fragment(run_every=30)(body)()
    else:
        body()


def _paper_tab_only(index, chain_getter, pol, cm, rc):
    st.markdown("### 📝 Paper trades and journal (read-only while the kill switch is on)")
    df = TP.load()
    _journal_tables(df, cm, rc, key="ks")


def _body(index, chain_getter, sc, pol, rc, orl, cm):
    now = dt.datetime.now(S.IST)
    market_open = ui.market_status(now)[0] == "Open"
    with st.spinner("Reading 5-minute candles..."):
        raw = _fetch(index, "10d")
    sig, chk, F = S.analyse_latest(raw, sc, now, market_open)
    ui.health(f"{index} 5-min candles", chk.ok, "; ".join(chk.issues) if chk.issues else f"{chk.bars} candles")
    _status_chips(index, chk, now)
    chain = _chain(chain_getter, index)
    paper = TP.load()
    if F is not None:
        paper, events = TP.update_open(paper, index, F.f, S.naive_ist(now), _quote_lookup(chain), pol, cm)
        if events:
            TP.save(paper)
            for e in events:
                st.info(e)
    t_sig, t_chart, t_bt, t_paper, t_guide = st.tabs(["🎯 Signal & trade plan", "📈 Charts", "🧪 Backtest", "📝 Paper trades & journal", "📖 How to read this"])
    with t_sig:
        _signal_tab(index, sig, chk, F, chain, paper, sc, pol, rc, orl, cm, market_open, now)
    with t_chart:
        _chart_tab(index, F, sig, chk)
    with t_bt:
        _backtest_tab(index, sc, pol, cm)
    with t_paper:
        _journal_tables(paper, cm, rc, key="main")
    with t_guide:
        _guide_tab()


# ───────────────────────────── signal tab ─────────────────────────────
def _signal_tab(index, sig, chk, F, chain, paper, sc, pol, rc, orl, cm, market_open, now):
    if not chk.ok or sig is None:
        st.error("**NO SIGNAL: data checks failed.** The strategy does not guess when the data is missing or stale.")
        for m in chk.issues:
            st.markdown(f"- 🔴 {m}")
        return
    for w in chk.warnings:
        st.caption("⚠️ " + w)
    actionable = sig.side != "NO TRADE" and market_open
    col = "green" if sig.side == "CE BUY" else "red" if sig.side == "PE BUY" else "grey"
    label = {"CE BUY": "POTENTIAL CE BUY", "PE BUY": "POTENTIAL PE BUY", "NO TRADE": "NO TRADE"}[sig.side]
    if sig.side != "NO TRADE" and not market_open:
        label += " (market closed: study only)"
    c = st.columns([2, 1, 1, 1])
    c[0].markdown(f'<div class="hero"><div class="big">{label}</div><div class="sub">Decision candle ended {sig.ts:%a %d %b %H:%M} IST · {index} {sig.price:,.0f}</div></div>',
                  unsafe_allow_html=True)
    c[1].metric("Rule-confluence score", f"{sig.score}/100", help="A HEURISTIC count of satisfied rules. It is NOT a probability of profit.")
    c[2].metric("Invalidation (index)", "-" if sig.invalidation is None else f"{sig.invalidation:,.0f}")
    c[3].metric("Index risk", "-" if sig.risk_points is None else f"{sig.risk_points:,.0f} pts")
    if sig.side == "NO TRADE":
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Why not (rules not met)**")
            for m in sig.failed or ["No setup: nothing to evaluate."]:
                ui.readrow("red", m)
        with c2:
            st.markdown("**Rules currently met**")
            for m in sig.passed:
                ui.readrow("green", m)
        for n in sig.notes:
            st.caption(n)
        _recent_signals(F, sc, pol)
        return
    st.markdown("**Entry confirmation:** " + sig.confirmation)
    c1, c2 = st.columns(2)
    with c1:
        for m in sig.passed:
            ui.readrow("green", m)
    with c2:
        for n in sig.notes:
            st.caption("ℹ️ " + n)
        st.caption("The invalidation level is the pullback extreme plus a small ATR buffer. If the index trades through it, the idea is wrong.")
    st.divider()
    st.markdown("#### Option contract")
    if chain is None:
        st.warning("No option chain available (NSE may be blocking the request). Download the chain CSV from nseindia.com and upload it in the sidebar, "
                   "then come back. Without a chain the contract, premium and position size cannot be shown.")
        return
    df, spot_ch, exps, live = chain
    if not live:
        st.caption("Using the chain you uploaded in the sidebar: confirm it is current.")
    dtes = [(e, (TO.parse_expiry(e) - dt.date.today()).days) for e in exps if TO.parse_expiry(e)]
    pref = next((e for e, d in dtes if orl.min_dte <= d <= orl.max_dte), dtes[0][0] if dtes else None)
    ex = st.selectbox("Expiry", [e for e, _ in dtes], index=[e for e, _ in dtes].index(pref) if pref in [e for e, _ in dtes] else 0, key=_k("expiry"),
                      format_func=lambda e: f"{e}  ({(TO.parse_expiry(e) - dt.date.today()).days} days)")
    lots_file = ops.load_lots()
    lot = int(_num("Lot size (verify with NSE)", f"lot_{index}", int(lots_file.get(index, 30)), 1, 2000, 1))
    st.caption("Lot sizes change. Check the current NSE circular; the default comes from lot_sizes.csv (BANKNIFTY 30, NIFTY 65 from the Jan 2026 series).")
    spot_ref = float(spot_ch) if spot_ch else sig.price
    sel = TO.select_contract(df, spot_ref, sig.side, ex, orl, fetched_at=(dt.datetime.now() if live else None), lot=lot)
    for w in sel.warnings:
        st.caption("⚠️ " + w)
    if sel.pick is None:
        for r in sel.reasons:
            st.error(r)
        if len(sel.table):
            with st.expander("Why every strike was rejected"):
                st.dataframe(sel.table[["Strike", "Bid", "Ask", "LTP", "SpreadPct", "IV", "Delta", "Volume", "OI", "Reject"]], hide_index=True, **_FULL)
        return
    pk = sel.pick
    plan = TO.premium_plan(pk, sig.price, sig.invalidation, pol.rr_target, sig.direction)
    m = st.columns(6)
    m[0].metric("Contract", f"{pk['Type']} {pk['Strike']:,.0f}", f"exp {pk['Expiry']:%d %b}")
    m[1].metric("Buy at (ask)", f"₹{pk['BuyPrice']:.2f}" if pk["QuoteType"] == "bid/ask" else f"₹{pk['BuyPrice']:.2f} (LTP)")
    m[2].metric("Bid-ask spread", "unknown" if pk["SpreadPct"] is None else f"{pk['SpreadPct']:.1f}%")
    m[3].metric("Delta / Theta", f"{pk['Delta']:+.2f} / {pk['Theta']:.1f}/day")
    m[4].metric("IV", f"{pk['IV']:.1f}%")
    m[5].metric("Volume / OI", f"{pk['Volume']:,.0f} / {pk['OI']:,.0f}")
    for r in sel.reasons:
        st.caption(r)
    if plan is None:
        st.error("Could not estimate stop and target premiums: sizing disabled.")
        return
    state = TR.state_from_ledger(paper)
    sizing = TR.size_position(plan.entry, plan.stop, lot, rc, cm, state)
    p = st.columns(4)
    p[0].metric("Est. stop premium", f"₹{plan.stop:.1f}", f"-{plan.stop_loss_pct:.0f}% of premium", delta_color="inverse")
    p[1].metric("Est. target premium", f"₹{plan.target:.1f}")
    p[2].metric("Lots allowed", f"{sizing.lots}")
    p[3].metric("Est. loss at stop", "-" if not sizing.ok else f"₹{sizing.est_loss:,.0f}")
    st.caption(plan.note)
    if plan.stop_loss_pct > 50:
        st.warning(f"The invalidation sits far from the entry: the estimated stop costs {plan.stop_loss_pct:.0f}% of the premium. Gaps can cost more.")
    for r in sizing.reasons:
        (st.success if sizing.ok else st.error)(r)
    r = st.columns(4)
    loss_today = max(-state.realised_pnl, 0)
    r[0].metric("Capital", f"₹{rc.capital:,.0f}")
    r[1].metric("Risk budget / trade", f"₹{sizing.risk_budget:,.0f}")
    r[2].metric("Daily P&L (paper)", f"₹{state.realised_pnl:,.0f}", f"limit ₹{rc.max_daily_loss:,.0f}", delta_color="off")
    r[3].metric("Remaining permitted risk", f"₹{max(min(rc.max_daily_loss - loss_today, rc.max_open_risk - state.open_risk), 0):,.0f}")
    with st.expander("All strikes considered (and why they were rejected)"):
        show = sel.table[["Strike", "QuoteType", "Bid", "Ask", "LTP", "SpreadPct", "IV", "Delta", "Theta", "Volume", "OI", "Reject"]]
        st.dataframe(show, hide_index=True, **_FULL)
    ok, why = TR.can_trade(rc, state)
    if not market_open:
        st.info("The market is closed: paper entries are disabled because the signal is not actionable.")
    for w in why:
        st.warning(w)
    if actionable and sizing.ok and ok:
        if st.button("📝 Enter PAPER trade (no real order)", type="primary", key=_k("enter")):
            fig = make_chart(F, "5m", active=sig, title=f"{index} paper entry {sig.ts:%d %b %H:%M}")
            comp = ("All mandatory rules met; contract passed liquidity/spread filters; sized within the risk budget and daily limits; "
                    "stop and target defined before entry.")
            try:
                new, tid = TP.open_trade(paper, index, sig, pk, plan, sizing, S.naive_ist(), spot_ref, cm, comp, rr=pol.rr_target)
                ref = TP.save_chart_html(fig, tid)
                new.loc[new.ID == tid, "ChartRef"] = ref
                TP.save(new)
                st.success(f"Paper trade {tid} recorded. Switch to the 'Paper trades & journal' tab.")
            except ValueError as e:
                st.error(str(e))
    _recent_signals(F, sc, pol)


def _recent_signals(F, sc, pol):
    """Table of actionable signals over the loaded candles and how each would have exited (study aid, not a track record)."""
    if F is None:
        return
    from tp_exits import walk_trade
    start = max(len(F.f) - 4 * 75, 0)
    sigs = S.generate_signals(F, start_idx=start)
    if not sigs:
        st.caption("No actionable signal in the last four sessions of loaded candles.")
        return
    rows = []
    for sg in sigs[-12:]:
        i = F.f.index.get_loc(sg.bar_start)
        w = walk_trade(F.f, i + 1, sg.direction, sg.invalidation, pol)
        rows.append(dict(Time=sg.ts, Signal=sg.side, Index=round(sg.price), Invalidation=round(sg.invalidation), Score=sg.score,
                         Outcome=w.get("reason", w["status"]) if w["status"] == "CLOSED" else w["status"], R=None if "r" not in w else round(w["r"], 2)))
    with st.expander("Recent signals in the loaded candles (study aid)"):
        st.dataframe(pd.DataFrame(rows), hide_index=True, **_FULL)
        st.caption("These are in-sample illustrations on a few days of data. They are not a performance record.")


# ───────────────────────────── charts tab ─────────────────────────────
def _chart_tab(index, F, sig, chk):
    if F is None:
        st.warning("Charts need valid candle data.")
        return
    tf = st.radio("Timeframe", ["5m", "15m"], horizontal=True, key=_k("tf"))
    sigs = S.generate_signals(F, start_idx=max(len(F.f) - 225, 0))
    active = sig if sig is not None and sig.side != "NO TRADE" else None
    st.plotly_chart(make_chart(F, tf, sigs, active, title=f"{index} {tf} (completed candles only)"), **_FULL, key=_k(f"chart_{tf}"))
    st.caption("Purple = session VWAP (an equal-weight proxy when index volume is unavailable). Blue / orange = EMA 20 / 50 on 15-minute candles. "
               "Dotted lines: previous-day high/low and confirmed 15-minute swing highs/lows (resistance/support). Triangles: signals.")


# ───────────────────────────── backtest tab ─────────────────────────────
def _backtest_tab(index, sc, pol, cm):
    st.markdown("**Underlying-signal backtest.** Entries at the next candle's open, no look-ahead, one position at a time, charges and slippage included. "
               "Rupee results use a MODELLED option (assumed IV) because free sources have no historical option premiums, so this is not proof of option profitability.")
    c = st.columns(4)
    src = c[0].radio("Candles", ["Yahoo last ~60 days", "Upload CSV"], key=_k("bt_src"))
    b = BT.BTConfig(lot=int(st.session_state.get(_k(f"lot_{index}"), ops.load_lots().get(index, 30))), strike_step=STEPS[index])
    b.assumed_iv = c[1].number_input("Assumed IV for the model (%)", 8.0, 40.0, 15.0, 0.5, key=_k("bt_iv")) / 100
    b.assumed_dte = c[2].number_input("Assumed days to expiry", 5, 60, 30, 1, key=_k("bt_dte"))
    b.max_daily_loss_r = c[3].number_input("Stop the day after losing (R)", 1.0, 10.0, 2.0, 0.5, key=_k("bt_dl"))
    data = None
    if src == "Upload CSV":
        up = st.file_uploader("5-minute candles CSV (Datetime, Open, High, Low, Close, Volume)", type=["csv"], key=_k("bt_up"))
        if up is not None:
            data = BT.parse_candle_csv(up.getvalue())
            if data is None:
                st.error("Could not read that file. Needs a Datetime column plus Open, High, Low, Close.")
    if st.button("Run backtest", type="primary", key=_k("bt_run")):
        if src != "Upload CSV":
            with st.spinner("Downloading candles and testing..."):
                data = _fetch(index, "60d")
        if data is None or len(data) == 0:
            st.error("No candle data to test.")
        else:
            with st.spinner("Testing..."):
                st.session_state[_k("bt_res")] = (index, BT.run_backtest(data, sc, pol, b, cm), len(data))
    res = st.session_state.get(_k("bt_res"))
    if not res or res[0] != index:
        st.info("Press Run backtest. Yahoo provides only about 60 days of 5-minute data, so expect few trades; upload a longer history for a fuller test.")
        return
    _, r, nbars = res
    for n in r["notes"]:
        st.caption("⚠️ " + n)
    tr = r["trades"]
    if tr.empty:
        st.warning("No completed trades in this data.")
        return
    m = BT.metrics(tr)
    k = st.columns(6)
    k[0].metric("Trades", m["trades"])
    k[1].metric("Win rate", f"{m['win_rate']:.0f}%")
    k[2].metric("Expectancy", f"{m['expectancy_R']:+.2f} R")
    k[3].metric("Profit factor (R)", "inf" if m["profit_factor_R"] == float("inf") else f"{m['profit_factor_R']:.2f}")
    k[4].metric("Max drawdown", f"{m['max_dd_R']:.1f} R")
    k[5].metric("Longest losing streak", m["max_consec_losses"])
    k = st.columns(5)
    k[0].metric("Avg win / avg loss (R)", f"{m['avg_win_R']:+.2f} / {m['avg_loss_R']:+.2f}")
    k[1].metric("Modelled gross ₹ (1 lot)", f"{m['gross_money']:,.0f}")
    k[2].metric("Charges + slippage ₹", f"{m['costs_money']:,.0f}")
    k[3].metric("Modelled net ₹", f"{m['net_money']:,.0f}")
    k[4].metric("Quality (SQN)", f"{m['sqn']:.2f}", help="Mean R / std of R x sqrt(trades). Needs 100+ trades to mean anything.")
    for line in BT.verdict(tr):
        ui.readrow("amber", line)
    st.plotly_chart(equity_chart(tr), **_FULL, key=_k("bt_eq"))
    st.markdown("**Training / validation / out-of-sample test (split by calendar day, parameters never tuned)**")
    st.dataframe(BT.segment_table(tr).round(2), hide_index=True, **_FULL)
    st.markdown("**By market regime and side**")
    st.dataframe(BT.regime_table(tr).round(2), hide_index=True, **_FULL)
    with st.expander("All trades"):
        st.dataframe(tr.drop(columns=["date"]).round(2), hide_index=True, **_FULL)
        st.download_button("Download trades CSV", tr.to_csv(index=False), "tp_backtest_trades.csv", "text/csv", key=_k("bt_dl_btn"))


# ───────────────────────────── paper / journal ─────────────────────────────
def _journal_tables(paper, cm, rc, key="main"):
    st.markdown(ui.chip("PAPER TRADING: simulated fills, no real orders", "amber"), unsafe_allow_html=True)
    if paper.empty:
        st.info("No paper trades yet. Trades appear here when you press 'Enter PAPER trade' on an actionable signal.")
        return
    op = TP.unrealised(paper, cm)
    if len(op):
        st.markdown("**Open positions**")
        cols = ["ID", "Index", "Side", "Strike", "Expiry", "Lots", "EntryPrem", "StopPrem", "TargetPrem", "MarkPrem", "MarkSource", "Unrealised", "R", "EstRisk"]
        st.dataframe(op[cols].round(2), hide_index=True, **_FULL)
        st.caption("Marks labelled MODELLED are Black-Scholes estimates, not executable prices.")
        with st.expander("Close an open paper trade manually"):
            c = st.columns(4)
            tid = c[0].selectbox("Trade", list(op.ID), key=_k(f"mc_id_{key}"))
            px = c[1].number_input("Exit premium quote (₹)", 0.0, 100000.0, 0.0, 0.5, key=_k(f"mc_px_{key}"))
            und = c[2].number_input("Index level at exit", 0.0, 1_000_000.0, 0.0, 1.0, key=_k(f"mc_u_{key}"))
            if c[3].button("Close at this price", key=_k(f"mc_btn_{key}")) and px > 0 and und > 0:
                TP.save(TP.close_manual(paper, tid, px, und, S.naive_ist(), cm))
                st.rerun()
    cl = paper[paper.Status == "CLOSED"].copy()
    if len(cl):
        st.markdown("**Closed trades (journal)**")
        cols = ["ID", "Index", "Side", "SignalTime", "Strike", "Expiry", "Lots", "EntryPrem", "ExitPrem", "ExitSource", "ExitReason", "R", "Gross", "Costs", "Net", "Compliance", "ChartRef"]
        st.dataframe(cl[cols].round(2), hide_index=True, **_FULL)
        t = cl.assign(R=cl.R.astype(float), gross=cl.Gross.astype(float), costs=cl.Costs.astype(float), net=cl.Net.astype(float))
        m = BT.metrics(t)
        k = st.columns(6)
        k[0].metric("Trades", m["trades"])
        k[1].metric("Win rate", f"{m['win_rate']:.0f}%")
        k[2].metric("Net P&L", f"₹{m['net_money']:,.0f}")
        k[3].metric("Charges", f"₹{m['costs_money']:,.0f}")
        k[4].metric("Expectancy", f"{m['expectancy_R']:+.2f} R")
        k[5].metric("Max drawdown", f"₹{m['max_dd_money']:,.0f}")
    st.download_button("⬇️ Export journal (CSV)", paper.to_csv(index=False), "tp_paper_journal.csv", "text/csv", key=_k(f"dl_{key}"))
    st.caption("ChartRef is the saved entry chart (open the HTML file in your browser). Exits marked MODELLED were priced with Black-Scholes, not a real quote.")


# ───────────────────────────── guide ─────────────────────────────
def _guide_tab():
    st.markdown("""
**The idea in one line:** trade *with* the 15-minute trend, buy a *pullback*, and only after a completed 5-minute *momentum* candle.

**CE BUY needs ALL of:** 15-minute higher highs + higher lows · price above session VWAP · 15m EMA20 above EMA50 · trend not sideways (EMA gap ≥ the minimum in ATRs) ·
volatility not excessive · a recent dip to VWAP / EMA20 / a broken resistance that did not break the last swing low · the dip has stabilised · a completed 5-minute bullish candle closes above the previous candle's high ·
the entry is not stretched away from the pullback · inside the entry time window. **PE BUY** is the mirror image.

**Integrity rules built in:** only completed candles; 15m data joins a 5m decision only after that 15m candle finished; swings are used only after they are confirmed; one signal per pullback with a cooldown;
data that is missing, invalid or stale blocks signals; no averaging down; daily loss limit; kill switch.

**Reading the numbers**
- *Score* = how many optional confirmations line up. It is **not** a probability.
- *R* = profit in multiples of the initial index risk. +2R means the index moved twice the distance to the invalidation level in your favour.
- *Expectancy* = average R per trade. Positive after charges is the minimum; look at the 90% range and the out-of-sample test too.
- *Profit factor* = gross wins / gross losses. Under 1 loses money.
- *Max drawdown* = the worst peak-to-trough fall. Ask yourself whether you could sit through it.
- *SQN* above ~2 is decent **only with 100+ trades**.
- *Modelled ₹* use a Black-Scholes option at an assumed IV. Real premiums react to IV, spreads and gaps.

**Why the stop can be larger than planned:** an index stop does not map to a fixed premium loss, gaps can skip your level, and wide spreads cost money on exit.
The only hard cap on a buyer's loss is the premium paid, so size so that losing *all* of it is acceptable.

**Limits:** Yahoo candles are free and can be delayed; index volume is usually zero, so VWAP is an equal-weight proxy; no exchange holiday calendar is built in;
NSE can block the option chain (upload the CSV instead). Past results never prove future profit.
""")
