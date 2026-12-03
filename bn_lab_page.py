"""bn_lab_page.py - Streamlit page: Bank Nifty one-lot Trade lab (P/L map, time decay, Greeks, technicals, sentiment, ITM-first strike ranking).

Bank Nifty only. Educational tool: nothing here places orders. Premiums are model estimates unless the NSE option chain is available."""
from __future__ import annotations

import datetime as dt
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import bn_lab as B
import live_chart as LC
import options_lab as L
import options_setup as ops
import ui
from tp_options import parse_expiry
from tp_risk import CostModel


def _intraday_trend() -> str | None:
    """15-minute trend from Yahoo bars: 'UP' (close > EMA20 > EMA50 and EMA20 rising), 'DOWN' (the mirror image), 'MIXED', or None if no data."""
    try:
        m = LC.fetch_bars(B.BN_TICKER, "15m", "10d")
        if m is None or len(m) < 60:
            return None
        c = m["Close"].astype(float)
        e20, e50 = c.ewm(span=20, adjust=False).mean(), c.ewm(span=50, adjust=False).mean()
        last = float(c.iloc[-1])
        if last > e20.iloc[-1] > e50.iloc[-1] and e20.iloc[-1] > e20.iloc[-4]:
            return "UP"
        if last < e20.iloc[-1] < e50.iloc[-1] and e20.iloc[-1] < e20.iloc[-4]:
            return "DOWN"
        return "MIXED"
    except Exception:
        return None

FULL = ui.FULL
GREEN, RED, AMBER, BLUE = "#2da44e", "#e5534b", "#f0883e", "#1f6feb"
NEWS_QUERIES = ("Bank Nifty", "Bank Nifty expert view outlook", "Bank Nifty analyst target technical", "RBI banks credit growth NPA")


# ───────────────────────────── helpers ─────────────────────────────
def _k(n: str) -> str:
    return f"bnl_{n}"


def _num(label, key, default, lo, hi, step, help=None):
    cast = int if isinstance(default, int) and not isinstance(default, bool) else float
    st.session_state.setdefault(_k(key), cast(default))
    return st.number_input(label, min_value=cast(lo), max_value=cast(hi), step=cast(step), key=_k(key), help=help)


def inr(x, d=0):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"-₹{abs(x):,.{d}f}" if x < 0 else f"₹{x:,.{d}f}")


def _colour_pnl(v):
    try:
        return "color: #2da44e" if v > 0 else "color: #e5534b" if v < 0 else ""
    except Exception:
        return ""


def _style(df: pd.DataFrame, fmt: str):
    sty = df.style.format(fmt)
    return sty.map(_colour_pnl) if hasattr(sty, "map") else sty.applymap(_colour_pnl)


@st.cache_data(ttl=900, show_spinner=False)
def _headlines(days: int = 5) -> pd.DataFrame:
    import engine as E
    frames = []
    for q in NEWS_QUERIES:
        try:
            frames.append(E.news_sentiment(q, days)[2])
        except Exception:
            continue
    frames = [f for f in frames if f is not None and len(f)]
    return pd.concat(frames, ignore_index=True).drop_duplicates("Title") if frames else pd.DataFrame()


def _daily():
    return LC.fetch_bars(B.BN_TICKER, "1d", "1y")


def _atm_iv_from_chain(chain, spot, expiry):
    try:
        d = chain.copy()
        if "Expiry" in d and d["Expiry"].notna().any():
            d = d[d["Expiry"].map(parse_expiry) == parse_expiry(expiry)]
        row = d.iloc[(d["Strike"].astype(float) - spot).abs().argsort().iloc[0]]
        ivs = [float(row[c]) for c in ("CE_IV", "PE_IV") if float(row.get(c, 0) or 0) > 0]
        return (sum(ivs) / len(ivs)) / 100 if ivs else None
    except Exception:
        return None


def _vix():
    v = LC.fetch_bars("^INDIAVIX", "1d", "1mo")
    return float(v["Close"].iloc[-1]) / 100 if len(v) else None


# ───────────────────────────── charts ─────────────────────────────
def pnl_chart(c: B.Contract, cm, span, iv_shift=0.0):
    lv = B.index_levels(c.spot, span, 25.0)
    g = B.pnl_grid(c, lv, cm=cm, iv_shift=iv_shift)
    labels = list(dict.fromkeys(g["Horizon"]))
    pal = ["#1f6feb", "#4c8df0", "#7aa9f4", "#a3c2f7", "#c9a227", "#f0883e", "#d1572e", "#2da44e"]
    fig = go.Figure()
    for i, lab in enumerate(labels):
        s = g[g.Horizon == lab]
        last = lab == "Expiry"
        fig.add_scatter(x=s.Level, y=s.Net, name=lab, line=dict(width=3 if lab in ("Now", "Expiry") else 1.6, color=("#2da44e" if last else pal[min(i, len(pal) - 1)]),
                                                                dash="solid" if lab in ("Now", "Expiry") else "dot"),
                        hovertemplate="Index %{x:,.0f}<br>Net P&L %{y:,.0f} ₹<extra>" + lab + "</extra>")
    fig.add_hline(y=0, line_color="gray")
    fig.add_vline(x=c.spot, line_dash="dot", annotation_text=f"Spot {c.spot:,.0f}")
    fig.add_vline(x=c.strike, line_dash="dash", line_color=AMBER, annotation_text=f"Strike {c.strike:,.0f}", annotation_position="bottom right")
    for lab, el in (("Now", 0.0), ("Expiry", c.days_left)):
        be = B.breakeven(c, el, cm, iv_shift)
        if be:
            fig.add_scatter(x=[be], y=[0], mode="markers+text", text=[f"BE {be:,.0f}"], textposition="top center", marker=dict(size=9, color=GREEN if lab == "Expiry" else BLUE),
                            showlegend=False, hoverinfo="skip")
    fig.update_layout(height=470, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Bank Nifty level", yaxis_title="Net profit / loss for one lot (₹, after charges)",
                      legend=dict(orientation="h", y=-0.2))
    return fig


def heat_chart(c: B.Contract, cm, span, step):
    lv = B.index_levels(c.spot, span, step)
    hz = B.default_horizons(c)
    g = B.pnl_grid(c, lv, hz, cm)
    p = B.pnl_pivot(g)
    z = p.to_numpy().T
    fig = go.Figure(go.Heatmap(z=z, x=[f"{x:,.0f}" for x in p.index], y=list(p.columns), zmid=0, colorscale="RdYlGn", text=np.round(z / 1000, 1), texttemplate="%{text}",
                               textfont=dict(size=9), colorbar=dict(title="₹"), hovertemplate="Index %{x}<br>%{y}<br>₹%{z:,.0f}<extra></extra>"))
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Bank Nifty level (cell = net P&L in ₹ thousand)", yaxis=dict(autorange="reversed"))
    return fig


def decay_chart(dc: pd.DataFrame):
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_bar(x=dc.DaysElapsed, y=dc.LossPerDay, name="Rupees lost that day", marker_color="rgba(229,83,75,0.45)", secondary_y=True)
    fig.add_scatter(x=dc.DaysElapsed, y=dc.PctLeft, name="Premium left (%)", line=dict(width=3, color=BLUE), secondary_y=False)
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Days from now (index stays where it is)", legend=dict(orientation="h", y=-0.25))
    fig.update_yaxes(title_text="Premium left (%)", secondary_y=False, range=[0, 105])
    fig.update_yaxes(title_text="Rupees lost per day (one lot)", secondary_y=True)
    return fig


def gamma_chart(c: B.Contract, span):
    lv = np.arange(c.spot * (1 - span / 100), c.spot * (1 + span / 100) + 1, 25.0)
    gc = B.gamma_curve(c, lv)
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_scatter(x=gc.Level, y=gc.Gamma * 100, name="Gamma (delta change per 100 pts)", line=dict(width=3, color=AMBER), secondary_y=False)
    fig.add_scatter(x=gc.Level, y=gc.Delta.abs(), name="Delta", line=dict(width=2, color=BLUE, dash="dot"), secondary_y=True)
    fig.add_vline(x=c.spot, line_dash="dot", annotation_text="Spot")
    fig.add_vline(x=c.strike, line_dash="dash", line_color=GREEN, annotation_text="Strike", annotation_position="bottom right")
    fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Bank Nifty level", legend=dict(orientation="h", y=-0.25))
    fig.update_yaxes(title_text="Gamma", secondary_y=False)
    fig.update_yaxes(title_text="|Delta|", secondary_y=True, range=[0, 1])
    return fig


def attribution_chart(att: pd.DataFrame):
    meas = ["relative"] * len(att) + ["total"]
    fig = go.Figure(go.Waterfall(x=list(att.Effect) + ["Net P&L"], y=list(att.Rs) + [0], measure=meas, text=[f"{v:,.0f}" for v in att.Rs] + [f"{att.attrs['net']:,.0f}"],
                                 increasing=dict(marker_color=GREEN), decreasing=dict(marker_color=RED), totals=dict(marker_color=BLUE)))
    fig.update_layout(height=330, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="₹ (one lot)", showlegend=False)
    return fig


def ta_chart(rep: dict, d: pd.DataFrame, proxy):
    f = rep["frame"].tail(120)
    dd = d.loc[f.index]
    vol, vsrc = B._volume_state(d, proxy)
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, row_heights=[0.6, 0.18, 0.22], vertical_spacing=0.03)
    fig.add_trace(go.Candlestick(x=dd.index, open=dd.Open, high=dd.High, low=dd.Low, close=dd.Close, name="Bank Nifty", increasing_line_color=GREEN,
                                 decreasing_line_color=RED), row=1, col=1)
    fig.add_scatter(x=f.index, y=f.EMA20, name="EMA 20", line=dict(color=BLUE, width=1.5), row=1, col=1)
    fig.add_scatter(x=f.index, y=f.EMA50, name="EMA 50", line=dict(color=AMBER, width=1.5), row=1, col=1)
    fib = rep.get("fib")
    if fib:
        for r, p in fib["levels"].items():
            fig.add_hline(y=p, line_dash="dot", line_color="rgba(128,128,128,0.8)", annotation_text=f"Fib {r * 100:.1f}% {p:,.0f}", annotation_position="right", row=1, col=1)
    if vol is not None:
        fig.add_bar(x=f.index, y=vol.reindex(f.index), name="Volume", marker_color="rgba(128,128,128,0.5)", row=2, col=1)
    fig.add_bar(x=f.index, y=f.Hist, name="MACD histogram", marker_color=np.where(f.Hist >= 0, "rgba(45,164,78,0.6)", "rgba(229,83,75,0.6)"), row=3, col=1)
    fig.add_scatter(x=f.index, y=f.MACD, name="MACD", line=dict(color=BLUE, width=1.3), row=3, col=1)
    fig.add_scatter(x=f.index, y=f.Signal, name="Signal", line=dict(color=AMBER, width=1.3), row=3, col=1)
    fig.update_layout(height=640, margin=dict(l=0, r=60, t=10, b=0), xaxis_rangeslider_visible=False, legend=dict(orientation="h", y=-0.08))
    return fig, vsrc


# ───────────────────────────── page ─────────────────────────────
def _settings():
    st.session_state.setdefault(_k("policy"), "ITM only (default)")
    with st.expander("⚙️ Your capital and rules", expanded=False):
        c = st.columns(4)
        with c[0]:
            cap = _num("Capital (₹)", "cap", 50000, 5000, 100_000_000, 5000)
        with c[1]:
            stop = _num("Premium stop-loss (%)", "stop", 30, 5, 90, 5)
        with c[2]:
            max_cost = _num("Max lot cost (% of capital)", "maxcost", 80, 10, 100, 5, "One lot must not cost more than this share of your capital.")
        with c[3]:
            max_loss = _num("Max loss at stop (% of capital)", "maxloss", 30, 1, 100, 1,
                            "The textbook rule is 1-2%. With ₹50,000 one near-the-money lot cannot meet that, so this is a compromise: read the risk banner.")
        c2 = st.columns(4)
        policy = c2[0].radio("Strike policy", ["ITM only (default)", "ATM or ITM", "Any strike"], key=_k("policy"),
                             help="ITM only excludes every out-of-the-money strike. The delta floor of 0.40 always applies.")
        with c2[1]:
            hold = _num("Holding period for scenarios (days)", "hold", 5, 1, 30, 1)
        with c2[2]:
            wta = st.slider("Weight of technicals vs news (%)", 0, 100, 70, 5, key=_k("wta"))
        with c2[3]:
            iv_over = _num("IV override (% , 0 = automatic)", "ivover", 0.0, 0.0, 120.0, 0.5)
        c3 = st.columns(3)
        with c3[0]:
            spot_over = _num("Index level override (0 = automatic)", "spotover", 0.0, 0.0, 1_000_000.0, 50.0)
        with c3[1]:
            lot = _num("Lot size (verify with NSE)", "lot", int(ops.load_lots().get("BANKNIFTY", B.LOT_DEFAULT)), 1, 500, 1)
        with c3[2]:
            slip = _num("Slippage per side (premium points)", "slip", 1.0, 0.0, 20.0, 0.5)
    pol = {"ITM only (default)": "ITM", "ATM or ITM": "ATM_ITM", "Any strike": "ANY"}[policy]
    rules = B.RankRules(policy=pol, stop_pct=float(stop), max_cost_pct=float(max_cost), max_stop_loss_pct=float(max_loss), hold_days=float(hold), lots=1)
    cm = CostModel(slippage_pts=float(slip))
    return dict(cap=float(cap), rules=rules, cm=cm, wta=wta / 100.0, iv_over=float(iv_over) / 100.0, spot_over=float(spot_over), lot=int(lot))


def _expiry_choices(chain):
    if chain:
        ex = [parse_expiry(x) for x in chain[2]]
        ex = [e for e in ex if e]
        if ex:
            return sorted(set(ex)), True
    return L.monthly_expiries(3), False


def render(chain_getter, default_capital: float = 50000.0):
    st.session_state.setdefault(_k("cap"), int(default_capital))
    st.title("🔭 Trade lab: one-lot Bank Nifty option")
    st.caption("Pick CALL or PUT, see the profit or loss at every index level and every day, how time decay, theta and gamma move the premium, "
               "what the chart (EMA 20/50, MACD, Fibonacci, volume) and the news say, and which strike fits your capital. **Bank Nifty only. Educational, not advice. No orders are placed.**")
    S = _settings()
    cap, rules, cm = S["cap"], S["rules"], S["cm"]

    # ---- data ----
    chain = chain_getter("BANKNIFTY", index=True)
    exps, live = _expiry_choices(chain)
    c0 = st.columns([1.2, 1, 1.4])
    default_i = next((i for i, e in enumerate(exps) if B.days_to_expiry(e) >= 20), len(exps) - 1)       # monthly style: 20+ days, away from the decay cliff
    exp = c0[0].selectbox("Expiry", exps, index=default_i, format_func=lambda e: f"{e:%d %b %Y}  ({B.days_to_expiry(e):.0f} days)", key=_k("exp"))
    side_pick = c0[1].radio("Side", ["Auto (follow analysis)", "Call (CE)", "Put (PE)"], key=_k("side"), horizontal=False)
    with c0[2]:
        own = st.checkbox("Type my own expiry date", False, key=_k("ownexp"))
        if own:
            exp = st.date_input("Expiry date", exps[0], key=_k("ownexp_d"))
    days = B.days_to_expiry(exp)
    d1 = _daily()
    proxy = LC.fetch_bars(B.VOL_PROXY_TICKER, "1d", "1y")
    spot, spot_src = None, ""
    if S["spot_over"] > 0:
        spot, spot_src = S["spot_over"], "your override"
    elif chain and chain[1]:
        spot, spot_src = float(chain[1]), "NSE option chain"
    else:
        m5 = LC.fetch_bars(B.BN_TICKER, "5m", "5d")
        if len(m5):
            spot, spot_src = float(m5["Close"].iloc[-1]), f"Yahoo 5-minute close ({m5.index[-1]:%d %b %H:%M})"
        elif len(d1):
            spot, spot_src = float(d1["Close"].iloc[-1]), f"Yahoo daily close ({d1.index[-1]:%d %b})"
    if not spot:
        st.error("Bank Nifty level unavailable (Yahoo and NSE did not respond). Type the index level in 'Your capital and rules' > 'Index level override'.")
        return
    atm_iv, iv_src = None, ""
    if S["iv_over"] > 0:
        atm_iv, iv_src = S["iv_over"], "your override"
    elif chain:
        atm_iv = _atm_iv_from_chain(chain[0], spot, exp)
        iv_src = "NSE chain ATM IV" if atm_iv else ""
    if not atm_iv:
        v = _vix()
        atm_iv, iv_src = (v, "India VIX") if v else (0.15, "assumed 15% (no data)")
    chips = f"{ui.chip(f'Index {spot:,.0f} · {spot_src}', 'grey')}{ui.chip(f'IV {atm_iv * 100:.1f}% · {iv_src}', 'grey')}{ui.chip(f'{days:.1f} days to expiry', 'grey')}"
    chips += ui.chip("Live NSE chain" if (chain and live) else "Option prices are model estimates", "green" if (chain and live) else "amber")
    st.markdown(chips, unsafe_allow_html=True)
    if days < rules.min_dte:
        st.warning(f"Only {days:.1f} days left. Pick the next expiry: decay and gamma are extreme in the last days and the ranking is switched off.")

    # ---- analysis ----
    ta = B.ta_report(d1, proxy)
    sent = B.score_headlines(_headlines(5))
    comb = B.combine(ta["score"] if ta["ok"] else None, sent["combined"] if sent["ok"] else None, w_ta=S["wta"], w_sent=1 - S["wta"])
    if comb["bias"] is None:
        st.error("No technical or sentiment data could be loaded, so no direction can be shown. Check the data-health panel and try again.")
        return
    bias = comb["bias"]
    intra = _intraday_trend()
    chain_df = chain[0] if chain else None
    if side_pick.startswith("Call"):
        kind, auto_note = "CALL", ""
    elif side_pick.startswith("Put"):
        kind, auto_note = "PUT", ""
    elif comb["direction"] in ("CALL", "PUT"):
        kind, auto_note = comb["direction"], ""
    else:
        kind, auto_note = None, "The combined view says WAIT (no clear direction)."
    ranks = {}
    for k_ in ("CALL", "PUT"):
        ranks[k_] = B.rank_strikes(chain_df, spot, exp, days, k_, cap, atm_iv, bias, rules, S["lot"], cm)
    # a bullish daily view must not override a bearish intraday structure (and the reverse): the daily EMAs/MACD lag by days
    if side_pick.startswith("Auto") and kind is not None and intra in ("UP", "DOWN") and ((kind == "CALL") != (intra == "UP")):
        auto_note = (f"The daily view says {kind}, but the 15-minute trend is {'DOWN' if intra == 'DOWN' else 'UP'}: the views conflict, so WAIT. "
                     f"Showing {'PUT' if intra == 'DOWN' else 'CALL'} (the intraday side) for what-if study only.")
        kind = "PUT" if intra == "DOWN" else "CALL"
    elif kind is not None and intra in ("UP", "DOWN") and ((kind == "CALL") != (intra == "UP")):
        auto_note = f"Warning: you chose {kind} but the 15-minute trend is {intra}. You would be trading against the intraday trend."
    if kind is None:
        if intra in ("UP", "DOWN"):
            kind = "CALL" if intra == "UP" else "PUT"
            auto_note += f" Showing {kind} (the 15-minute trend side) for what-if study only."
        else:
            kind = "CALL" if bias >= 0 else "PUT"
            auto_note += f" Showing {kind} (the side the combined bias leans toward) for what-if study only."
    rk = ranks[kind]

    # ---- summary strip ----
    dirc = {"CALL": GREEN, "PUT": RED, "WAIT": AMBER}[comb["direction"]]
    s = st.columns(5)
    s[0].metric("Technical score", f"{ta['score']:+.0f}" if ta["ok"] else "n/a", ta["bias"] if ta["ok"] else ta.get("reason", ""), delta_color="off")
    s[1].metric("News / expert score", f"{sent['combined']:+.0f}" if sent["ok"] else "n/a", f"{sent['n_news']} news, {sent['n_expert']} expert headlines" if sent["ok"] else "no headlines", delta_color="off")
    s[2].metric("Combined view", comb["direction"], f"{comb['conviction']} conviction", delta_color="off")
    s[3].metric("Analysing", f"{'Call (CE)' if kind == 'CALL' else 'Put (PE)'}", "from your choice" if not side_pick.startswith("Auto") else "from the analysis", delta_color="off")
    s[4].metric("Capital", inr(cap), f"lot size {S['lot']}", delta_color="off")
    if auto_note:
        st.info(auto_note)
    for n in comb["notes"]:
        st.caption("• " + n)
    st.markdown(f"<span class='chip' style='background:{dirc}22;color:{dirc}'>Heuristic score, not a probability of profit</span>", unsafe_allow_html=True)

    tabs = st.tabs(["🏆 Best strike", "📈 P/L map", "⏳ Decay & Greeks", "📊 Technical", "📰 News & experts"])

    # ---- tab 0: best strike ----
    with tabs[0]:
        _best_tab(ranks, kind, rk, rules, cap, spot, exp, days, atm_iv, S, cm, chain_df, bias)

    # chosen contract (shared by the next tabs)
    row = st.session_state.get(_k("chosen_row"))
    if not row and rk.best:
        row = rk.best
    if not row and len(rk.table):
        row = rk.table[rk.table["Prem"].notna()].iloc[0].to_dict() if rk.table["Prem"].notna().any() else None
    if not row:
        for t in tabs[1:3]:
            with t:
                st.info("No strike to analyse: see the 'Best strike' tab for the reasons.")
        c_ = None
    else:
        c_ = B.contract_from_row(row, kind, spot, exp, days, S["lot"])
    with tabs[1]:
        if c_:
            _pnl_tab(c_, cm, cap, rules)
    with tabs[2]:
        if c_:
            _greeks_tab(c_, cm)
    with tabs[3]:
        _ta_tab(ta, d1, proxy)
    with tabs[4]:
        _sent_tab(sent, comb, S)
    st.caption("Black-Scholes premiums are estimates; real prices move with IV, spreads and gaps. Past patterns never guarantee future results. Not investment advice.")


# ───────────────────────────── tabs ─────────────────────────────
def _best_tab(ranks, kind, rk, rules, cap, spot, exp, days, atm_iv, S, cm, chain_df, bias):
    st.session_state[_k("chosen_row")] = None
    pol = {"ITM": "ITM only", "ATM_ITM": "ATM or ITM", "ANY": "any strike"}[rules.policy]
    st.markdown(f"**Policy:** {pol} · delta floor {rules.delta_min:.2f} · lot cost ≤ {rules.max_cost_pct:.0f}% of capital · loss at a {rules.stop_pct:.0f}% stop ≤ {rules.max_stop_loss_pct:.0f}% of capital · {rules.hold_days:g}-day scenarios")
    for w in rk.warnings:
        st.warning(w)
    for n in rk.notes:
        st.caption("• " + n)
    b = rk.best
    if b is not None:
        why = (f"delta {b['Delta']:.2f} (the premium moves about ₹{b['Delta'] * S['lot']:,.0f} for each 1 point); time value is {b['TimeValuePct']:.0f}% of the price, "
               f"so theta takes {b['ThetaPctDay']:.1f}% a day (₹{abs(b['ThetaRsDay']):,.0f}); break-even needs a {b['BEmovePct']:.1f}% move; "
               f"modelled chance of profit at expiry {b['PprofitExpiry']:.0f}%.")
        st.success(f"**Best {'CE' if kind == 'CALL' else 'PE'} strike: {b['Strike']:,.0f} ({b['Type']})** · premium {b['Prem']:,.1f} · one lot ₹{b['LotCost']:,.0f} "
                   f"({b['CostPct']:.0f}% of capital) · score {b['Score']:.0f}/100. {why}")
        if rk.alt is not None:
            a = rk.alt
            st.info(f"Lower-cash choice: **{a['Strike']:,.0f} ({a['Type']})**, one lot ₹{a['LotCost']:,.0f} ({a['CostPct']:.0f}% of capital), delta {a['Delta']:.2f}, "
                    f"theta {a['ThetaPctDay']:.1f}% a day. Costs ₹{b['LotCost'] - a['LotCost']:,.0f} less than the best-scoring strike.")
        loss = b["LotCost"] * rules.stop_pct / 100
        st.warning(f"**Risk check:** at your {rules.stop_pct:.0f}% stop you lose about ₹{loss:,.0f} ({loss / cap * 100:.0f}% of capital); if the index gaps, the loss can reach the whole premium "
                   f"₹{b['LotCost']:,.0f} ({b['CostPct']:.0f}%). The textbook 1-2% rule would allow only ₹{cap * 0.02:,.0f}. One near-the-money lot cannot meet it with this capital, so paper-trade first "
                   f"or use a spread.")
    else:
        d = B.spread_alternative(kind, spot, days, atm_iv, round(spot / 100) * 100)
        st.error("No strike passes your rules. A debit spread keeps near-the-money delta for less cash:")
        st.write(f"Buy {d['buy']:,.0f} {'CE' if kind == 'CALL' else 'PE'}, sell {d['sell']:,.0f}: cost about ₹{d['cost_lot']:,.0f} per lot (that is also the maximum loss), "
                 f"maximum profit about ₹{d['max_profit_lot']:,.0f}, break-even {d['breakeven']:,.0f} (model prices).")
    t = rk.table
    cols = ["Strike", "Type", "Prem", "LotCost", "CostPct", "Delta", "Gamma", "ThetaRsDay", "ThetaPctDay", "TimeValuePct", "BE", "BEmovePct", "PprofitExpiry",
            "EVpct", "EV0pct", "Pgain", "SpreadPct", "Score", "Reject"]
    valid = t[t["Prem"].fillna(0) > 0].reset_index(drop=True) if (len(t) and "Prem" in t) else pd.DataFrame()
    if len(valid):
        show = valid.reindex(columns=cols).rename(columns={
            "Prem": "Premium", "LotCost": "Lot cost ₹", "CostPct": "% of capital", "ThetaRsDay": "Theta ₹/day", "ThetaPctDay": "Theta %/day", "TimeValuePct": "Time value %",
            "BE": "Break-even", "BEmovePct": "BE move %", "PprofitExpiry": "P(profit at expiry) %", "EVpct": "Expected return % (your view)", "EV0pct": "Expected return % (no view)",
            "Pgain": "P(gain after hold) %", "SpreadPct": "Spread %"})
        st.dataframe(show.round(2), hide_index=True, column_config={"Gamma": st.column_config.NumberColumn(format="%.5f")}, **FULL)
        opts = [f"{r['Strike']:,.0f} {r['Type']}  ·  ₹{r['LotCost']:,.0f}  ·  " + ("✓ passes" if r["Reject"] == "" else "✗ " + str(r["Reject"])[:60]) for r in valid.to_dict("records")]
        idx = st.selectbox("Strike to study in the next tabs", range(len(opts)), format_func=lambda i: opts[i], key=_k(f"pick_{kind}_{exp:%Y%m%d}"), index=0)
        st.session_state[_k("chosen_row")] = valid.to_dict("records")[idx]
        st.caption("Passing strikes come first, best score on top. Score = delta zone 25%, theta drag 20%, expected return 25%, break-even reach 10%, time value 5%, liquidity 5%, capital fit 10%. "
                   "'Expected return (your view)' tilts the index by up to ±0.35 standard deviations in the direction of the combined technical + news score; 'no view' shows the plain cost of holding.")
    with st.expander(f"Best strike per expiry ({'CE' if kind == 'CALL' else 'PE'})"):
        rows_ = []
        exs = sorted({parse_expiry(x) for x in (chain_df["Expiry"].dropna().unique() if (chain_df is not None and "Expiry" in chain_df) else [])} - {None}) or L.monthly_expiries(3)
        for e in exs[:3]:
            dd = B.days_to_expiry(e)
            r_ = B.rank_strikes(chain_df, spot, e, dd, kind, cap, atm_iv, bias, rules, S["lot"], cm)
            if r_.best:
                rows_.append(dict(Expiry=f"{e:%d %b %Y}", Days=round(dd, 1), Strike=r_.best["Strike"], Type=r_.best["Type"], Premium=round(r_.best["Prem"], 1), LotCost=round(r_.best["LotCost"]),
                                  Delta=round(r_.best["Delta"], 2), ThetaPctDay=round(r_.best["ThetaPctDay"], 2), Score=round(r_.best["Score"], 1)))
            else:
                rows_.append(dict(Expiry=f"{e:%d %b %Y}", Days=round(dd, 1), Strike=None, Type="no strike passes", Premium=None, LotCost=None, Delta=None, ThetaPctDay=None, Score=None))
        st.dataframe(pd.DataFrame(rows_), hide_index=True, **FULL)


def _pnl_tab(c, cm, cap, rules):
    ce = "CE" if c.kind == "CALL" else "PE"
    be_now, be_exp = B.breakeven(c, 0, cm), B.breakeven(c, c.days_left, cm)
    ml = B.max_loss(c, cm)
    m = st.columns(5)
    m[0].metric(f"{c.strike:,.0f} {ce} · 1 lot", inr(c.cost), f"{c.cost / cap * 100:.0f}% of capital · {c.source}", delta_color="off")
    m[1].metric("Maximum loss", inr(ml), "premium + charges", delta_color="off")
    m[2].metric("Break-even today", f"{be_now:,.0f}" if be_now else "-", f"{(be_now / c.spot - 1) * 100:+.1f}% vs spot" if be_now else "", delta_color="off")
    m[3].metric("Break-even at expiry", f"{be_exp:,.0f}" if be_exp else "-", f"{(be_exp / c.spot - 1) * 100:+.1f}% vs spot" if be_exp else "", delta_color="off")
    m[4].metric(f"Loss at {rules.stop_pct:.0f}% stop", inr(c.cost * rules.stop_pct / 100), f"{c.cost * rules.stop_pct / 100 / cap * 100:.0f}% of capital", delta_color="off")
    c1 = st.columns(3)
    span = c1[0].slider("Index range shown (± %)", 2.0, 12.0, 6.0, 0.5, key=_k("span"))
    step = int(c1[1].number_input("Table step (index points)", 10, 1000, 100, 10, key=_k("step"), help="Rows are this many index points apart. 10 gives nearly every point."))
    ivs = c1[2].slider("What if IV changes after entry (vol points)", -8, 8, 0, 1, key=_k("ivshift"), help="Applied at every horizon after today; shows IV-crush or IV-expansion.") / 100
    st.plotly_chart(pnl_chart(c, cm, span, ivs), key=_k("pnl_chart"), **FULL)
    st.caption("Each line is the net profit or loss for ONE lot if you sell on that day at that index level (after slippage, brokerage, STT, exchange fees, GST and stamp duty). "
               "The curve bends because delta grows as the option moves into the money (gamma), and the lines drop towards 'Expiry' because time value melts (theta).")
    lv = B.index_levels(c.spot, span, float(step))
    g = B.pnl_grid(c, lv, cm=cm, iv_shift=ivs)
    net = B.pnl_pivot(g, "Net")
    pct = B.pnl_pivot(g, "NetPct")
    tbl = net.copy()
    tbl.insert(0, "Move %", [(x / c.spot - 1) * 100 for x in tbl.index])
    tbl.insert(0, "Move pts", [x - c.spot for x in tbl.index])
    now_col = net["Now"]
    tbl["Δ per 100 pts (now)"] = now_col.diff() / (pd.Series(tbl.index, index=tbl.index).diff() / 100)
    tbl.index = [f"{x:,.0f}" + ("  ◄ spot" if abs(x - c.spot) < 1e-6 else "") for x in tbl.index]
    tbl.index.name = "Bank Nifty level"
    st.markdown("**Net profit or loss (₹) for one lot at every level**")
    fmt = {col: "{:,.0f}" for col in tbl.columns}
    fmt["Move %"] = "{:+.2f}"
    st.dataframe(_style(tbl, "{:,.0f}").format(fmt), **FULL)
    pct.index = tbl.index[:len(pct)]
    pct.index.name = "Bank Nifty level"
    with st.expander("Return as % of the premium you paid"):
        st.dataframe(_style(pct, "{:+.0f}%"), **FULL)
    st.markdown("**Heat map**")
    st.plotly_chart(heat_chart(c, cm, span, max(step, 100)), key=_k("heat"), **FULL)
    fine = B.pnl_grid(c, B.index_levels(c.spot, span, 10.0), cm=cm, iv_shift=ivs)
    st.download_button("⬇️ Download every 10 points (CSV)", B.pnl_pivot(fine, "Net").round(0).to_csv(), f"banknifty_{int(c.strike)}{ce}_pnl.csv", "text/csv", key=_k("dl"))


def _greeks_tab(c, cm):
    ce = "CE" if c.kind == "CALL" else "PE"
    g = B.greek_snapshot(c)
    st.markdown(f"**{c.strike:,.0f} {ce}, one lot ({c.units} units), {c.days_left:.1f} days to expiry, IV {c.iv * 100:.1f}%**")
    m = st.columns(5)
    m[0].metric("Premium", f"{g['premium']:,.1f}", f"intrinsic {g['intrinsic']:,.0f} + time value {g['time_value']:,.0f}", delta_color="off")
    m[1].metric("Delta", f"{abs(g['delta']):.2f}", f"₹{abs(g['delta_rs_per_100']):,.0f} per 100 pts", delta_color="off")
    m[2].metric("Gamma (per 100 pts)", f"{g['gamma'] * 100:.4f}", "change in delta", delta_color="off")
    m[3].metric("Theta (time decay)", f"-₹{abs(g['theta_rs_day']):,.0f}/day", f"{g['theta_pct_day']:.1f}% of premium a day", delta_color="off")
    m[4].metric("Vega", f"₹{g['vega_rs_pt']:,.0f}", "per 1 IV point", delta_color="off")
    st.info(f"**Standing still costs money.** Holding this option costs about ₹{abs(g['theta_rs_day']):,.0f} a day. The index has to move about **{g['rent_move_pts']:,.0f} points a day "
            f"in your favour** (counting the help from gamma) just to cover that rent. A 100-point favourable move adds ₹{abs(g['delta_rs_per_100']):,.0f} from delta plus about "
            f"₹{g['gamma_extra_rs_100']:,.0f} from gamma.")
    cc = st.columns(2)
    dc = B.decay_curve(c)
    with cc[0]:
        st.markdown("**Time decay if the index does not move**")
        st.plotly_chart(decay_chart(dc), key=_k("decay"), **FULL)
        row = lambda d: dc[dc.DaysElapsed == d].iloc[0] if (dc.DaysElapsed == d).any() else None
        bits = []
        for d in (1, 3, 5, 10):
            r_ = row(d)
            if r_ is not None:
                bits.append(f"after {d} day{'s' if d > 1 else ''}: {100 - r_.PctLeft:.0f}% of the premium is gone (₹{(1 - r_.PctLeft / 100) * c.cost:,.0f})")
        st.caption(" · ".join(bits))
    with cc[1]:
        st.markdown("**Gamma and delta across index levels**")
        st.plotly_chart(gamma_chart(c, 6.0), key=_k("gamma"), **FULL)
        st.caption("Gamma peaks near the strike: delta changes fastest there, so a move pays off faster, and it fades in deep ITM options, which behave more like the index itself.")
    st.markdown("**What holding this strike costs per day, by days left (index and IV unchanged)**")
    td = B.theta_by_dte(c)
    st.dataframe(td.rename(columns={"DaysToExpiry": "Days to expiry", "ThetaRsPerDay": "Theta ₹/day (lot)", "ThetaPctPerDay": "Theta % of premium/day"}).round(1), hide_index=True, **FULL)
    st.caption("Decay accelerates in the last two weeks: this is why the lab refuses expiries closer than 5 days and why holding past ~10 days before expiry is expensive.")
    st.markdown("**What-if: how much did each force add or subtract?**")
    w = st.columns(3)
    lvl = w[0].number_input("Index level then", 1.0, 1_000_000.0, float(round(c.spot * 1.01 / 50) * 50), 50.0, key=_k("wi_lvl"))
    dd = w[1].slider("Days from now", 0.0, float(max(math.floor(c.days_left), 1)), min(3.0, float(max(math.floor(c.days_left), 1))), 1.0, key=_k("wi_days"))
    ivc = w[2].slider("IV change (vol points)", -8, 8, 0, 1, key=_k("wi_iv"))
    att = B.attribution(c, lvl, dd, float(ivc), cm)
    cc2 = st.columns([1.2, 1])
    with cc2[0]:
        st.plotly_chart(attribution_chart(att), key=_k("att"), **FULL)
    with cc2[1]:
        net = att.attrs["net"]
        st.metric("Net P&L (one lot)", inr(net), f"{net / c.cost * 100:+.0f}% of premium", delta_color="normal")
        st.metric("Premium then", f"{att.attrs['value']:,.1f}", f"{att.attrs['value'] - c.prem:+,.1f} vs entry", delta_color="off")
        st.caption("Delta = the index move × delta. Gamma = extra gain/loss because delta itself changes. Theta = time passing. Vega = IV change. 'Other' is the small remainder of the maths.")


def _ta_tab(ta, d, proxy):
    if not ta["ok"]:
        st.warning(ta.get("reason", "Technical analysis unavailable."))
        return
    st.markdown(f"**Technical score {ta['score']:+.0f} / 100 → {ta['bias']}** (as of {ta['asof']:%d %b %Y}, daily candles). Each rule scores points; unavailable rules are left out and the score is rescaled.")
    fig, vsrc = ta_chart(ta, d, proxy)
    st.plotly_chart(fig, key=_k("ta"), **FULL)
    tb = pd.DataFrame(ta["rules"])
    st.dataframe(tb, hide_index=True, **FULL)
    if not ta["volume"]["reliable"]:
        ui.readrow("amber", "Volume could not be used: Yahoo reports no volume for the index and the ETF proxy was unavailable. The score ignores volume.")
    else:
        st.caption(f"Volume source: {ta['volume']['source']}.")
    fib = ta.get("fib")
    if fib:
        st.markdown("**Fibonacci levels of the last swing** (" + ("up-move: pullback supports" if fib["up"] else "down-move: bounce resistances") + ")")
        fl = pd.DataFrame([dict(Level=f"{r * 100:.1f}%", Price=round(p)) for r, p in fib["levels"].items()] +
                          [dict(Level=f"Extension {e * 100:.1f}%", Price=round(p)) for e, p in fib["targets"].items()])
        st.dataframe(fl, hide_index=True, **FULL)
    st.caption("Indicators describe the past. They suggest direction and levels, not certainty.")


def _sent_tab(sent, comb, S):
    if not sent["ok"]:
        st.warning(sent.get("reason", "No headlines."))
        return
    m = st.columns(3)
    m[0].metric("News score", f"{sent['news']:+.0f}" if sent["news"] is not None else "n/a", f"{sent['n_news']} headlines", delta_color="off")
    m[1].metric("Expert / analyst score", f"{sent['expert']:+.0f}" if sent["expert"] is not None else "n/a", f"{sent['n_expert']} headlines", delta_color="off")
    m[2].metric("Combined sentiment", f"{sent['combined']:+.0f}", "60% news, 40% experts", delta_color="off")
    t = sent["table"].copy()
    t["Score"] = t["Score"].round(2)
    st.dataframe(t, hide_index=True, **FULL)
    st.info(f"**Combined with technicals ({S['wta'] * 100:.0f}% technical / {(1 - S['wta']) * 100:.0f}% news):** {comb['direction']} · {comb['conviction']} conviction"
            + (f" · bias {comb['bias']:+.0f}" if comb["bias"] is not None else ""))
    st.caption("This reads headlines from Google News with a finance-adjusted VADER word list. It cannot hear TV experts or read tone, sarcasm or context: 'expert' here means headlines that quote analysts, "
               "brokerages or technical views. Treat it as a mood gauge and read the headlines yourself.")
