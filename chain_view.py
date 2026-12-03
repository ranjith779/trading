"""chain_view.py - option chain table, open-interest charts, build-up classification and plain-language reading.

Works on the DataFrame from engine.option_chain (columns: Expiry, Strike, CE_OI, CE_chgOI, CE_IV, CE_LTP, CE_chg, CE_vol, PE_...).
"""
import datetime as dt

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import ui

GREEN, RED, GREY = "#2da44e", "#e5534b", "#8b949e"

def _fix(d):
    d = d.copy()
    for c in ("CE_chg", "PE_chg", "CE_vol", "PE_vol"):
        if c not in d:
            d[c] = 0
    return d.sort_values("Strike").reset_index(drop=True)


def sort_expiries(exps):
    def key(x):
        try:
            return dt.datetime.strptime(x, "%d-%b-%Y")
        except Exception:
            return dt.datetime.max
    return sorted(exps, key=key)


def atm_of(d, spot):
    return float(d.Strike.iloc[(d.Strike - spot).abs().argmin()])


def window(d, spot, n):
    k = atm_of(d, spot)
    i = int((d.Strike - k).abs().argmin())
    return d.iloc[max(i - n, 0): i + n + 1]


def summary(d, spot):
    """PCR (OI and change in OI), max pain, walls, ATM IV, totals."""
    d = _fix(d)
    ce, pe = d.CE_OI.sum(), d.PE_OI.sum()
    ks = d.Strike.values
    pain = np.array([(np.clip(k - ks, 0, None) * d.CE_OI.values).sum() + (np.clip(ks - k, 0, None) * d.PE_OI.values).sum() for k in ks])
    k0 = atm_of(d, spot)
    r = d[d.Strike == k0].iloc[0]
    ivs = [x for x in (r.CE_IV, r.PE_IV) if x and x > 0]
    return dict(ce=float(ce), pe=float(pe), pcr=float(pe / max(ce, 1)), pcr_chg=float(d.PE_chgOI.sum() / abs(d.CE_chgOI.sum())) if d.CE_chgOI.sum() else None,
                max_pain=float(ks[pain.argmin()]), call_wall=float(d.loc[d.CE_OI.idxmax(), "Strike"]), put_wall=float(d.loc[d.PE_OI.idxmax(), "Strike"]),
                atm=k0, atm_iv=float(np.mean(ivs)) if ivs else None, pain_curve=pd.Series(pain, index=ks))


def table(d, spot, n):
    """NSE-style chain: Calls | Strike | Puts for n strikes either side of ATM."""
    w = window(_fix(d), spot, n)
    k0 = atm_of(w, spot)
    out = pd.DataFrame({
        "Call OI": w.CE_OI.values, "Call ΔOI": w.CE_chgOI.values, "Call vol": w.CE_vol.values, "Call IV %": w.CE_IV.values, "Call LTP": w.CE_LTP.values,
        "Strike": w.Strike.values,
        "Put LTP": w.PE_LTP.values, "Put IV %": w.PE_IV.values, "Put vol": w.PE_vol.values, "Put ΔOI": w.PE_chgOI.values, "Put OI": w.PE_OI.values})
    out.insert(6, "", np.where(out.Strike == k0, "◀ ATM ▶", np.where(out.Strike < spot, "calls ITM", "puts ITM")))
    return out


def classify(oi_chg, px_chg):
    if oi_chg > 0 and px_chg >= 0:
        return "Long build-up"
    if oi_chg > 0 and px_chg < 0:
        return "Short build-up (writing)"
    if oi_chg < 0 and px_chg > 0:
        return "Short covering"
    if oi_chg < 0 and px_chg <= 0:
        return "Long unwinding"
    return "No change"


def reading(side, label):
    """What a build-up type usually suggests about the market's view."""
    table_ = {("CALL", "Short build-up (writing)"): ("Bearish / resistance", "red"), ("CALL", "Long build-up"): ("Bullish", "green"),
              ("CALL", "Short covering"): ("Bullish (shorts exiting)", "green"), ("CALL", "Long unwinding"): ("Bearish (longs exiting)", "red"),
              ("PUT", "Short build-up (writing)"): ("Bullish / support", "green"), ("PUT", "Long build-up"): ("Bearish", "red"),
              ("PUT", "Short covering"): ("Bearish (support leaving)", "red"), ("PUT", "Long unwinding"): ("Bullish (hedges exiting)", "green")}
    return table_.get((side, label), ("Neutral", "grey"))


def buildup(d, spot, top=6, n=15):
    """Strikes with the biggest fresh OI changes, classified by what price did."""
    w = window(_fix(d), spot, n)
    rows = []
    for side, oi, ch, px in (("CALL", "CE_OI", "CE_chgOI", "CE_chg"), ("PUT", "PE_OI", "PE_chgOI", "PE_chg")):
        x = w.assign(abs_=w[ch].abs()).nlargest(top, "abs_")
        for _, r in x.iterrows():
            lab = classify(r[ch], r[px])
            rows.append({"Side": side, "Strike": int(r.Strike), "OI": int(r[oi]), "Change in OI": int(r[ch]), "Option price change": round(float(r[px]), 2),
                         "Type": lab, "Usually read as": reading(side, lab)[0]})
    return pd.DataFrame(rows)


# ───────────────────────── charts ─────────────────────────
def _layout(fig, h=380, title=None):
    fig.update_layout(height=h, margin=dict(l=0, r=0, t=34 if title else 10, b=0), title=title, hovermode="x unified", legend=dict(orientation="h", y=1.08))
    return fig


def oi_fig(d, spot, n, s):
    w = window(_fix(d), spot, n)
    fig = go.Figure()
    fig.add_bar(x=w.Strike, y=w.CE_OI, name="Call OI (resistance)", marker_color=RED)
    fig.add_bar(x=w.Strike, y=w.PE_OI, name="Put OI (support)", marker_color=GREEN)
    fig.add_vline(x=spot, line_dash="dot", annotation_text=f"Spot {spot:,.0f}")
    for lab, k in (("Call wall", s["call_wall"]), ("Put wall", s["put_wall"])):
        if w.Strike.min() <= k <= w.Strike.max():
            fig.add_vline(x=k, line_color=RED if "Call" in lab else GREEN, line_width=1, opacity=0.5)
    fig.update_xaxes(type="category" if len(w) < 45 else "linear")
    return _layout(fig, 400)


def chg_fig(d, spot, n):
    w = window(_fix(d), spot, n)
    fig = go.Figure()
    fig.add_bar(x=w.Strike, y=w.CE_chgOI, name="Call ΔOI", marker_color=RED)
    fig.add_bar(x=w.Strike, y=w.PE_chgOI, name="Put ΔOI", marker_color=GREEN)
    fig.add_vline(x=spot, line_dash="dot")
    fig.update_xaxes(type="category" if len(w) < 45 else "linear")
    return _layout(fig, 380)


def pain_fig(s, spot):
    pc = s["pain_curve"]
    fig = go.Figure(go.Scatter(x=pc.index, y=pc.values, mode="lines", line=dict(color="#8957e5")))
    fig.add_vline(x=s["max_pain"], line_color="#8957e5", annotation_text=f"Max pain {s['max_pain']:,.0f}")
    fig.add_vline(x=spot, line_dash="dot", annotation_text=f"Spot {spot:,.0f}", annotation_position="bottom right")
    fig.update_xaxes(range=[spot * 0.92, spot * 1.08])
    return _layout(fig, 320)


def iv_fig(d, spot, n):
    w = window(_fix(d), spot, n)
    w = w[(w.CE_IV > 0) | (w.PE_IV > 0)]
    fig = go.Figure()
    fig.add_scatter(x=w.Strike, y=w.CE_IV.where(w.CE_IV > 0), name="Call IV %", line=dict(color=RED))
    fig.add_scatter(x=w.Strike, y=w.PE_IV.where(w.PE_IV > 0), name="Put IV %", line=dict(color=GREEN))
    fig.add_vline(x=spot, line_dash="dot")
    return _layout(fig, 320)


# ───────────────────────── plain-language reading ─────────────────────────
def read_chain(d, spot, s):
    """List of (colour, text) lines. Descriptions of what the data says, not predictions."""
    out = []
    p = s["pcr"]
    if p >= 1.3:
        out.append(("green", f"Put/Call ratio **{p:.2f}**: far more put than call open interest. Put writers are defending the market (supportive), but very high readings can mean over-crowded bullishness."))
    elif p <= 0.7:
        out.append(("red", f"Put/Call ratio **{p:.2f}**: call open interest dominates, so call writers are capping upside (resistance). Very low readings can also mean the market is oversold."))
    else:
        out.append(("amber", f"Put/Call ratio **{p:.2f}**: balanced. No strong lean from the open-interest totals."))
    lo, hi = s["put_wall"], s["call_wall"]
    if lo < hi:
        pos = (spot - lo) / (hi - lo) * 100
        out.append(("amber", f"Writers' range: biggest put OI at **{lo:,.0f}** (support) and biggest call OI at **{hi:,.0f}** (resistance). Spot is {pos:.0f}% of the way from support to resistance."
                             + (" Spot is outside this range, so one wall has been breached." if not 0 <= pos <= 100 else "")))
    gap = s["max_pain"] - spot
    out.append(("amber", f"Max pain is **{s['max_pain']:,.0f}** ({gap:+,.0f} points from spot). It is the level where option buyers lose the most at expiry. Its pull is weak until the last few days."))
    bu = buildup(d, spot, 1)
    for _, r in bu.iterrows():
        col = reading(r.Side, r.Type)[1]
        out.append((col if col != "grey" else "amber", f"Biggest fresh {r.Side.lower()} activity: **{r.Strike:,} {r.Side[0]}E**, OI {r['Change in OI']:+,} ({r.Type.lower()}). Usually read as: {r['Usually read as'].lower()}."))
    if s["atm_iv"]:
        out.append(("amber", f"At-the-money IV is **{s['atm_iv']:.1f}%**. Compare it with the IV percentile on the Option analysis page before buying."))
    return out


def instructions_when_blocked():
    st.info("The live chain could not be loaded (NSE often blocks scripts). Easy fix: open nseindia.com/option-chain, choose BANKNIFTY and the expiry, "
            "press the Download (.csv) button, then upload that file in the sidebar under Option chain upload.")


# ───────────────────────── the page ─────────────────────────
def render(chain_fn, symbol, index, goto_coach=None, key="oc"):
    """chain_fn(symbol, index) -> (df, spot, expiries) | None. goto_coach(kind, strike, ltp, spot, expiry_str) is a button callback."""
    ch = chain_fn(symbol, index)
    ui.health("NSE option chain", bool(ch), symbol)
    if not ch:
        instructions_when_blocked()
        return
    df, spot, exps = ch
    df = _fix(df)
    exps = sort_expiries(exps or list(df.Expiry.dropna().unique()))
    c = st.columns([1.4, 1.2, 1.2, 1.2])
    exp = c[0].selectbox("Expiry", exps, key=f"{key}_exp", help="Nearest monthly expiry first")
    n = c[1].slider("Strikes each side of ATM", 4, 30, 12, key=f"{key}_n")
    auto = c[2].toggle("Auto-refresh (60 s)", False, key=f"{key}_auto", help="Re-reads the NSE chain every minute. NSE may rate-limit very frequent requests.")
    c[3].markdown(f"<div style='padding-top:1.6rem'>{ui.chip('Spot ' + format(spot, ',.0f'), 'grey')}</div>", unsafe_allow_html=True)

    def body():
        got = chain_fn(symbol, index) or ch
        d0, sp, _ = got
        d = _fix(d0[d0.Expiry == exp] if "Expiry" in d0 and (d0.Expiry == exp).any() else d0)
        if d.empty:
            st.warning("No rows for this expiry.")
            return
        sp = sp or spot
        s = summary(d, sp)
        m = st.columns(6)
        m[0].metric("Put/Call ratio (OI)", f"{s['pcr']:.2f}", help="Total put OI divided by total call OI. Above 1.3 = put heavy (supportive), below 0.7 = call heavy (resistance).")
        m[1].metric("Max pain", f"{s['max_pain']:,.0f}", f"{s['max_pain'] - sp:+,.0f} vs spot", delta_color="off",
                    help="Strike where option buyers collectively lose the most at expiry.")
        m[2].metric("Resistance (call wall)", f"{s['call_wall']:,.0f}", help="Strike with the highest call open interest.")
        m[3].metric("Support (put wall)", f"{s['put_wall']:,.0f}", help="Strike with the highest put open interest.")
        m[4].metric("ATM IV", f"{s['atm_iv']:.1f}%" if s["atm_iv"] else "-", help="Implied volatility of the at-the-money strike.")
        m[5].metric("Total OI (calls | puts)", f"{s['ce'] / 1e5:,.1f}L | {s['pe'] / 1e5:,.1f}L")
        with st.expander("📖 What the chain says right now (plain language)", expanded=True):
            for colour, text in read_chain(d, sp, s):
                ui.readrow(colour, text)
            st.caption("This describes positioning, it does not predict direction. Option writers can and do lose, especially on news days.")
        t1, t2, t3, t4 = st.tabs(["🧾 Option chain", "📊 Open interest", "🔄 Fresh OI & build-up", "🎯 Max pain & IV"])
        with t1:
            tb = table(d, sp, n)
            mx = float(max(tb["Call OI"].max(), tb["Put OI"].max(), 1))
            st.dataframe(tb, hide_index=True, height=min(60 + 35 * len(tb), 760), column_config={
                "Call OI": st.column_config.ProgressColumn("Call OI", min_value=0, max_value=mx, format="%d"),
                "Put OI": st.column_config.ProgressColumn("Put OI", min_value=0, max_value=mx, format="%d"),
                "Call ΔOI": st.column_config.NumberColumn("Call ΔOI", format="%+d"), "Put ΔOI": st.column_config.NumberColumn("Put ΔOI", format="%+d"),
                "Strike": st.column_config.NumberColumn("Strike", format="%d"),
                "Call LTP": st.column_config.NumberColumn("Call LTP", format="%.1f"), "Put LTP": st.column_config.NumberColumn("Put LTP", format="%.1f")})
            st.caption("ΔOI is the change since the previous close. Bars show open interest. 'calls ITM' strikes are below spot, 'puts ITM' strikes above.")
            if goto_coach:
                q = st.columns([1, 1, 2])
                side = q[0].radio("Side", ["CALL", "PUT"], horizontal=True, key=f"{key}_side")
                ks = list(tb.Strike.astype(int))
                k0 = int(atm_of(d, sp))
                strike = q[1].selectbox("Strike", ks, index=ks.index(k0) if k0 in ks else 0, key=f"{key}_strike")
                row = tb[tb.Strike == strike].iloc[0]
                ltp = float(row["Call LTP"] if side == "CALL" else row["Put LTP"])
                q[2].markdown("&nbsp;")
                q[2].button(f"Open {strike} {side[0]}E (LTP {ltp:,.1f}) in Position coach", on_click=goto_coach, args=(side, strike, ltp, sp, exp), key=f"{key}_go")
        with t2:
            st.plotly_chart(oi_fig(d, sp, n, s), key=f"{key}_oi")
            st.caption("Red bars are call open interest (sellers cap the market there); green bars are put open interest (sellers defend it).")
        with t3:
            st.plotly_chart(chg_fig(d, sp, n), key=f"{key}_chg")
            bt = buildup(d, sp)
            if bt.empty:
                st.info("No change-in-OI data in this chain.")
            else:
                st.dataframe(bt, hide_index=True)
                st.caption("Long build-up: OI up and price up. Short build-up: OI up and price down (writers selling). Short covering: OI down and price up. "
                           "Long unwinding: OI down and price down. Put writing is usually read as bullish, call writing as bearish.")
        with t4:
            a, b = st.columns(2)
            a.markdown("**Max pain curve** (lower = less total payout at that expiry level)")
            a.plotly_chart(pain_fig(s, sp), key=f"{key}_pain")
            b.markdown("**IV smile** (implied volatility by strike)")
            b.plotly_chart(iv_fig(d, sp, 25), key=f"{key}_iv")
        st.caption(f"Chain updated {ui.now_ist():%H:%M:%S} IST · source: NSE (or your uploaded CSV). Data can be delayed or incomplete.")

    deco = getattr(st, "fragment", None)
    if deco is not None and auto:
        deco(run_every=60)(body)()
    else:
        body()
