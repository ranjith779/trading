"""position_coach.py - "Position Coach" page: understand an option you hold, and check whether a strike fits your view.

Built on options_lab.py (Black-Scholes estimates). Everything here is an ESTIMATE; confirm premiums on your broker's chain.
Wire-up in app.py (one line each):
    from position_coach import render_position_coach
    render_position_coach()          # call it inside a page / tab / sidebar branch
"""
from datetime import date, timedelta

import numpy as np
import pandas as pd

import options_lab as L


def _px(S, k, t, vol, kind):
    return float(L.price(S, k, t, vol, kind))


# ───────────────────────── solvers ─────────────────────────
def implied_vol(spot, k, t, ltp, kind):
    """IV (decimal) that makes the model price equal the market price (LTP). None if it cannot be solved."""
    t = max(t, 1 / 365)
    intrinsic = max(spot - k, 0) if kind == "CALL" else max(k - spot, 0)
    if ltp < intrinsic or _px(spot, k, t, 2.5, kind) < ltp:
        return None
    lo, hi = 0.03, 2.5
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if _px(spot, k, t, mid, kind) < ltp else (lo, mid)
    return (lo + hi) / 2


def spot_for_value(kind, k, t, vol, value):
    """Index level at which the option is worth `value` (used to turn a premium stop/target into an index level)."""
    lo, hi = k * 0.6, k * 1.4
    for _ in range(60):
        mid = (lo + hi) / 2
        if (_px(mid, k, t, vol, kind) < value) == (kind == "CALL"):
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


# ───────────────────────── your position ─────────────────────────
def analyse_position(kind, strike, paid, ltp, lot, lots, spot, expiry, iv=None, today=None):
    today = today or date.today()
    days = max((expiry - today).days, 0)
    t = max(days, 1) / 365
    iv_mkt = implied_vol(spot, strike, t, ltp, kind)
    vol = iv if iv else (iv_mkt or 0.18)
    qty = int(lot * lots)
    legs = [dict(kind=kind, side=1, strike=float(strike), prem=float(paid))]
    g = L.greeks(spot, strike, t, vol, kind)
    be = strike + paid if kind == "CALL" else strike - paid
    s = L.summary(legs, spot, t, vol, qty)
    return dict(kind=kind, strike=strike, paid=paid, ltp=ltp, qty=qty, lots=lots, spot=spot, days=days, t=t, vol=vol, iv_from_ltp=iv_mkt,
                legs=legs, cost=paid * qty, pnl=(ltp - paid) * qty, breakeven=be, be_dist=be - spot, max_loss=paid * qty,
                moneyness=("ITM" if (spot > strike if kind == "CALL" else spot < strike) else "OTM"), dist_strike=strike - spot,
                delta=g["delta"], gamma=g["gamma"], theta_day=g["theta"] * qty, vega_pt=g["vega"] * qty, pop=s["pop"], ev=s["ev"])


def expiry_table(r, levels):
    rows = []
    for S in levels:
        v = max(S - r["strike"], 0) if r["kind"] == "CALL" else max(r["strike"] - S, 0)
        rows.append({"Index at expiry": int(S), "Option value": round(v, 1), "P&L (Rs)": int(round((v - r["paid"]) * r["qty"])),
                     "P&L %": round((v / r["paid"] - 1) * 100, 1)})
    return pd.DataFrame(rows)


def what_if_table(r, moves=(-3, -2, -1, 0, 1, 2, 3), after_days=(0, 1, 3, 7)):
    """P&L (Rs) if the index moves X% after N days. Full Black-Scholes, so it includes gamma, time decay and the IV that matches your LTP."""
    rows = []
    for mv in moves:
        S = r["spot"] * (1 + mv / 100)
        row = {"Index move": f"{mv:+d}%", "Index": int(round(S))}
        for d in after_days:
            t = max(r["days"] - d, 0) / 365
            row["Now" if d == 0 else f"After {d}d"] = int(round(float(L.pnl_at(r["legs"], S, t, r["vol"], r["qty"]))))
        rows.append(row)
    return pd.DataFrame(rows)


def level_table(r, levels, after=3):
    """Option value and P&L if the index sits at each named chart level `after` days from now."""
    t = max(r["days"] - after, 0) / 365
    rows = []
    for name, S in levels:
        v = _px(S, r["strike"], t, r["vol"], r["kind"])
        rows.append({"Chart level": name, "Index": int(S), f"Option value (+{after}d)": round(v, 1),
                     "P&L (Rs)": int(round((v - r["paid"]) * r["qty"]))})
    return pd.DataFrame(rows)


def exit_levels(r, stop_pct=35, target_pct=75, after=1):
    """Index levels at which the option hits the premium stop / target (estimated, `after` days from now)."""
    t = max(r["days"] - after, 0) / 365
    stop_v, tgt_v = r["paid"] * (1 - stop_pct / 100), r["paid"] * (1 + target_pct / 100)
    return dict(stop_prem=stop_v, target_prem=tgt_v, stop_index=spot_for_value(r["kind"], r["strike"], t, r["vol"], stop_v),
                target_index=spot_for_value(r["kind"], r["strike"], t, r["vol"], tgt_v), loss_at_stop=(r["paid"] - stop_v) * r["qty"],
                gain_at_target=(tgt_v - r["paid"]) * r["qty"])


def thesis_check(kind, spot, up, down):
    """Chart-trigger status for the position. up = bullish trigger, down = bearish trigger."""
    if kind == "CALL":
        if spot >= up:
            return "CONFIRMED", f"Index is above {up:,.0f}: the call thesis has its trigger."
        if spot <= down:
            return "BROKEN", f"Index is below {down:,.0f}: the call thesis is weak. Decide your exit before hoping."
    else:
        if spot <= down:
            return "CONFIRMED", f"Index is below {down:,.0f}: the put thesis has its trigger."
        if spot >= up:
            return "BROKEN", f"Index is above {up:,.0f}: the put thesis is weak. Decide your exit before hoping."
    return "WAITING", f"Index is between {down:,.0f} and {up:,.0f}: no clear direction yet, and time decay keeps running."


# ───────────────────────── "did I choose the right strike?" ─────────────────────────
def strike_compare(kind, spot, days, iv, target, lot, offsets=(-5, -3, -1, 0, 1, 2, 3, 5, 8)):
    """Compare strikes around ATM for YOUR target level. Premiums are model estimates (type real ones into your broker to confirm)."""
    step = L.default_step(spot)
    atm = round(spot / step) * step
    t = max(days, 1) / 365
    sgn = 1 if kind == "CALL" else -1
    rows = []
    for off in offsets:
        k = float(atm + sgn * off * step)
        prem = _px(spot, k, t, iv, kind)
        if prem <= 0.5:
            continue
        g = L.greeks(spot, k, t, iv, kind)
        v_exp = max(target - k, 0) if kind == "CALL" else max(k - target, 0)
        v_mid = _px(target, k, t * 0.5, iv, kind)
        pop = L.summary([dict(kind=kind, side=1, strike=k, prem=round(prem, 2))], spot, t, iv, lot, sims=8000)["pop"]
        be = k + prem if kind == "CALL" else k - prem
        rows.append({"Strike": int(k), "Type": "ITM" if (spot > k if kind == "CALL" else spot < k) else ("ATM" if k == atm else "OTM"),
                     "Est. premium": round(prem, 1), "Cost / lot (Rs)": int(round(prem * lot)), "Breakeven": round(be),
                     "Delta": round(abs(g["delta"]), 2), "Theta / lot / day": int(round(g["theta"] * lot)),
                     "Return if target hit at expiry %": round((v_exp / prem - 1) * 100),
                     "Return if target hit in half the time %": round((v_mid / prem - 1) * 100),
                     "Breakeven beyond target?": "YES (loses even if target hit)" if ((be > target) if kind == "CALL" else (be < target)) else "no",
                     "Model POP %": round(pop)})
    return pd.DataFrame(rows)


# ───────────────────────── plain-language summary ─────────────────────────
def plain_summary(r, lang="English"):
    ce = "CE" if r["kind"] == "CALL" else "PE"
    if lang == "தமிழ்":
        return (f"நீங்கள் {r['strike']:g} {ce} - {r['lots']} lot வாங்கியுள்ளீர்கள் (Rs {r['paid']:,.0f} x {r['qty']} = Rs {r['cost']:,.0f}). "
                f"இதுவே உங்கள் அதிகபட்ச இழப்பு. Expiry breakeven {r['breakeven']:,.0f} (இப்போதைய விலையிலிருந்து {r['be_dist']:+,.0f} points). "
                f"Time decay சுமார் Rs {abs(r['theta_day']):,.0f}/நாள். Expiry-ல் profit வருவதற்கான model நிகழ்தகவு சுமார் {r['pop']:.0f}%.")
    return (f"You hold {r['lots']} lot(s) of {r['strike']:g} {ce}, paid Rs {r['paid']:,.0f} x {r['qty']} = Rs {r['cost']:,.0f}, which is also your maximum loss. "
            f"Expiry breakeven is {r['breakeven']:,.0f} ({r['be_dist']:+,.0f} points from spot). Time decay costs about Rs {abs(r['theta_day']):,.0f} per day. "
            f"The model puts the chance of finishing in profit at about {r['pop']:.0f}%.")


def _ni(col, label, lo, hi, value, step=None, key=None):
    """number_input whose default lives in session_state, so other pages can pre-fill it without Streamlit's default-vs-state warning."""
    import streamlit as st
    st.session_state.setdefault(key, type(lo)(value) if not isinstance(value, bool) else value)
    kw = {"step": step} if step is not None else {}
    return col.number_input(label, lo, hi, key=key, **kw)


def _di(col, label, value, key):
    import streamlit as st
    st.session_state.setdefault(key, value)
    return col.date_input(label, key=key)


# ───────────────────────── Streamlit page ─────────────────────────
def render_position_coach(default_lot=30, default_spot=55450.0, show_title=True):
    import streamlit as st
    if show_title:
        st.subheader("Position Coach")
    step_ = L.default_step(default_spot)
    atm_ = float(round(default_spot / step_) * step_)
    est_ = round(float(L.price(default_spot, atm_, 25 / 365, 0.16, "CALL")), 0)
    st.caption("Understand an option you hold or plan to buy. All numbers are Black-Scholes estimates; verify on your broker's option chain. Not investment advice.")
    lang = st.radio("Language", ["English", "தமிழ்"], horizontal=True, key="pc_lang")

    c = st.columns(4)
    kind = c[0].selectbox("Type", ["CALL", "PUT"], key="pc_kind")
    strike = _ni(c[1], "Strike", 1.0, 1_000_000.0, atm_, float(step_), key="pc_strike")
    paid = _ni(c[2], "Premium paid", 0.05, 100_000.0, max(est_, 1.0), 1.0, key="pc_paid")
    ltp = _ni(c[3], "Current premium (LTP)", 0.05, 100_000.0, max(est_, 1.0), 1.0, key="pc_ltp")
    c = st.columns(4)
    lot = _ni(c[0], "Lot size", 1, 100_000, default_lot, key="pc_lot")
    lots = _ni(c[1], "Lots", 1, 1000, 1, key="pc_lots")
    spot = _ni(c[2], "Index now", 1.0, 1_000_000.0, float(default_spot), 10.0, key="pc_spot")
    exp = _di(c[3], "Expiry", L.monthly_expiries(2)[0], "pc_exp")
    auto_iv = st.checkbox("Back out IV from the current premium (recommended: makes the model match your LTP)", True, key="pc_autoiv")
    iv_in = None if auto_iv else _ni(st, "IV %", 5.0, 150.0, 14.0, 0.5, key="pc_iv") / 100

    r = analyse_position(kind, strike, paid, ltp, int(lot), int(lots), spot, exp, iv_in)
    if r["days"] == 0:
        st.warning("Expiry is today or already past; Greeks and what-if numbers are unreliable.")
    if auto_iv and r["iv_from_ltp"] is None:
        st.warning("Could not match the model to this LTP (premium below intrinsic value or very high). Using 18% IV; untick the box to set IV yourself.")

    st.info(plain_summary(r, lang))
    m = st.columns(5)
    m[0].metric("P&L now (Rs)", f"{r['pnl']:,.0f}")
    m[1].metric("Max loss (Rs)", f"{r['max_loss']:,.0f}")
    m[2].metric("Expiry breakeven", f"{r['breakeven']:,.0f}", f"{r['be_dist']:+,.0f} pts from spot", delta_color="off")
    m[3].metric("Model POP", f"{r['pop']:.0f}%")
    m[4].metric("IV used", f"{r['vol'] * 100:.1f}%")
    g = st.columns(4)
    g[0].metric("Delta", f"{r['delta']:+.2f}", f"Rs {abs(r['delta']) * 100 * r['qty']:,.0f} per 100 pts", delta_color="off")
    g[1].metric("Theta (Rs / day)", f"{r['theta_day']:,.0f}")
    g[2].metric("Vega (Rs / 1 IV pt)", f"{r['vega_pt']:,.0f}")
    g[3].metric(f"{r['moneyness']}", f"{abs(r['dist_strike']):,.0f} pts", "to strike", delta_color="off")

    tabs = st.tabs(["P&L scenarios", "Chart levels & exits", "Is this the right strike?"])

    with tabs[0]:
        st.markdown("**At expiry** (option is worth only its intrinsic value)")
        lv = np.unique(np.round(np.linspace(spot * 0.96, spot * 1.10, 12) / 100) * 100)
        lv = np.unique(np.append(lv, [strike, round(r["breakeven"])]))
        st.dataframe(expiry_table(r, lv), hide_index=True)
        st.markdown("**Before expiry** (index move x days passed; includes time decay and gamma)")
        st.dataframe(what_if_table(r), hide_index=True)
        st.caption("Reading it: a column further right means more days have passed. If a cell stays red when the index is up, time decay is eating the gain.")
        st.plotly_chart(L.payoff_chart(r["legs"], spot, r["t"], r["vol"], r["qty"]))
        st.plotly_chart(L.heatmap(r["legs"], spot, r["t"], r["vol"], r["qty"]))
        st.plotly_chart(L.iv_shock_chart(r["legs"], spot, r["t"], r["vol"], r["qty"]))

    with tabs[1]:
        st.markdown("Type the levels from your own chart reading. Defaults are examples only.")
        cc = st.columns(4)
        sup = _ni(cc[0], "Support", 1.0, 1_000_000.0, float(round(spot * 0.985 / 50) * 50), 50.0, key="pc_sup")
        up = _ni(cc[1], "Bullish trigger", 1.0, 1_000_000.0, float(round(spot * 1.005 / 50) * 50), 50.0, key="pc_up")
        r1 = _ni(cc[2], "Resistance 1", 1.0, 1_000_000.0, float(round(spot * 1.01 / 50) * 50), 50.0, key="pc_r1")
        r2 = _ni(cc[3], "Resistance 2 / 200-DMA", 1.0, 1_000_000.0, float(round(spot * 1.03 / 50) * 50), 50.0, key="pc_r2")
        status, msg = thesis_check(kind, spot, up, sup)
        box = {"CONFIRMED": st.success, "BROKEN": st.error, "WAITING": st.warning}[status]
        box(f"Thesis: {status}. {msg}")
        after = st.slider("Days from now", 0, max(min(r["days"], 20), 1), min(3, max(r["days"], 1)), key="pc_after")
        st.dataframe(level_table(r, [("Support / bearish trigger", sup), ("Now", spot), ("Bullish trigger", up), ("Resistance 1", r1), ("Resistance 2", r2)], after),
                     hide_index=True)
        s1, s2 = st.columns(2)
        stop_pct = _ni(s1, "Premium stop %", 5, 90, 35, key="pc_stop")
        tgt_pct = _ni(s2, "Premium target %", 10, 500, 75, key="pc_tgt")
        e = exit_levels(r, stop_pct, tgt_pct)
        x = st.columns(4)
        x[0].metric("Stop premium", f"{e['stop_prem']:,.0f}", f"-Rs {e['loss_at_stop']:,.0f}", delta_color="off")
        x[1].metric("Index level at stop (~1 day)", f"{e['stop_index']:,.0f}")
        x[2].metric("Target premium", f"{e['target_prem']:,.0f}", f"+Rs {e['gain_at_target']:,.0f}", delta_color="off")
        x[3].metric("Index level at target (~1 day)", f"{e['target_index']:,.0f}")
        st.caption("These index levels turn your premium stop/target into chart levels. They shift with time and IV, so refresh daily.")

    with tabs[2]:
        cc = st.columns(2)
        target = _ni(cc[0], "Where do you expect the index to reach?", 1.0, 1_000_000.0, float(round(spot * 1.025 / 100) * 100), 100.0, key="pc_target")
        cmp_days = _ni(cc[1], "Days left to expiry", 1, 120, max(r["days"], 1), key="pc_cmpdays")
        tbl = strike_compare(kind, spot, int(cmp_days), r["vol"], target, int(lot))
        if tbl.empty:
            st.info("No strikes to compare with these inputs.")
        else:
            st.dataframe(tbl, hide_index=True)
            st.caption("Cheaper is not better: far OTM strikes need a bigger move just to break even (see the 'Breakeven beyond target' column). "
                       "Compare return if the target is hit, theta per day and the model POP together. Premiums are estimates, so confirm on the live chain.")
            st.warning("Checklist before buying: direction, target, time to reach it, breakeven vs target, delta (0.40-0.60 is the balanced zone), and the Rs you can afford to lose.")


if __name__ == "__main__":      # lets you run it alone:  python -m streamlit run position_coach.py
    import streamlit as st
    st.set_page_config(page_title="Position Coach", layout="wide")
    render_position_coach()
