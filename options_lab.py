"""options_lab.py - option analytics (Black-Scholes estimates). All premiums are ESTIMATES; confirm on your broker's chain."""
import math
from datetime import date

import numpy as np
import pandas as pd
import plotly.graph_objects as go

RATE = 0.065
_erf = np.vectorize(math.erf)


def _cdf(x):
    return 0.5 * (1 + _erf(np.asarray(x, dtype=float) / math.sqrt(2)))


def _pdf(x):
    return np.exp(-np.square(x) / 2) / math.sqrt(2 * math.pi)


def price(spot, k, t, vol, kind):
    """Vectorised Black-Scholes price (spot may be an array). At t<=0 returns intrinsic value."""
    spot = np.asarray(spot, dtype=float)
    if t <= 1e-6:
        return np.maximum(spot - k, 0) if kind == "CALL" else np.maximum(k - spot, 0)
    d1 = (np.log(spot / k) + (RATE + vol ** 2 / 2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    if kind == "CALL":
        return spot * _cdf(d1) - k * math.exp(-RATE * t) * _cdf(d2)
    return k * math.exp(-RATE * t) * _cdf(-d2) - spot * _cdf(-d1)


def greeks(spot, k, t, vol, kind):
    """delta, gamma, theta (per day), vega (per 1 vol point) for one option."""
    t = max(t, 1 / 365)
    d1 = (math.log(spot / k) + (RATE + vol ** 2 / 2) * t) / (vol * math.sqrt(t))
    d2 = d1 - vol * math.sqrt(t)
    pdf = float(_pdf(d1))
    delta = float(_cdf(d1)) if kind == "CALL" else float(_cdf(d1)) - 1
    gamma = pdf / (spot * vol * math.sqrt(t))
    base = -spot * pdf * vol / (2 * math.sqrt(t))
    theta = (base - RATE * k * math.exp(-RATE * t) * float(_cdf(d2))) if kind == "CALL" else (base + RATE * k * math.exp(-RATE * t) * float(_cdf(-d2)))
    return dict(delta=delta, gamma=gamma, theta=theta / 365, vega=spot * pdf * math.sqrt(t) / 100)


# ───────── strategies (debit only, suitable for small accounts) ─────────
STRATEGIES = {
    "Long Call": [("CALL", 1, 0)],
    "Long Put": [("PUT", 1, 0)],
    "Bull Call Spread": [("CALL", 1, 0), ("CALL", -1, 2)],
    "Bear Put Spread": [("PUT", 1, 0), ("PUT", -1, -2)],
    "Long Straddle": [("CALL", 1, 0), ("PUT", 1, 0)],
    "Long Strangle": [("CALL", 1, 2), ("PUT", 1, -2)],
}
SIGNAL_TO_STRATEGY = {"CALL": "Long Call", "PUT": "Long Put", "STRADDLE": "Long Straddle"}   # NONE = no setup, never a default direction
TREND_TO_STUDY_STRATEGY = {"UP": "Long Call", "DOWN": "Long Put"}                               # study-only default when there is no setup


def default_strategy(info):
    """Strategy pre-selected in the UI. A real signal maps to its strategy; with NO signal the trend decides (study only), never a blind Long Call."""
    s = SIGNAL_TO_STRATEGY.get(info.get("signal"))
    return s or TREND_TO_STUDY_STRATEGY.get(info.get("trend"), "Long Straddle")


def default_step(spot):
    return 5 if spot < 500 else 10 if spot < 1000 else 20 if spot < 2500 else 50 if spot < 10000 else 100


def build_legs(name, spot, t, vol, step=None):
    step = step or default_step(spot)
    atm = round(spot / step) * step
    legs = []
    for kind, side, off in STRATEGIES[name]:
        k = atm + off * step
        legs.append(dict(kind=kind, side=side, strike=float(k), prem=round(float(price(spot, k, t, vol, kind)), 2)))
    return legs


def net_debit(legs):
    return sum(l["side"] * l["prem"] for l in legs)


def pnl_expiry(legs, S, qty):
    S = np.asarray(S, dtype=float)
    return sum(l["side"] * (np.maximum(S - l["strike"], 0) if l["kind"] == "CALL" else np.maximum(l["strike"] - S, 0) - 0) * qty
               - l["side"] * l["prem"] * qty for l in legs)


def pnl_at(legs, S, t, vol, qty):
    return sum(l["side"] * (price(S, l["strike"], t, vol, l["kind"]) - l["prem"]) * qty for l in legs)


def mark_value(legs, spot, t, vol):
    """Current net value of the position per unit (same sign convention as net_debit)."""
    return float(sum(l["side"] * price(spot, l["strike"], t, vol, l["kind"]) for l in legs))


def net_greeks(legs, spot, t, vol, qty):
    tot = dict(delta=0.0, gamma=0.0, theta=0.0, vega=0.0)
    for l in legs:
        g = greeks(spot, l["strike"], t, vol, l["kind"])
        for k in tot:
            tot[k] += l["side"] * g[k] * qty
    return tot


def summary(legs, spot, t, vol, qty, sims=20000, seed=7):
    """Max loss/profit, breakevens, probability of profit and expected value at expiry (lognormal, risk-neutral drift)."""
    grid = np.linspace(0, spot * 1.6, 3201)
    pl = pnl_expiry(legs, grid, qty)
    be = [round(float(grid[i]), 2) for i in range(1, len(grid)) if pl[i - 1] < 0 <= pl[i] or pl[i - 1] > 0 >= pl[i]]
    rng = np.random.default_rng(seed)
    st_ = spot * np.exp((RATE - vol ** 2 / 2) * t + vol * math.sqrt(max(t, 1e-6)) * rng.standard_normal(sims))
    sim = pnl_expiry(legs, st_, qty)
    open_ended = pl[-1] > pl[-100] + 1e-6
    return dict(max_loss=float(pl.min()), max_profit=None if open_ended else float(pl.max()), breakevens=sorted(set(be)),
                pop=float((sim > 0).mean() * 100), ev=float(sim.mean()))


# ───────── IV (historical-volatility proxy, plus live IV when the NSE chain is reachable) ─────────
def hv_series(close, n=30):
    return (np.log(close / close.shift()).rolling(n).std() * math.sqrt(252) * 100).dropna()


def iv_rank(close, live_iv=None):
    """Percentile of current vol (live ATM IV if given, else 30d HV) within its 1-year range of 30d HV."""
    hv = hv_series(close)
    cur = live_iv if live_iv else float(hv.iloc[-1])
    return cur, float((hv < cur).mean() * 100), hv


def iv_regime(pct):
    if pct < 35:
        return "Low: options are cheap relative to the stock's own history. Favourable for buying."
    if pct < 65:
        return "Normal: buying is fine, but prefer spreads if premium looks expensive."
    return "High: premiums are expensive and IV crush is a risk. Prefer spreads or wait."


# ───────── charts ─────────
def payoff_chart(legs, spot, t, vol, qty, title=""):
    S = np.linspace(spot * 0.8, spot * 1.2, 241)
    fig = go.Figure()
    for frac, name, dash in [(0.5, "Halfway to expiry", "dot"), (0.15, "Near expiry", "dash")]:
        fig.add_scatter(x=S, y=pnl_at(legs, S, t * frac, vol, qty), name=name, line=dict(dash=dash, width=1.5, color="#8b949e"))
    fig.add_scatter(x=S, y=pnl_at(legs, S, t, vol, qty), name="Today (T+0)", line=dict(width=2, color="#1f6feb"))
    y = pnl_expiry(legs, S, qty)
    fig.add_scatter(x=S, y=y, name="At expiry", line=dict(width=3, color="#2da44e"))
    fig.add_scatter(x=S, y=np.where(y >= 0, y, 0), fill="tozeroy", mode="none", fillcolor="rgba(45,164,78,0.15)", showlegend=False)
    fig.add_scatter(x=S, y=np.where(y < 0, y, 0), fill="tozeroy", mode="none", fillcolor="rgba(229,83,75,0.15)", showlegend=False)
    fig.add_hline(y=0, line_color="gray")
    fig.add_vline(x=spot, line_dash="dot", annotation_text=f"Spot {spot:,.1f}")
    fig.update_layout(height=430, margin=dict(l=0, r=0, t=30, b=0), title=title, xaxis_title="Stock price", yaxis_title="Profit / loss (Rs)",
                      legend=dict(orientation="h", y=-0.2))
    return fig


def heatmap(legs, spot, t, vol, qty):
    S = np.linspace(spot * 0.9, spot * 1.1, 21)
    days = np.unique(np.linspace(int(t * 365), 0, 8).astype(int))[::-1]
    z = np.array([pnl_at(legs, S, d / 365, vol, qty) for d in days])
    fig = go.Figure(go.Heatmap(z=z, x=[f"{s:,.0f}" for s in S], y=[f"{d} d left" for d in days], zmid=0, colorscale="RdYlGn",
                               text=np.round(z).astype(int), texttemplate="%{text}", textfont=dict(size=9),
                               colorbar=dict(title="Rs")))
    fig.update_layout(height=360, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Stock price", yaxis_title="Time to expiry")
    return fig


def iv_shock_chart(legs, spot, t, vol, qty):
    shifts = np.arange(-10, 11, 2)
    fig = go.Figure(go.Bar(x=[f"{s:+d}" for s in shifts], y=[float(pnl_at(legs, spot, t, max(vol + s / 100, 0.05), qty)) for s in shifts],
                           marker_color=["#e5534b" if s < 0 else "#2da44e" for s in shifts]))
    fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), xaxis_title="Change in IV (vol points), stock unchanged", yaxis_title="P&L today (Rs)")
    return fig


def hv_chart(hv, current):
    fig = go.Figure(go.Scatter(x=hv.index, y=hv.values, line=dict(color="#1f6feb"), name="30-day volatility %"))
    fig.add_hline(y=current, line_dash="dot", annotation_text=f"Current {current:.1f}%")
    fig.update_layout(height=280, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="%")
    return fig


def scenario_table(legs, spot, t, vol, qty):
    rows = []
    for mv in (-10, -5, -2, 0, 2, 5, 10):
        r = {"Stock move": f"{mv:+d}%", "Price": round(spot * (1 + mv / 100), 1)}
        for label, f in (("In 1 week", 7 / 365), ("At expiry", t)):
            tt = max(t - f, 0) if label == "In 1 week" else 0
            r[label] = int(round(float(pnl_at(legs, spot * (1 + mv / 100), tt, vol, qty))))
        rows.append(r)
    return pd.DataFrame(rows)


def monthly_expiries(n=4, today=None):
    """Next monthly NSE expiries: last Tuesday of the month (if that day is a holiday NSE moves it earlier; check the exchange calendar)."""
    import calendar
    today = today or date.today()
    out, y, m = [], today.year, today.month
    while len(out) < n:
        last = calendar.monthrange(y, m)[1]
        d = date(y, m, last)
        d = d - pd.Timedelta(days=(d.weekday() - 1) % 7)
        d = d.date() if hasattr(d, "date") else d
        if (d - today).days >= 3:
            out.append(d)
        m, y = (1, y + 1) if m == 12 else (m + 1, y)
    return out
