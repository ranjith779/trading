"""AI Swing & Options Trader - 7 pages:
1 Market report · 2 Intraday signals · 3 Stock scanner · 4 Stock analysis · 5 Swing journal · 6 Option analysis · 7 Paper trading
Run:  python -m streamlit run app.py
Educational tool, not investment advice. Option premiums are Black-Scholes estimates; verify on your broker's chain."""
import datetime as dt
import math

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
import yfinance as yf

import engine as E
import ledger as G
import options_lab as L
import options_setup as ops
import footprint as FP
import backtest as BT
import ui
import chain_view as CV
import live_chart as LC
import position_coach as PC
import tp_page as TPP
import bn_lab_page as BNL
import intraday_page as IDP
import swing_page as SWP

st.set_page_config(page_title="Trader Desk", layout="wide", page_icon="📈")
ui.inject_css()
PG_OPT, PG_COACH = "🎯 Option analysis", "🧑‍🏫 Position coach"
PG_TP = "🧭 Trend-pullback strategy"
PG_LAB = "🔭 Trade lab (P/L, Greeks)"
PG_INTRADAY = "⚡ Intraday signals"
PG_SWING = "🌊 Swing strategy"

FULL_PAGES = ["🌐 Market report", PG_INTRADAY, PG_SWING, "🔎 Stock scanner", "🔬 Stock analysis", "📈 Live chart", "🧾 Option chain & OI", PG_TP, PG_LAB, PG_OPT, PG_COACH,
              "📒 Swing journal", "📝 Paper trading"]
BN_PAGES = ["🏠 Dashboard", PG_INTRADAY, PG_SWING, "📈 Live chart", "🧾 Option chain & OI", PG_TP, PG_LAB, "🏦 FII/DII footprint", PG_OPT, PG_COACH, "🧪 Backtest", "📒 Journal & paper"]
INDEX_TICKERS = {"BANKNIFTY": "^NSEBANK", "NIFTY": "^NSEI"}
INDEX_SYMBOLS = {"NIFTY", "BANKNIFTY", "FINNIFTY", "MIDCPNIFTY"}
_EMBED = {"on": False}


def goto(page, **kw):
    """Button callback: jump to a page and pass values through session_state."""
    st.session_state.update(kw)
    st.session_state["page"] = page


def inr(x, d=0):
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"₹{x:,.{d}f}"


def head(title, sub):
    if _EMBED["on"]:
        st.caption(sub)
        return
    st.title(title)
    st.caption(sub)


# ───────────────────────── SIDEBAR ─────────────────────────
with st.sidebar:
    st.markdown("## 📈 Trader Desk")
    _st, _col, _det = ui.market_status()
    st.markdown(f"{ui.chip('Market ' + _st, _col)} <span style='opacity:.7;font-size:.85rem'>{ui.now_ist():%a %d %b, %H:%M} IST</span>", unsafe_allow_html=True)
    mode = st.radio("Mode", ["Bank Nifty only", "All stocks"], key="mode", horizontal=True)
    BN = mode == "Bank Nifty only"
    PAGES = BN_PAGES if BN else FULL_PAGES
    if st.session_state.get("page") not in PAGES:
        st.session_state["page"] = PAGES[0]
    page = st.radio("Go to", PAGES, key="page", label_visibility="collapsed")
    st.divider()
    with st.expander("💰 Capital and costs", expanded=False):
        swing_cap = st.number_input("Swing capital (₹)", 10000, 100_000_000, 200000, 10000)
        opt_cap = st.number_input("Option capital (₹)", 5000, 10_000_000, 10000, 1000)
        if BN:
            st.caption("Bank Nifty lot = 30 units, monthly expiry only (last Tuesday).")
        risk_pct = st.slider("Swing risk per trade (% of capital)", 0.25, 3.0, 1.0, 0.25)
        cost_pct = st.number_input("Swing cost per side (%)", 0.0, 1.0, 0.15, 0.05)
        opt_chg = st.number_input("Option charges per trade (₹)", 0, 500, 40, 5)
        max_days = st.slider("Swing max holding (trading days)", 2, 15, 5)
    with st.expander("📥 Option chain upload (if NSE blocks)", expanded=False):
        st.caption("On nseindia.com/option-chain choose the symbol and expiry, press Download (.csv), then upload it here.")
        up_sym = st.text_input("Symbol", "BANKNIFTY" if BN else "", key="up_sym").upper().strip()
        up_exp = st.date_input("Expiry of the file", dt.date.today() + dt.timedelta(days=20), key="up_exp")
        up_spot = st.number_input("Spot price (0 = estimate from the file)", 0.0, 1e7, 0.0, 1.0, key="up_spot")
        up_file = st.file_uploader("Option chain CSV", type="csv", key="up_file")
        if up_file is not None and up_sym:
            df_up = E.parse_chain_csv(up_file.getvalue().decode("utf-8", "ignore"))
            if df_up is None:
                st.error("Could not read this file. Use the CSV from the Download button on the NSE option chain page.")
            else:
                sp_ = up_spot
                if sp_ <= 0:
                    k_ = (df_up.CE_LTP - df_up.PE_LTP).abs().idxmin()
                    sp_ = float(df_up.Strike[k_] + df_up.CE_LTP[k_] - df_up.PE_LTP[k_])
                ex_ = up_exp.strftime("%d-%b-%Y")
                st.session_state.setdefault("chain_upload", {})[up_sym] = (df_up.assign(Expiry=ex_), sp_, [ex_])
                st.success(f"Loaded {len(df_up)} strikes for {up_sym}, spot about {sp_:,.0f}.")
    with st.expander("🩺 Data health", expanded=False):
        ui.health_panel()
    if st.button("🔄 Refresh all data"):
        st.cache_data.clear()
        st.rerun()
    st.caption("Educational tool, not investment advice.")


# ───────────────────────── DATA HELPERS ─────────────────────────
@st.cache_data(ttl=1800, show_spinner=False)
def load_nse():
    return E.get_bhav_history(10), E.get_deals("bulk"), E.get_deals("block")


def nse(required=True):
    with st.spinner("Loading NSE bhavcopy (last 10 trading days) and bulk/block deals..."):
        panel, bulk, block = load_nse()
    if panel.empty:
        if required:
            st.error("Could not download the NSE bhavcopy. Try again later.")
            st.stop()
        return None
    return panel, E.delivery_stats(panel), E.deal_summary([bulk, block]), bulk, block


@st.cache_data(ttl=900, show_spinner=False)
def get_hist(sym):
    try:
        h = yf.Ticker(INDEX_TICKERS.get(sym, sym + ".NS")).history(period="1y", auto_adjust=True).dropna(subset=["Close"])
        return h if len(h) > 80 else None
    except Exception:
        return None


def chain_for(sym, index=False):
    """Live NSE option chain, or the CSV uploaded in the sidebar for this symbol."""
    ch = E.option_chain(sym, index=index)
    if ch:
        return ch
    return st.session_state.get("chain_upload", {}).get(sym)


def scan_results():
    return st.session_state.get("scan", {}).get("results", [])


def clean(r):
    return {k: v for k, v in r.items() if k not in ("hist", "tech_tab", "fund_tab", "news")}


# ═════════════════════════ PAGE 1: MARKET REPORT ═════════════════════════
def page_market():
    head("Market report", "Indices, global cues, market mood, breadth, open interest and the day's important financial news.")
    with st.spinner("Fetching index data..."):
        snap = E.market_snapshot()
    if not snap:
        st.warning("Could not fetch index data from Yahoo Finance right now.")
    else:
        mood, note = E.market_mood(snap)
        (st.success if mood == "Bullish" else st.warning if mood == "Neutral" else st.error)(f"**Market mood: {mood}.** {note}")
        cols = st.columns(5)
        for i, s in enumerate(snap):
            cols[i % 5].metric(s["Name"], f"{s['Last']:,.2f}", f"{s['Chg']:+.2f}% (5d {s['Week']:+.1f}%)",
                               delta_color="inverse" if s["Name"] == "India VIX" else "normal")
        n = next((s for s in snap if s["Name"] == "Nifty 50"), None)
        if n:
            c = n["hist"].Close
            d = pd.DataFrame({"Nifty": c, "50-day": c.rolling(50).mean(), "200-day": c.rolling(200).mean()}).tail(160)
            fig = go.Figure()
            for col, color in zip(d.columns, ["#1f6feb", "#f0883e", "#8957e5"]):
                fig.add_scatter(x=d.index, y=d[col], name=col, line=dict(color=color, width=2 if col == "Nifty" else 1.2))
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.15))
            st.plotly_chart(fig, key="pc1")

    st.subheader("Market breadth and movers")
    pack = nse(required=False)
    if pack is None:
        st.info("NSE bhavcopy is not available right now.")
    else:
        panel, stats, deals, bulk, block = pack
        adv, dec, top_g, top_l = E.breadth(panel)
        k = st.columns(3)
        k[0].metric("Advances", adv)
        k[1].metric("Declines", dec)
        k[2].metric("Advance/Decline ratio", f"{adv / max(dec, 1):.2f}")
        a, b = st.columns(2)
        show = ["SYMBOL", "CLOSE_PRICE", "CHG_PCT", "DELIV_PER", "TURNOVER_LACS"]
        a.markdown("**Top gainers (liquid stocks)**")
        a.dataframe(top_g[show].round(2), hide_index=True)
        b.markdown("**Top losers (liquid stocks)**")
        b.dataframe(top_l[show].round(2), hide_index=True)
        allde = pd.concat([bulk, block], ignore_index=True) if not (bulk.empty and block.empty) else pd.DataFrame()
        if not allde.empty:
            st.markdown("**Biggest bulk / block deals today**")
            st.dataframe(allde.sort_values("Value_Cr", ascending=False).head(10)[["Type", "Symbol", "Client", "Side", "Qty", "Price", "Value_Cr"]],
                         hide_index=True)

    st.subheader("Open interest (Nifty and Bank Nifty)")
    tabs = st.tabs(["Nifty 50", "Bank Nifty"])
    for tab, (sym, label) in zip(tabs, [("NIFTY", "Nifty 50"), ("BANKNIFTY", "Bank Nifty")]):
        with tab:
            ch = chain_for(sym, index=True)
            if not ch:
                st.info("Live option chain is not reachable.")
                continue
            df, spot, exps = ch
            exp = st.selectbox("Expiry", exps or sorted(df.Expiry.unique()), key=f"oi_exp_{sym}")
            d = df[df.Expiry == exp]
            s = E.oi_summary(d, spot)
            m = st.columns(5)
            m[0].metric("Put/Call ratio", s["PCR"])
            m[1].metric("Max pain", f"{s['MaxPain']:,.0f}")
            m[2].metric("Resistance (max call OI)", f"{s['CallWall']:,.0f}")
            m[3].metric("Support (max put OI)", f"{s['PutWall']:,.0f}")
            m[4].metric("ATM IV", f"{s['ATM_IV']}%")
            st.plotly_chart(E.oi_chart(d, spot), key=f"oi_{sym}")


# ═════════════════════════ PAGE 2: SCANNER ═════════════════════════
def page_scanner():
    head("Stock scanner", "Technical + Fundamental + Sentiment scores with Deliverable % monitoring.")
    panel, stats, deals, bulk, block = nse()
    c = st.columns([2, 2, 1, 1, 1])
    uni = c[0].selectbox("Universe", ["Nifty 50", "Large Cap (Nifty 100)", "Mid Cap (Midcap 150)", "Small Cap (Smallcap 250)", "All liquid stocks"])
    purpose = c[1].radio("Use for", ["Swing", "Options", "Both"], horizontal=True, index=2)
    min_turn = c[2].number_input("Min turnover (₹ Cr)", 1, 500, 10)
    min_deliv = c[3].slider("Min delivery %", 0, 80, 0)
    top_n = c[4].slider("Stocks to analyse", 5, 60, 25)
    up_only = st.checkbox("Only stocks that are up today", False)
    syms, note = E.universe_symbols(uni, stats)
    if note:
        st.caption(note)
    pool = stats[stats.index.isin(syms)]
    pool = pool[(pool.TURNOVER_LACS >= min_turn * 100) & (pool.DELIV_PER.fillna(0) >= min_deliv)]
    if up_only:
        pool = pool[pool.CHG_PCT > 0]
    pool = pool.copy()
    if len(pool):
        pool["FLOW"] = pool.apply(lambda r: E.flow_score(r, deals), axis=1)
        pool = pool.sort_values("FLOW", ascending=False).head(top_n)
    st.write(f"**{len(pool)}** stocks pass the filters. Score = 40% tech + 25% flow + 15% news + 20% fundamentals.")
    if st.button("Run scanner", type="primary", disabled=pool.empty):
        with st.spinner(f"Analysing {len(pool)} stocks..."):
            res = E.run_screen(tuple(pool.index), tuple(pool["FLOW"]), swing_cap, risk_pct)
        st.session_state["scan"] = dict(universe=uni, results=res, day=str(dt.date.today()))
    scan = st.session_state.get("scan")
    if not scan or not scan["results"]:
        st.info("Choose a universe and select Run scanner.")
        return
    res = scan["results"]
    df = pd.DataFrame([clean(r) for r in res]).sort_values("Total", ascending=False)
    df["Deliv%"] = df.Symbol.map(stats.DELIV_PER).round(1)
    st.success(f"{len(df)} stocks scored from **{scan['universe']}**.")
    names = ["All scores"] + (["Swing picks"] if purpose in ("Swing", "Both") else []) + (["Option candidates"] if purpose in ("Options", "Both") else [])
    tabs = st.tabs(names)
    cols = ["Symbol", "Close", "Chg", "Deliv%", "Tech", "Flow", "Sent", "Fund", "Total", "Verdict", "Entry", "Stop", "Target", "RR", "Qty", "RSI", "ATRpct"]
    bar = {
        "Total": st.column_config.ProgressColumn("Total", min_value=0, max_value=100, format="%.1f"),
        "Deliv%": st.column_config.ProgressColumn("Deliv %", min_value=0, max_value=100, format="%.1f%%")
    }
    with tabs[0]:
        st.dataframe(df[cols], hide_index=True, column_config=bar)
        st.download_button("Download CSV", df[cols].to_csv(index=False), f"scan_{scan['day']}.csv")
    if "Swing picks" in names:
        with tabs[names.index("Swing picks")]:
            sp = df[(df.Total >= 58) & (~df.Verdict.str.startswith("AVOID"))]
            if sp.empty:
                st.info("No stock passes the swing rules today.")
            else:
                st.dataframe(sp[cols], hide_index=True, column_config=bar)
                a, b = st.columns([3, 1])
                pick = a.selectbox("Add to paper trading", list(sp.Symbol), key="sw_pick")
                if b.button("Add swing paper trade"):
                    r = sp[sp.Symbol == pick].iloc[0]
                    if r.Qty < 1:
                        st.warning("Quantity is 0 for this risk setting. Increase capital or risk.")
                    else:
                        pdf = G.add_swing(G.load_paper(), pick, r.Entry, r.Stop, r.Target, r.Qty, f"scanner score {r.Total}")
                        G.save_paper(pdf)
                        st.success(f"Added {pick} to paper trading (page 6).")
    if "Option candidates" in names:
        with tabs[names.index("Option candidates")]:
            oc = ops.scan_results(res)
            if oc.empty:
                st.info("Option signals could not be computed.")
            else:
                oc = oc.merge(df[["Symbol", "Total"]].rename(columns={"Total": "ScannerScore"}), on="Symbol", how="left")
                oc = oc[oc.Signal != "NONE"].sort_values("Score", ascending=False)
                if oc.empty:
                    st.info("No clean CALL / PUT / STRADDLE setup right now.")
                else:
                    st.dataframe(oc, hide_index=True)
                    a, b = st.columns([3, 1])
                    pick = a.selectbox("Analyse in detail", list(oc.Symbol), key="op_pick")
                    b.button("Open option analysis", on_click=goto, args=(PG_OPT,), kwargs={"opt_sym_in": pick})


# ═════════════════════════ PAGE 3: STOCK ANALYSIS ═════════════════════════
def page_analysis():
    head("Stock analysis", "Complete quantitative audit: Technicals, Fundamentals, News, and Deliverable % profiles.")
    panel, stats, deals, bulk, block = nse()
    syms = sorted(stats.index)
    rs = scan_results()
    default = st.session_state.get("an_symbol") or (rs[0]["Symbol"] if rs else "RELIANCE")
    c1, c2 = st.columns([3, 1])
    sym = c1.selectbox("Symbol", syms, index=syms.index(default) if default in syms else 0)
    c2.markdown("&nbsp;")
    if c2.button("Analyse stock", type="primary"):
        with st.spinner("Fetching prices, news and fundamentals..."):
            st.session_state["an_res"] = E.run_one(sym, float(E.flow_score(stats.loc[sym], deals)), swing_cap, risk_pct)
        st.session_state["an_sym"] = sym
    if st.session_state.get("an_sym") != sym:
        st.info("Pick a symbol and select Analyse stock.")
        return
    res = st.session_state.get("an_res")
    if not res:
        st.warning("Yahoo Finance returned too little price history for this symbol.")
        return

    # Visual Score Gauges
    st.subheader("1. Setup Score Cluster")
    a, b, c, d, e = st.columns(5)

    def make_gauge(val, title, color="#1f6feb"):
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=val, title={'text': title, 'font': {'size': 14}},
            gauge={'axis': {'range': [0, 100]},
                   'bar': {'color': color},
                   'steps': [
                       {'range': [0, 40], 'color': "#f8d7da"},
                       {'range': [40, 70], 'color': "#fff3cd"},
                       {'range': [70, 100], 'color': "#d4f0dc"}
                   ]}
        ))
        fig.update_layout(height=180, margin=dict(l=10, r=10, t=30, b=10))
        return fig

    a.plotly_chart(make_gauge(res["Total"], "Total Score", "#8957e5"))
    b.plotly_chart(make_gauge(res["Tech"], "Technical"))
    c.plotly_chart(make_gauge(res["Flow"], "Flow"))
    d.plotly_chart(make_gauge(res["Sent"], "Sentiment"))
    e.plotly_chart(make_gauge(res["Fund"], "Fundamental"))

    st.subheader(f"{res['Name']}: {res['Verdict']}")
    st.write(f"Close {inr(res['Close'], 2)} · Entry {inr(res['Entry'], 2)} · Stop {inr(res['Stop'], 2)} · Target {inr(res['Target'], 2)} · "
             f"R:R 1:{res['RR']} · Qty {res['Qty']} · Base rate: **{res['BaseRate']}%**")

    # Delivery Percentage Visual Comparison
    stat_row = stats.loc[sym] if sym in stats.index else None
    if stat_row is not None:
        deliv_per = float(stat_row.get("DELIV_PER", 0))
        deliv_avg = float(stat_row.get("DELIV_10D_AVG", 0))
        fig_deliv = go.Figure(data=[
            go.Bar(name='Today Deliverable %', x=['Delivery %'], y=[deliv_per], marker_color='#2da44e', text=[f"{deliv_per:.1f}%"], textposition='auto'),
            go.Bar(name='10-Day Avg Deliverable %', x=['Delivery %'], y=[deliv_avg], marker_color='#1f6feb', text=[f"{deliv_avg:.1f}%"], textposition='auto')
        ])
        fig_deliv.update_layout(barmode='group', height=240, margin=dict(l=0, r=0, t=30, b=0), title="Institutional Delivery Accumulation")
        st.plotly_chart(fig_deliv)

    x, y, z = st.columns(3)
    if x.button("Add swing paper trade") and res["Qty"] >= 1:
        G.save_paper(G.add_swing(G.load_paper(), sym, res["Entry"], res["Stop"], res["Target"], res["Qty"], f"score {res['Total']}"))
        st.success("Added to paper trading (page 6).")
    y.button("Open option analysis", on_click=goto, args=(PG_OPT,), kwargs={"opt_sym_in": sym})

    st.plotly_chart(E.price_chart(res), key="pc2")
    t1, t2, t3, t4, t5 = st.tabs(["Technical checks", "Fundamentals", "News sentiment", "Bulk deals", "Option signal"])
    t1.dataframe(res["tech_tab"], hide_index=True)
    t2.caption(f"Data coverage {res['FundCover']}%")
    t2.dataframe(res["fund_tab"], hide_index=True)
    t3.caption(f"Recency-weighted VADER score {res['sent_raw']} (range -1 to +1)")
    if not res["news"].empty:
        t3.dataframe(res["news"][["Title", "Source", "AgeDays", "Score", "Link"]], hide_index=True, column_config={"Link": st.column_config.LinkColumn()})
    hb = E.bulk_history(sym)
    if hb.empty:
        t4.caption("None found, or the NSE API blocked the request.")
    else:
        t4.dataframe(hb, hide_index=True)
    try:
        inf = ops.analyse(res["hist"])
        t5.metric("Option signal", inf["signal"], f"score {inf['score']}/100")
        for r in inf["reasons"]:
            t5.write("-", r)
        if inf["signal"] == "NONE":
            t5.info("No clean option setup. Wait for a trend with a breakout or pullback, or a volatility squeeze.")
    except Exception as ex:
        t5.warning(f"Could not compute the option signal: {ex}")


# ═════════════════════════ PAGE 4: SWING JOURNAL ═════════════════════════
SETUPS = ["Breakout", "Pullback to EMA", "Delivery / volume spike", "News / results", "Scanner pick", "Other"]


def page_journal():
    head("Swing trading journal", "Record the real trades you take: why you entered, how it ended, and what you learned. Statistics update from closed trades.")
    j = G.load_journal()
    t1, t2, t3, t4 = st.tabs(["New trade", "Close a trade", "Performance", "All trades (edit)"])
    with t1:
        with st.form("jnew", clear_on_submit=True):
            a = st.columns(4)
            date = a[0].date_input("Entry date", dt.date.today())
            sym = a[1].text_input("Symbol").upper().strip()
            side = a[2].selectbox("Side", ["Long", "Short"])
            setup = a[3].selectbox("Setup", SETUPS)
            b = st.columns(4)
            entry = b[0].number_input("Entry price", 0.0, 1e7, 0.0, 0.05)
            stop = b[1].number_input("Stop", 0.0, 1e7, 0.0, 0.05)
            target = b[2].number_input("Target", 0.0, 1e7, 0.0, 0.05)
            qty = b[3].number_input("Quantity", 0, 10_000_000, 0)
            reason = st.text_area("Why this trade? (setup, score, news, plan)")
            emo = st.selectbox("How did you feel at entry?", ["Calm / planned", "Excited", "Fear of missing out", "Anxious", "Revenge / impatient"])
            if st.form_submit_button("Save trade", type="primary"):
                if not sym or entry <= 0 or stop <= 0 or qty <= 0:
                    st.error("Symbol, entry, stop and quantity are required.")
                else:
                    row = dict(ID=G._next_id(j, "J"), Date=str(date), Symbol=sym, Side=side, Setup=setup, Qty=qty, Entry=entry, Stop=stop,
                               Target=target, Status="OPEN", Reason=reason, Emotion=emo)
                    G.save_journal(pd.concat([j, pd.DataFrame([row])], ignore_index=True))
                    st.success(f"Saved {sym}. Risk if stopped: {inr(abs(entry - stop) * qty)}")
                    st.rerun()
    with t2:
        op = j[j.Status == "OPEN"]
        if op.empty:
            st.info("No open trades in the journal.")
        else:
            with st.form("jclose"):
                pid = st.selectbox("Trade", list(op.ID), format_func=lambda i: f"{i} · {op[op.ID == i].Symbol.iloc[0]} · entry {op[op.ID == i].Entry.iloc[0]}")
                c = st.columns(2)
                ex = c[0].number_input("Exit price", 0.0, 1e7, 0.0, 0.05)
                exd = c[1].date_input("Exit date", dt.date.today())
                lesson = st.text_area("What did you learn? Did you follow your plan?")
                if st.form_submit_button("Close trade", type="primary") and ex > 0:
                    i = j.index[j.ID == pid][0]
                    j.loc[i, ["Status", "Exit", "ExitDate", "Lesson"]] = ["CLOSED", ex, str(exd), lesson]
                    G.save_journal(j)
                    st.success("Trade closed.")
                    st.rerun()
    with t3:
        c, m = G.journal_stats(j, cost_pct)
        if not m:
            st.info("Close at least one trade to see statistics.")
        else:
            k = st.columns(6)
            k[0].metric("Closed trades", m["trades"]); k[1].metric("Win rate", f"{m['win']:.0f}%"); k[2].metric("Net P&L", inr(m["net"]))
            k[3].metric("Avg win / loss", f"{inr(m['avg_win'])} / {inr(m['avg_loss'])}")
            k[4].metric("Profit factor", "inf" if m["pf"] == float("inf") else f"{m['pf']:.2f}"); k[5].metric("Avg R", f"{m['exp_r']:.2f}")
            st.caption(f"Max drawdown {inr(m['dd'])} · best {inr(m['best'])} · worst {inr(m['worst'])} · costs at {cost_pct}% per side. "
                       f"A healthy system has profit factor above 1.5 and positive average R over 30+ trades.")
            eq = c.PnL.cumsum()
            fig = go.Figure(go.Scatter(x=c.ExitDate, y=eq, mode="lines+markers", line=dict(color="#1f6feb")))
            fig.update_layout(height=300, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Cumulative P&L (₹)")
            st.plotly_chart(fig, key="pc3")
            a, b = st.columns(2)
            s = c.groupby("Setup").PnL.sum().sort_values()
            f2 = go.Figure(go.Bar(x=s.values, y=s.index, orientation="h", marker_color=["#e5534b" if v < 0 else "#2da44e" for v in s.values]))
            f2.update_layout(height=280, margin=dict(l=0, r=0, t=25, b=0), title="P&L by setup")
            a.plotly_chart(f2, key="pc4")
            e = c.groupby("Emotion").PnL.agg(["sum", "count"]).round(0)
            b.markdown("**P&L by emotion at entry**")
            b.dataframe(e.rename(columns={"sum": "Net P&L", "count": "Trades"}))
    with t4:
        ed = st.data_editor(j, hide_index=True, num_rows="dynamic", key="jedit")
        if st.button("Save changes"):
            G.save_journal(ed)
            st.success("Saved.")


# ═════════════════════════ PAGE 5: OPTION ANALYSIS ═════════════════════════
BULL, BEAR, NEUT = {"Long Call", "Bull Call Spread"}, {"Long Put", "Bear Put Spread"}, {"Long Straddle", "Long Strangle"}

def page_options(bn=False):
    head("Option trading analysis", "Greeks, Payoff Visualizer, and Strict Selection Execution.")
    rs = scan_results()
    if "opt_sym_in" not in st.session_state:
        st.session_state["opt_sym_in"] = rs[0]["Symbol"] if rs else "RELIANCE"
    c = st.columns([2, 2, 1, 1])
    if bn:
        sym = "BANKNIFTY"
        c[0].markdown("**BANKNIFTY** (index options)")
        exps_m = L.monthly_expiries(3)
        fav = next((i for i, d in enumerate(exps_m) if (d - dt.date.today()).days >= 30), 0)
        expiry = c[1].selectbox("Monthly expiry (last Tuesday)", exps_m, index=fav,
                                format_func=lambda d: f"{d:%d %b %Y} ({(d - dt.date.today()).days} days)")
        lot = c[2].number_input("Lot size", 1, 100000, int(ops.load_lots().get(sym, 30)), key=f"lot_{sym}",
                                help="Bank Nifty lot is 30 units. Confirm on NSE.")
    else:
        sym = c[0].text_input("NSE symbol", key="opt_sym_in").upper().strip()
        expiry = c[1].date_input("Expiry (30-45 days away)", dt.date.today() + dt.timedelta(days=35))
        lot = c[2].number_input("Lot size", 1, 100000, int(ops.load_lots().get(sym, 1)), key=f"lot_{sym}")
    
    lots = c[3].number_input("Lots", 1, 500, 1)
    hist = get_hist(sym)
    if hist is None:
        st.warning("No price history found.")
        return
    
    spot = float(hist.Close.iloc[-1])
    dte = (expiry - dt.date.today()).days
    if dte < 3:
        st.warning("Choose an expiry at least a few days away.")
        return
    t = dte / 365
    info = ops.analyse(hist)
    chain = chain_for(sym, index=bn)
    live_iv, chain_df, chain_sum = None, None, None
    
    if chain:
        cdf, cspot, exps = chain
        try:
            tgt = min(exps, key=lambda e: abs((dt.datetime.strptime(e, "%d-%b-%Y").date() - expiry).days))
            chain_df = cdf[cdf.Expiry == tgt]
            chain_sum = E.oi_summary(chain_df, cspot or spot)
            live_iv = chain_sum["ATM_IV"] or None
        except Exception:
            chain_df = None
            
    cur_iv, iv_pct, hv = L.iv_rank(hist.Close, live_iv)

    st.subheader("1. Signal and Volatility Structure")
    a, b, d, e = st.columns(4)
    a.metric("Spot", inr(spot, 2))
    b.metric("Signal", info["signal"], f"score {info['score']}/100")
    d.metric("IV Proxy", f"{cur_iv:.1f}%")
    e.metric("IV percentile", f"{iv_pct:.0f}")
    for r in info["reasons"]:
        st.write("-", r)
    (st.success if iv_pct < 35 else st.warning if iv_pct < 65 else st.error)(L.iv_regime(iv_pct))

    bias = None
    if bn:
        st.subheader("1b. FII / DII footprint")
        with st.spinner("Reading FII/DII data..."):
            bias = footprint_bias(chain_sum)[0]
        (st.success if bias["label"] == "Bullish" else st.error if bias["label"] == "Bearish" else st.warning)(
            f"**{bias['label']} ({bias['score']:+d})**. {bias['advice']}")

    st.subheader("2. Strategy Architecture (Dynamic Percentage-based Selection)")
    s1, s2, s3, s4 = st.columns(4)
    names = list(L.STRATEGIES)
    strat = s1.selectbox("Strategy", names, index=names.index(L.default_strategy(info)))
    if info["signal"] == "NONE":
        st.warning(f"No clean setup right now (daily trend: {info.get('trend', 'unknown')}). The strategy shown is for study only: do not treat it as a signal.")
    step = s2.number_input("Strike step", 0.5, 1000.0, float(L.default_step(spot)))
    vol = s3.slider("Pricing Volatility (%)", 10, 120, int(round(max(cur_iv, 12)))) / 100
    
    # 🌟 Intelligent Strike Selection
    moneyness = s4.selectbox("Strike Choice", 
                             ["ITM (1.5% Offset - High POP)", "Deep ITM (3.0% Offset - Very Safe)", "ATM (Closest)", "OTM (1.5% Offset - High Risk)"], 
                             index=0, help="ITM gives intrinsic value and ensures higher Win Probability.")
    
    shift_multiplier = 0
    if "Deep ITM" in moneyness:
        shift_multiplier = 0.030 
    elif "ITM" in moneyness or "OTM" in moneyness:
        shift_multiplier = 0.015 

    offset_steps = round((spot * shift_multiplier) / step)
    
    shift_steps = 0
    if "ITM" in moneyness:
        if strat in BULL: shift_steps = -offset_steps  
        elif strat in BEAR: shift_steps = offset_steps   
    elif "OTM" in moneyness:
        if strat in BULL: shift_steps = offset_steps   
        elif strat in BEAR: shift_steps = -offset_steps  

    legs = L.build_legs(strat, spot, t, vol, step)
    
    # 🌟 NEW: Auto-Fetch Real NSE Premium
    for l in legs:
        l['strike'] = l['strike'] + (shift_steps * step)
        est_prem = round(float(L.price(spot, l['strike'], t, vol, l['kind'])), 2)
        
        real_prem = 0.0
        if chain_df is not None:
            row = chain_df[chain_df.Strike == l['strike']]
            if not row.empty:
                real_prem = float(row['CE_LTP'].iloc[0] if l['kind'] == "CALL" else row['PE_LTP'].iloc[0])
                
        # If real NSE premium exists, use it! Otherwise fallback to BS Estimate.
        l['prem'] = real_prem if real_prem > 0 else est_prem

    st.markdown("**✏️ Premium Prices (Auto-fetched from NSE Live Data if available. You can also edit manually):**")
    pc = st.columns(len(legs))
    for i, l in enumerate(legs):
        l["prem"] = pc[i].number_input(f"{'Buy' if l['side'] > 0 else 'Sell'} {l['strike']:g} {l['kind']}", 0.0, 1e6, float(l["prem"]), 0.05,
                                       key=f"pm_{sym}_{strat}_{i}_{l['strike']}")

    # Zero Liquidity Warning
    if chain_df is not None:
        for l in legs:
            row = chain_df[chain_df.Strike == l['strike']]
            if not row.empty:
                oi = row['CE_OI'].iloc[0] if l['kind'] == "CALL" else row['PE_OI'].iloc[0]
                if oi <= 0.0:
                    st.error(f"🚨 **ஆபத்து (Liquidity Warning):** {l['strike']} {l['kind']} Strike-ல் Open Interest (OI) முற்றிலும் 0 ஆக உள்ளது! இதில் வர்த்தகம் செய்ய வேண்டாம். பெருமளவு Slippage ஏற்படும்.")

    qty = lots * lot
    debit = L.net_debit(legs)
    if debit <= 0:
        st.error("Net premium must be a debit. Check the premiums entered.")
        return

    sm = L.summary(legs, spot, t, vol, qty)
    stop_loss = debit * 0.35 * qty

    m = st.columns(6)
    m[0].metric("Net premium", f"{debit:,.2f}")
    m[1].metric("Total cost", inr(debit * qty))
    m[2].metric("Max loss", inr(-sm["max_loss"]))
    m[3].metric("Max profit", "Unlimited" if sm["max_profit"] is None else inr(sm["max_profit"]))
    m[4].metric("Win Probability", f"{sm['pop']:.0f}%")
    m[5].metric("Expected Value", inr(sm["ev"]))

    st.subheader("3. Rigorous Selection Validation")
    strict_mode = st.toggle("🔥 Strict Selection Mode", value=True)

    risk_lim = 12.0 if opt_cap < 50000 else 2.0
    dir_ok = {"CALL": strat in BULL, "PUT": strat in BEAR, "STRADDLE": strat in NEUT}.get(info["signal"])
    nearest = min((abs(x - spot) for x in sm["breakevens"]), default=0)

    checks = {
        "Direction aligns with trend signal": dir_ok if dir_ok is not None else False,
        "30-45 DTE sweet spot": 30 <= dte <= 45,
        "Breakeven within 1-month expected move": nearest <= spot * vol * math.sqrt(t),
        f"Cost {inr(debit * qty)} <= 40% capital": debit * qty <= 0.4 * opt_cap,
        f"Loss at stop <= {risk_lim:.0f}% capital": stop_loss <= opt_cap * risk_lim / 100,
    }

    if strict_mode:
        checks["Strict: High conviction score (>= 75)"] = info['score'] >= 75
        checks["Strict: Value volatility (IV Percentile < 60)"] = iv_pct < 60 
        checks["Strict: Favourable odds (POP >= 35%)"] = sm['pop'] >= 35
        checks["Strict: Clear directional momentum"] = info['signal'] != "NONE"

    if bn and bias and bias["label"] != "Mixed":
        want = "Bullish" if strat in BULL else "Bearish" if strat in BEAR else None
        if want:
            checks[f"FII/DII footprint is {bias['label'].lower()} ({bias['score']:+d})"] = bias["label"] == want

    if lot == 1:
        st.warning("Lot size is 1. Cost and loss checks are not real yet.")

    passed = sum(checks.values())
    total_chk = len(checks)
    st.progress(passed / total_chk, text=f"Passed {passed} of {total_chk} Quality Filters")

    chk_cols = st.columns(2)
    for i, (k, v) in enumerate(checks.items()):
        if v:
            chk_cols[i % 2].success(f"✅ {k}")
        else:
            chk_cols[i % 2].error(f"❌ {k}")

    st.subheader("4. Graphical P&L Analytics")
    g1, g2, g3, g4, g5 = st.tabs(["Payoff curve", "Heatmap matrix", "Greeks & IV", "Scenarios", "Open interest"])
    with g1:
        st.plotly_chart(L.payoff_chart(legs, spot, t, vol, qty, f"{sym} {strat}"), key="pc5")
    with g2:
        st.plotly_chart(L.heatmap(legs, spot, t, vol, qty), key="pc6")
    with g3:
        k1, k2 = st.columns([1, 2])
        fig = go.Figure(go.Indicator(mode="gauge+number", value=iv_pct, title={"text": "IV Percentile"},
                                     gauge=dict(axis=dict(range=[0, 100]), bar=dict(color="#1f6feb"))))
        fig.update_layout(height=240, margin=dict(l=10, r=10, t=40, b=0))
        k1.plotly_chart(fig, key="pc7")
        k2.plotly_chart(L.hv_chart(hv, cur_iv), key="pc8")
        st.plotly_chart(L.iv_shock_chart(legs, spot, t, vol, qty), key="pc9")
    with g4:
        st.dataframe(L.scenario_table(legs, spot, t, vol, qty).rename(columns={"In 1 week": "P&L after 1 week (₹)", "At expiry": "P&L at expiry (₹)"}), hide_index=True)
    with g5:
        if chain_df is None or chain_df.empty:
            st.info("Live NSE option chain is not reachable for this stock right now.")
        else:
            st.plotly_chart(E.oi_chart(chain_df, spot), key="oi_opt")

    st.subheader("5. Paper Execution")
    p = st.columns([1, 1, 1, 1])
    tp = p[0].number_input("Target (% gain on premium)", 10, 300, 75)
    sp = p[1].number_input("Stop (% loss on premium)", 10, 90, 35)
    p[2].markdown("&nbsp;")
    if p[2].button("Add option paper trade", type="primary"):
        G.save_paper(G.add_option(G.load_paper(), sym, strat, legs, qty, expiry, spot, tp, sp, 10, f"IV pct {iv_pct:.0f}, signal {info['signal']}"))
        st.success("Added to paper trading (page 6). Update prices there after market close.")


# ═════════════════════════ PAGE 6: PAPER TRADING ═════════════════════════
def page_paper():
    head("Paper trading", "Practise swing and option trades with no money at risk. Prices update from daily bars; stops, targets and time exits are applied automatically.")
    df = G.load_paper()
    closed, openp = df[df.Status == "CLOSED"], df[df.Status == "OPEN"]

    def part(d, typ):
        return d[d.Type == typ].PnL.sum()
    k = st.columns(5)
    k[0].metric("Swing account", inr(swing_cap + part(closed, "SWING") + part(openp, "SWING")), f"realised {inr(part(closed, 'SWING'))}")
    k[1].metric("Option account", inr(opt_cap + part(closed, "OPTION") + part(openp, "OPTION")), f"realised {inr(part(closed, 'OPTION'))}")
    k[2].metric("Open positions", len(openp))
    k[3].metric("Unrealised P&L", inr(openp.PnL.sum()))
    k[4].metric("Win rate (closed)", f"{(closed.PnL > 0).mean() * 100:.0f}%" if len(closed) else "-")
    if st.button("Update prices, exits and marks", type="primary", disabled=openp.empty):
        with st.spinner("Fetching daily bars..."):
            df, log = G.update_paper(df, cost_pct, opt_chg, max_days)
        G.save_paper(df)
        st.session_state["plog"] = log
        st.rerun()
    for line in st.session_state.pop("plog", []):
        st.write("•", line)
    st.caption("Update after market close. Swing: the stop wins if stop and target fall in one bar; gaps fill at the open. "
               "Options: marked with Black-Scholes using recent volatility, so values are estimates and can differ from real quotes.")
    t1, t2, t3, t4, t5 = st.tabs([f"Swing open ({len(openp[openp.Type == 'SWING'])})", f"Options open ({len(openp[openp.Type == 'OPTION'])})",
                                  f"Closed ({len(closed)})", "Equity curve", "Add / close manually"])
    with t1:
        d = openp[openp.Type == "SWING"]
        if len(d):
            st.dataframe(d[["ID", "Symbol", "Opened", "Entry", "Last", "Stop", "Target", "Qty", "PnL", "Note"]], hide_index=True)
        else:
            st.info("No open swing trades.")
    with t2:
        d = openp[openp.Type == "OPTION"]
        if len(d):
            st.dataframe(d[["ID", "Symbol", "Strategy", "Strikes", "Expiry", "Entry", "Last", "Stop", "Target", "Qty", "PnL", "ExitBy"]], hide_index=True)
        else:
            st.info("No open option trades. Build one on page 5.")
    with t3:
        if len(closed):
            st.dataframe(closed[["ID", "Type", "Symbol", "Strategy", "Opened", "ExitDate", "Entry", "Exit", "Qty", "PnL", "ExitReason"]]
                         .sort_values("ExitDate", ascending=False), hide_index=True)
        else:
            st.info("No closed trades yet.")
    with t4:
        if closed.empty:
            st.info("Close a trade to see the curve.")
        else:
            fig = go.Figure()
            for typ, col in (("SWING", "#1f6feb"), ("OPTION", "#f0883e")):
                c = closed[closed.Type == typ].sort_values("ExitDate")
                if len(c):
                    fig.add_scatter(x=c.ExitDate, y=c.PnL.cumsum(), name=typ.title(), mode="lines+markers", line=dict(color=col))
            fig.update_layout(height=320, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Cumulative realised P&L (₹)")
            st.plotly_chart(fig, key="pc10")
            by = closed.groupby("Type").PnL.agg(["count", "sum", lambda s: (s > 0).mean() * 100]).round(1)
            by.columns = ["Trades", "Net P&L (₹)", "Win rate %"]
            st.dataframe(by)
    with t5:
        a, b = st.columns(2)
        with a:
            st.markdown("**Add a swing paper trade**")
            with st.form("padd"):
                sy = st.text_input("Symbol").upper().strip()
                e, s, t = st.number_input("Entry", 0.0, 1e7, 0.0, 0.05), st.number_input("Stop", 0.0, 1e7, 0.0, 0.05), st.number_input("Target", 0.0, 1e7, 0.0, 0.05)
                q = st.number_input("Quantity", 0, 10_000_000, 0)
                if st.form_submit_button("Add") and sy and e > 0 and s > 0 and q > 0:
                    G.save_paper(G.add_swing(df, sy, e, s, t or e * 1.05, q, "manual"))
                    st.rerun()
        with b:
            st.markdown("**Close a position at a price**")
            if openp.empty:
                st.caption("Nothing open.")
            else:
                pid = st.selectbox("Position", list(openp.ID), format_func=lambda i: f"{i} · {openp[openp.ID == i].Symbol.iloc[0]}")
                px = st.number_input("Exit price (option: net premium per share)", 0.0, 1e7, 0.0, 0.05)
                if st.button("Close position") and px > 0:
                    G.save_paper(G.close_manual(df, pid, px, "Closed manually", cost_pct, opt_chg))
                    st.rerun()
            sure = st.checkbox("I want to delete all paper trades")
            if st.button("Reset paper account", disabled=not sure):
                G.save_paper(G.load_paper().iloc[0:0])
                st.rerun()


# ═════════════════════════ BANK NIFTY MODE ═════════════════════════
def bn_chain_summary():
    ch = chain_for("BANKNIFTY", index=True)
    if not ch:
        return None, None, None
    df, spot, exps = ch
    exp = exps[0] if exps else sorted(df.Expiry.unique())[0]
    d = df[df.Expiry == exp]
    return d, spot, E.oi_summary(d, spot)


@st.cache_data(ttl=1800, show_spinner=False)
def fp_load(days=40):
    return FP.participant_history(days), FP.fetch_cash()


def footprint_bias(chain_sum=None):
    part, cash = fp_load()
    if chain_sum is None:
        chain_sum = bn_chain_summary()[2]
    pack = nse(required=False)
    banks = FP.bank_flow(pack[0], FP.bank_symbols()) if pack else None
    return FP.compute_bias(part, cash, chain_sum, banks), part, cash, banks


def nearest_walls(sym="BANKNIFTY", index=True):
    """(summary dict, spot, expiry) for the nearest expiry of the option chain, or (None, None, None)."""
    ch = chain_for(sym, index)
    if not ch:
        return None, None, None
    df, spot, exps = ch
    exp = CV.sort_expiries(exps or list(df.Expiry.dropna().unique()))[0]
    d = df[df.Expiry == exp] if "Expiry" in df and (df.Expiry == exp).any() else df
    return CV.summary(d, spot), spot, exp


def page_dashboard():
    head("🏠 Bank Nifty dashboard", "Everything you need before a trade on one screen. Each coloured line is one group of evidence; the verdict only counts the directional ones.")
    with st.spinner("Fetching index data..."):
        snap = E.market_snapshot()
    d = {x["Name"]: x for x in snap}
    bn, vix = d.get("Bank Nifty"), d.get("India VIX")
    ui.health("Yahoo index data", bool(bn))
    if not bn:
        st.warning("Could not fetch Bank Nifty data from Yahoo Finance right now. Check your internet connection and press Refresh.")
        return
    status, colour, detail = ui.market_status()
    up = bn["Chg"] >= 0
    st.markdown(f'<div class="hero"><div class="big">Bank Nifty {bn["Last"]:,.2f} <span style="color:{"#2da44e" if up else "#e5534b"};font-size:1.2rem">'
                f'{"▲" if up else "▼"} {bn["Chg"]:+.2f}%</span></div><div class="sub">{ui.chip("Market " + status, colour)} {detail} · '
                f'5-day {bn["Week"]:+.1f}% · India VIX {vix["Last"] if vix else "-"}</div></div>', unsafe_allow_html=True)
    sm, sp, ex = nearest_walls()
    bias = footprint_bias(sm and {"PCR": sm["pcr"]})[0]
    rows = []                                              # (vote, colour, text); vote None = not directional
    pts = int(bn["vs50"]) + int(bn["vs200"]) + (1 if bn["Week"] > 0 else 0)
    t_vote = 1 if pts >= 3 else -1 if pts <= 0 else 0
    rows.append((t_vote, "green" if t_vote > 0 else "red" if t_vote < 0 else "amber",
                 f"**Trend:** {'bullish' if t_vote > 0 else 'bearish' if t_vote < 0 else 'neutral'}. Index is {'above' if bn['vs50'] else 'below'} its 50-day and "
                 f"{'above' if bn['vs200'] else 'below'} its 200-day average."))
    try:
        inf = ops.analyse(bn["hist"])
        c_vote = 1 if inf["signal"] == "CALL" else -1 if inf["signal"] == "PUT" else 0
        rows.append((c_vote, "green" if c_vote > 0 else "red" if c_vote < 0 else "amber",
                     f"**Chart setup:** {inf['signal'] if inf['signal'] != 'NONE' else 'no clean setup'} (score {inf['score']}/100). "
                     + ("; ".join(inf["reasons"]) if inf["reasons"] else "Waiting for a pullback or breakout.")))
    except Exception:
        pass
    f_vote = 1 if bias["label"] == "Bullish" else -1 if bias["label"] == "Bearish" else 0
    rows.append((f_vote, "green" if f_vote > 0 else "red" if f_vote < 0 else "amber",
                 f"**FII/DII footprint:** {bias['label'].lower()} ({bias['score']:+d}, from {bias['used']} of {bias['total']} data points)."))
    if sm:
        o_vote = 1 if sm["pcr"] >= 1.2 else -1 if sm["pcr"] <= 0.8 else 0
        rows.append((o_vote, "green" if o_vote > 0 else "red" if o_vote < 0 else "amber",
                     f"**Option chain ({ex}):** put/call {sm['pcr']:.2f}, support {sm['put_wall']:,.0f}, resistance {sm['call_wall']:,.0f}, max pain {sm['max_pain']:,.0f}."))
    else:
        rows.append((None, "amber", "**Option chain:** not available (NSE blocked the request). Upload the CSV in the sidebar to include it."))
    if vix:
        v = vix["Last"]
        rows.append((None, "green" if v < 16 else "red" if v > 22 else "amber",
                     f"**Option premiums:** India VIX {v:.1f}, so options are {'relatively cheap (good for buyers)' if v < 16 else 'expensive (IV-crush risk for buyers; consider spreads)' if v > 22 else 'fairly priced'}."))
    for _, colr, text in rows:
        ui.readrow(colr, text)
    votes = [v for v, _, _ in rows if v is not None]
    bull, bear = sum(v > 0 for v in votes), sum(v < 0 for v in votes)
    if votes and bull >= max(3, len(votes) - 1) and bear == 0:
        st.success(f"**Verdict: bullish lean** ({bull} of {len(votes)} directional signals agree). Calls or bull call spreads are the only direction that fits.")
    elif votes and bear >= max(3, len(votes) - 1) and bull == 0:
        st.error(f"**Verdict: bearish lean** ({bear} of {len(votes)} directional signals agree). Puts or bear put spreads are the only direction that fits.")
    else:
        st.warning(f"**Verdict: mixed** ({bull} bullish, {bear} bearish, {len(votes) - bull - bear} neutral). No clear edge: trade smaller, use spreads, or wait.")
    st.caption("A lean is not a prediction. Check the lot cost against your capital on the Option analysis page before any trade.")
    q = st.columns(4)
    q[0].button("📈 Live chart", on_click=goto, args=("📈 Live chart",), key="d_live")
    q[1].button("🧾 Option chain & OI", on_click=goto, args=("🧾 Option chain & OI",), key="d_chain")
    q[2].button("🎯 Build a trade", on_click=goto, args=(PG_OPT,), key="d_trade")
    q[3].button("🧑‍🏫 Position coach", on_click=goto, args=(PG_COACH,), key="d_coach")

    t1, t2, t3 = st.tabs(["Trend chart", "Bank heavyweights", "Banking news"])
    with t1:
        c = bn["hist"].Close
        dfc = pd.DataFrame({"Bank Nifty": c, "20-day": c.rolling(20).mean(), "50-day": c.rolling(50).mean(), "200-day": c.rolling(200).mean()}).tail(180)
        fig = go.Figure()
        for col, color in zip(dfc.columns, ["#1f6feb", "#2da44e", "#f0883e", "#8957e5"]):
            fig.add_scatter(x=dfc.index, y=dfc[col], name=col, line=dict(color=color, width=2 if col == "Bank Nifty" else 1.2))
        hi, lo = bn["hist"].High.tail(20).max(), bn["hist"].Low.tail(20).min()
        fig.add_hline(y=hi, line_dash="dot", annotation_text=f"20-day high {hi:,.0f}")
        fig.add_hline(y=lo, line_dash="dot", annotation_text=f"20-day low {lo:,.0f}")
        fig.update_layout(height=340, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.15))
        st.plotly_chart(fig, key="bn_trend")
    with t2:
        pack = nse(required=False)
        if pack is None:
            st.info("NSE bhavcopy not available yet (published about 6-7 pm IST).")
        else:
            bf = FP.bank_flow(pack[0], FP.bank_symbols())
            if bf.empty:
                st.info("Bank stocks not found in today's bhavcopy.")
            else:
                m = st.columns(3)
                m[0].metric("Banks up", f"{int((bf.Chg > 0).sum())} of {len(bf)}")
                m[1].metric("Turnover-weighted move", f"{(bf.Chg * bf.Turn).sum() / bf.Turn.sum():+.2f}%")
                m[2].metric("Avg delivery vs recent", f"{bf.DelivVsAvg.mean():+.1f} pts", help="Delivery % today minus its recent average. Higher = more real buying/selling, less intraday trading.")
                st.dataframe(bf.drop(columns=["Turn"]).rename(columns={"Chg": "Chg %", "Deliv": "Delivery %", "DelivVsAvg": "Delivery vs 10d avg (pts)", "TurnX": "Turnover vs avg (x)"}),
                             hide_index=True)
    with t3:
        with st.spinner("Reading headlines..."):
            news = E.market_news(2, E.BANK_QUERIES)
        if news.empty:
            st.info("No headlines could be fetched right now.")
        else:
            st.metric("Average headline sentiment (-1 to +1)", f"{news.Score.mean():+.2f}")
            st.dataframe(news[["Title", "Source", "AgeDays", "Score", "Link"]], hide_index=True,
                         column_config={"Link": st.column_config.LinkColumn(), "AgeDays": st.column_config.NumberColumn("Age (days)")})


def page_live():
    head("📈 Live chart", "Auto-refreshing candlesticks with the option-chain walls, prior-day levels and moving averages drawn on top.")
    if BN:
        ticker, name, sym = "^NSEBANK", "Bank Nifty", "BANKNIFTY"
    else:
        c = st.columns([2, 2])
        sym = c[0].text_input("NSE symbol or index (BANKNIFTY, NIFTY, RELIANCE...)", st.session_state.get("lv_sym", "BANKNIFTY"), key="lv_sym").upper().strip()
        ticker, name = INDEX_TICKERS.get(sym, sym + ".NS"), sym.title() if sym not in INDEX_SYMBOLS else sym
    levels = {}
    if sym in INDEX_SYMBOLS:
        sm, sp, ex = nearest_walls(sym, True)
        if sm:
            levels = {"Call wall": (sm["call_wall"], "#e5534b"), "Put wall": (sm["put_wall"], "#2da44e"), "Max pain": (sm["max_pain"], "#8957e5")}
            st.caption(f"Option-chain levels are from the {ex} expiry.")
        else:
            st.caption("Option-chain levels are not shown because the chain could not be loaded.")
    LC.render_live_chart(ticker, name, levels, key="live")


def page_chain():
    head("🧾 Option chain & open interest", "Live NSE chain with OI bars, change in OI, build-up reading, max pain and IV smile. Click a strike to send it to the Position coach.")
    if BN:
        symbol, index = "BANKNIFTY", True
    else:
        c = st.columns([2, 1])
        symbol = c[0].text_input("Symbol", st.session_state.get("oc_sym", "BANKNIFTY"), key="oc_sym").upper().strip()
        index = c[1].checkbox("Index option", symbol in INDEX_SYMBOLS, key=f"oc_idx_{symbol}")

    def to_coach(kind, strike, ltp, spot, exp_str):
        try:
            ed = dt.datetime.strptime(exp_str, "%d-%b-%Y").date()
        except Exception:
            ed = L.monthly_expiries(1)[0]
        goto(PG_COACH, pc_kind=kind, pc_strike=float(strike), pc_paid=max(float(ltp), 0.05), pc_ltp=max(float(ltp), 0.05), pc_spot=float(spot), pc_exp=ed)
    CV.render(chain_for, symbol, index, to_coach, key="oc")


def page_coach():
    head("🧑‍🏫 Position coach", "Understand an option you hold or plan to buy: P&L scenarios, chart-level exits and whether the strike fits your view.")
    h = get_hist("BANKNIFTY")
    spot = float(h.Close.iloc[-1]) if h is not None else 55000.0
    PC.render_position_coach(default_lot=int(ops.load_lots().get("BANKNIFTY", 30)), default_spot=spot, show_title=False)


def page_log():
    t1, t2 = st.tabs(["📒 Trade journal", "📝 Paper trading"])
    _EMBED["on"] = True
    try:
        with t1:
            page_journal()
        with t2:
            page_paper()
    finally:
        _EMBED["on"] = False


def page_footprint():
    head("FII / DII footprint", "What the big institutions are doing in index derivatives and the cash market, combined into a bias for Bank Nifty option buying.")
    with st.spinner("Loading FII/DII data from NSE (first run downloads recent history)..."):
        bias, part, cash, banks = footprint_bias()
    (st.success if bias["label"] == "Bullish" else st.error if bias["label"] == "Bearish" else st.warning)(
        f"### {bias['label']}: {bias['score']:+d} of ±100\n{bias['advice']}")
    st.progress((bias["score"] + 100) / 200)
    st.caption(f"Built from {bias['used']} of {bias['total']} data points. Missing data counts as zero, so a low number of points means a weak reading. "
               "This is a transparent checklist, not a proven predictor: use it to avoid trading against heavy institutional flow, never as the only reason to enter.")
    cm = bias["comps"][["Component", "Reading", "Points", "Max", "Note"]]
    st.dataframe(cm, hide_index=True, column_config={"Points": st.column_config.NumberColumn(format="%+.1f")})
    st.warning("Important: NSE publishes participant-wise (FII / DII) open interest for ALL indices together (Nifty, Bank Nifty and others), "
               "not for Bank Nifty alone. Treat the futures and options readings as overall index sentiment. The Bank Nifty-specific parts are the option-chain OI and the heavyweight bank flows.")
    t1, t2, t3, t4 = st.tabs(["FII index futures and options", "Cash market (FII / DII)", "Participants today", "Did it work in the past?"])
    with t1:
        fii = FP.participant_series(part, "FII") if len(part) else pd.DataFrame()
        if fii.empty:
            st.info("Participant data is not available. NSE may be blocking the download. Try Refresh data later; downloaded days are stored in data/participant_oi.csv.")
        else:
            a, b = st.columns(2)
            f1 = go.Figure(go.Scatter(x=fii.index, y=fii.LongRatio, mode="lines+markers", line=dict(color="#1f6feb")))
            f1.add_hline(y=50, line_dash="dot")
            f1.update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0), title="FII index futures: long share (%)")
            a.plotly_chart(f1, key="fp_lr")
            f2 = go.Figure(go.Bar(x=fii.index, y=fii.FutNet, marker_color=["#2da44e" if v >= 0 else "#e5534b" for v in fii.FutNet]))
            f2.update_layout(height=300, margin=dict(l=0, r=0, t=30, b=0), title="FII net index futures (contracts)")
            b.plotly_chart(f2, key="fp_fn")
            st.dataframe(fii.tail(10).round(2).iloc[::-1].rename(columns={"FutNet": "Net futures", "LongRatio": "Long %", "CallNet": "Net calls", "PutNet": "Net puts",
                                                                          "OptStance": "Option stance"}))
            st.caption("Long % above 50 means FIIs hold more long than short index futures. Option stance above 0 means net long calls and/or net short puts.")
    with t2:
        if cash is None or cash.empty:
            st.info("The NSE FII/DII API is not reachable and there is no stored history yet.")
        else:
            cs = FP.cash_summary(cash)
            k = st.columns(4)
            k[0].metric("FII last day (₹ Cr)", f"{cs['FII']['last']:,.0f}" if cs["FII"]["last"] is not None else "-")
            k[1].metric("FII last 5 days", f"{cs['FII']['sum_n']:,.0f}" if cs["FII"]["sum_n"] is not None else "-")
            k[2].metric("DII last day (₹ Cr)", f"{cs['DII']['last']:,.0f}" if cs["DII"]["last"] is not None else "-")
            k[3].metric("DII last 5 days", f"{cs['DII']['sum_n']:,.0f}" if cs["DII"]["sum_n"] is not None else "-")
            fg = go.Figure()
            for who, col in (("FII", "#1f6feb"), ("DII", "#f0883e")):
                x = cash[cash.Who == who].tail(30)
                fg.add_bar(x=x.Date, y=x.Net, name=who, marker_color=col)
            fg.update_layout(barmode="group", height=300, margin=dict(l=0, r=0, t=10, b=0), yaxis_title="Net buy / sell (₹ Cr)")
            st.plotly_chart(fg, key="fp_cash")
            st.caption(f"{cs['FII']['days']} days stored. NSE only gives the latest day, so history builds each day you open this page. Add past days below to speed it up.")
        with st.form("cashform"):
            st.markdown("**Add a day manually** (copy the FII/FPI and DII net values in ₹ crore from the NSE website)")
            q = st.columns(3)
            dd = q[0].date_input("Date", dt.date.today())
            nf = q[1].number_input("FII/FPI net (₹ Cr)", -100000.0, 100000.0, 0.0, 10.0)
            nd = q[2].number_input("DII net (₹ Cr)", -100000.0, 100000.0, 0.0, 10.0)
            if st.form_submit_button("Save day"):
                cur = FP._load_cash()
                cur = FP.add_cash_row(cur, dd, "FII", nf)
                FP.add_cash_row(cur, dd, "DII", nd)
                FP.fetch_cash.clear()
                fp_load.clear()
                st.rerun()
    with t3:
        if len(part):
            last = part[part.Date == part.Date.max()]
            tab = pd.DataFrame({r.Participant: dict(NetIndexFutures=r.FutLong - r.FutShort, NetCalls=r.CallLong - r.CallShort,
                                                    NetPuts=r.PutLong - r.PutShort) for r in last.itertuples()}).T
            st.markdown(f"**Positions as on {part.Date.max():%d %b %Y} (contracts, long minus short)**")
            st.dataframe(tab)
            st.caption("FII and DII usually take opposite sides in index futures. 'Pro' are proprietary traders, 'Client' are retail and HNIs. "
                       "Retail is often on the wrong side at turning points.")
        else:
            st.info("No participant data loaded.")
    with t4:
        st.write("Test the idea on history: after FII futures long share was high or low, what did Bank Nifty do over the next few sessions?")
        q = st.columns(3)
        ndays = q[0].slider("Days of history to use", 40, 250, 120, 10)
        hz = q[1].selectbox("Look ahead (sessions)", [3, 5, 10], index=1)
        if q[2].button("Download history and test", type="primary"):
            with st.spinner("Downloading participant files (about a minute for 200 days)..."):
                pdf = FP.participant_history(ndays)
                try:
                    bnc = yf.Ticker("^NSEBANK").history(period="2y", auto_adjust=True).Close.dropna()
                except Exception:
                    bnc = None
            st.session_state["fp_study"] = (FP.footprint_study(pdf, bnc, hz), ndays, hz)
        res = st.session_state.get("fp_study")
        if res:
            r, nd_, hz_ = res
            if not r or r.get("table") is None:
                st.info(f"Not enough overlapping days yet ({(r or {}).get('n', 0)}). Use more days of history or try again later.")
            else:
                st.dataframe(r["table"].rename(columns={"AvgNextMove": f"Avg Bank Nifty move next {hz_} sessions (%)", "HitUp": "Closed higher (%)"}))
                st.write(f"Rank correlation between FII long share and the next {hz_}-session move: **{r['corr']:+.2f}** on {r['n']} days"
                         + (f"; with the 5-day change in long share: **{r['corr_chg']:+.2f}**." if r["corr_chg"] is not None else "."))
                st.caption("Correlations near zero (between -0.15 and +0.15) mean no usable relationship. With fewer than about 150 days this is only a hint. "
                           "Even a real relationship would be weak and would not survive costs on its own.")


def show_backtest(res):
    p, m, rm = res["params"], res["metrics"], res["rmetrics"]
    if not m:
        st.info("No trades were generated. Lower the minimum score or use more history.")
        return
    (st.error if m["ci_hi"] < 0 else st.success if m["ci_lo"] > 0 else st.warning)(BT.verdict(res))
    k = st.columns(6)
    k[0].metric("Trades", m["trades"]); k[1].metric("Win rate", f"{m['win']:.0f}%"); k[2].metric("Avg return / trade", f"{m['mean']:+.1f}%")
    k[3].metric("Median return", f"{m['median']:+.1f}%"); k[4].metric("Profit factor", "inf" if m["pf"] == float("inf") else f"{m['pf']:.2f}")
    k[5].metric("Avg holding (days)", f"{m['days']:.0f}")
    st.caption(f"Avg win {m['avg_win']:+.0f}%, avg loss {m['avg_loss']:+.0f}% of premium. Max drawdown with a ₹{p['stake']:,.0f} stake per trade: {inr(res['dd_rs'])}.")
    a, b = st.columns(2)
    cmp = pd.DataFrame({"Setup signals": [m["trades"], m["win"], m["mean"], m["ci_lo"], m["ci_hi"]],
                        "Random entries (same exits)": [rm.get("trades", 0), rm.get("win", 0), rm.get("mean", 0), rm.get("ci_lo", 0), rm.get("ci_hi", 0)]},
                       index=["Trades", "Win rate %", "Avg return %", "95% range low %", "95% range high %"]).round(1)
    a.markdown("**Does the signal beat random entries?**")
    a.dataframe(cmp)
    iso = pd.DataFrame({"Avg return %": [res["is"].get("mean", np.nan), res["oos"].get("mean", np.nan)], "Win rate %": [res["is"].get("win", np.nan), res["oos"].get("win", np.nan)],
                        "Trades": [res["is"].get("trades", 0), res["oos"].get("trades", 0)]}, index=["First 60% of time (in-sample)", "Last 40% (out-of-sample)"]).round(1)
    b.markdown("**Does it hold up on unseen data?**")
    b.dataframe(iso)
    d = res["direction"]
    rows = []
    for kd in ("CALL", "PUT"):
        v = d[kd]
        if v["n"] and v["n_all"]:
            rows.append({"Signal": kd, "Signals": v["n"], f"Moved right way in {p['horizon']} days (%)": round(v["hit"] / v["n"] * 100, 1),
                         "Same, any random day (%)": round(v["hit_all"] / v["n_all"] * 100, 1),
                         "Avg move in your favour (%)": round(v["move"] / v["n"] * 100, 2), "Same, any random day (%) ": round(v["move_all"] / v["n_all"] * 100, 2),
                         "Moved 3%+ in your favour (%)": round(v["big"] / v["n"] * 100, 1)})
    st.markdown("**Direction test (no option model needed, the most trustworthy part)**")
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.caption("If 'moved the right way' is not clearly above the random-day figure, the signal has no directional edge, and buying options (which also pays for time decay) cannot fix that.")
    c, e = st.columns(2)
    c.markdown("**By year**"); c.dataframe(res["by_year"])
    e.markdown("**Exit reasons**"); e.dataframe(res["reasons"].rename("Trades"))
    tr = res["trades"]
    f = go.Figure(go.Scatter(x=tr.Exit, y=tr.Cum_Rs, mode="lines", line=dict(color="#1f6feb")))
    f.update_layout(height=280, margin=dict(l=0, r=0, t=30, b=0), title=f"Cumulative P&L with ₹{p['stake']:,.0f} per trade (trades can overlap)", yaxis_title="₹")
    st.plotly_chart(f, key="bt_eq")
    h = go.Figure(go.Histogram(x=tr.Ret * 100, nbinsx=40, marker_color="#8957e5"))
    h.update_layout(height=240, margin=dict(l=0, r=0, t=30, b=0), title="Distribution of returns per trade (% of premium)")
    st.plotly_chart(h, key="bt_hist")
    st.download_button("Download all trades (CSV)", tr.to_csv(index=False), "backtest_trades.csv")


def page_backtest():
    head("Backtest", "Test the Call / Put rules on years of history before risking money. Bank Nifty index options are simulated with Black-Scholes, so read the limits below.")
    st.warning("Historical option prices are not available for free, so premiums are simulated from Bank Nifty's own 30-day volatility (times the IV setting) plus slippage. "
               "Real IV crush and skew are not modelled. The direction test and the comparison with random entries are the most reliable outputs.")
    c = st.columns(3)
    what = c[0].selectbox("Test on", ["Bank Nifty index", "Bank heavyweight stocks", "Both"])
    years = c[1].selectbox("History", [5, 8, 10], index=1)
    straddle = c[2].checkbox("Include straddle signals", False)
    with st.expander("Rules and assumptions", expanded=False):
        q = st.columns(4)
        dte = q[0].number_input("Days to expiry at entry", 20, 60, 35)
        tp = q[1].number_input("Target (% gain)", 20, 300, 75) / 100
        sl = q[2].number_input("Stop (% loss)", 10, 80, 35) / 100
        ms = q[3].number_input("Min signal score", 55, 100, 70)
        q = st.columns(4)
        ivm = q[0].number_input("IV vs 30-day volatility (x)", 0.7, 2.0, 1.1, 0.05)
        slp = q[1].number_input("Slippage per side (%)", 0.0, 10.0, 2.0, 0.5) / 100
        tm = q[2].number_input("No-progress exit after (days)", 5, 30, 10)
        stake = q[3].number_input("Stake per trade (₹)", 500, 1_000_000, 3500, 500)
    sens = st.checkbox("Also run a sensitivity test over IV and slippage (slower)", False)
    if st.button("Run backtest", type="primary"):
        syms = (["^NSEBANK"] if what != "Bank heavyweight stocks" else []) + (list(FP.bank_symbols()) if what != "Bank Nifty index" else [])
        pr = dict(dte=int(dte), target=tp, stop=sl, min_score=int(ms), iv_mult=ivm, slippage=slp, straddle=straddle, time_days=int(tm), stake=float(stake))
        with st.spinner(f"Downloading {years} years of prices for {len(syms)} symbol(s)..."):
            px = BT.load_prices(syms, period=f"{years}y")
        if not px:
            st.error("Could not download price history from Yahoo Finance.")
            return
        bar = st.progress(0.0, "Simulating trades...")
        res = BT.run_backtest(px, pr, progress=lambda f: bar.progress(min(f, 1.0), "Simulating trades..."))
        bar.empty()
        st.session_state["bt"] = (res, len(px), years)
        if sens:
            rows = []
            for iv_ in (0.9, 1.1, 1.3):
                for sl_ in (0.01, 0.02, 0.04):
                    r_ = BT.run_backtest(px, {**pr, "iv_mult": iv_, "slippage": sl_})
                    rows.append({"IV vs HV (x)": iv_, "Slippage %": sl_ * 100, "Trades": r_["metrics"].get("trades", 0), "Avg return %": round(r_["metrics"].get("mean", np.nan), 1)})
            st.session_state["bt_sens"] = pd.DataFrame(rows).pivot(index="IV vs HV (x)", columns="Slippage %", values="Avg return %")
    out = st.session_state.get("bt")
    if out:
        res, n, yrs = out
        st.success(f"Tested {n} symbol(s) over up to {yrs} years.")
        show_backtest(res)
        if st.session_state.get("bt_sens") is not None:
            st.markdown("**Sensitivity: average return per trade (%) for different IV and slippage assumptions**")
            st.dataframe(st.session_state["bt_sens"])
            st.caption("If the result flips from positive to negative inside a plausible range, the edge depends on the model assumptions and should not be trusted.")


def page_tp():
    TPP.render(chain_for, default_capital=float(opt_cap), default_index="BANKNIFTY")


def page_lab():
    BNL.render(chain_for, default_capital=50000.0)


def page_swing():
    SWP.render(float(swing_cap), float(risk_pct), float(cost_pct))


ROUTES = {PG_TP: page_tp, PG_LAB: page_lab, PG_INTRADAY: IDP.render_intraday_page, PG_SWING: page_swing, "🌐 Market report": page_market, "🔎 Stock scanner": page_scanner, "🔬 Stock analysis": page_analysis, "📈 Live chart": page_live,
          "🧾 Option chain & OI": page_chain, PG_OPT: lambda: page_options(bn=BN), PG_COACH: page_coach, "📒 Swing journal": page_journal,
          "📝 Paper trading": page_paper, "🏠 Dashboard": page_dashboard, "🏦 FII/DII footprint": page_footprint, "🧪 Backtest": page_backtest,
          "📒 Journal & paper": page_log}
ROUTES[page]()

