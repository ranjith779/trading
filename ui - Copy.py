"""ui.py - look and feel helpers: CSS, market-open status (IST), data-health panel, small widgets."""
import datetime as dt

import streamlit as st

IST = dt.timezone(dt.timedelta(hours=5, minutes=30))

CSS = """
<style>
.block-container {padding-top: 1.2rem; max-width: 1450px;}
h1 {font-size: 1.75rem !important; margin-bottom: 0.1rem;}
h2, h3 {margin-top: 0.6rem;}
[data-testid="stMetric"] {background: rgba(128,128,128,0.07); border: 1px solid rgba(128,128,128,0.22);
    border-radius: 12px; padding: 10px 14px;}
[data-testid="stMetricLabel"] p {font-size: 0.78rem; opacity: 0.8;}
[data-testid="stSidebar"] {min-width: 290px;}
[data-testid="stSidebar"] [role="radiogroup"] label {padding: 5px 8px; border-radius: 8px;}
[data-testid="stSidebar"] [role="radiogroup"] label:hover {background: rgba(128,128,128,0.12);}
.chip {display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: 0.78rem; font-weight: 600; margin-right: 6px;}
.chip.green {background: rgba(45,164,78,0.16); color: #2da44e;}
.chip.red {background: rgba(229,83,75,0.16); color: #e5534b;}
.chip.amber {background: rgba(240,136,62,0.18); color: #f0883e;}
.chip.grey {background: rgba(128,128,128,0.18);}
.hero {background: linear-gradient(135deg, rgba(31,111,235,0.14), rgba(137,87,229,0.10)); border: 1px solid rgba(128,128,128,0.22);
    border-radius: 14px; padding: 14px 18px; margin-bottom: 10px;}
.hero .big {font-size: 2rem; font-weight: 700; line-height: 1.1;}
.hero .sub {opacity: 0.75; font-size: 0.85rem;}
.readrow {padding: 6px 10px; border-left: 4px solid rgba(128,128,128,0.4); margin: 4px 0; border-radius: 4px; background: rgba(128,128,128,0.06);}
.readrow.green {border-left-color: #2da44e;} .readrow.red {border-left-color: #e5534b;} .readrow.amber {border-left-color: #f0883e;}
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def now_ist():
    return dt.datetime.now(IST)


def market_status(now=None):
    """('Open' | 'Pre-open' | 'Closed', chip colour, detail). Holidays are NOT checked."""
    now = now or now_ist()
    t = now.time()
    if now.weekday() >= 5:
        return "Closed", "grey", "Weekend"
    if dt.time(9, 0) <= t < dt.time(9, 15):
        return "Pre-open", "amber", "Opens 9:15"
    if dt.time(9, 15) <= t <= dt.time(15, 30):
        return "Open", "green", "Closes 15:30"
    return "Closed", "grey", "Opens 9:15 next trading day" if t > dt.time(15, 30) else "Opens 9:15"


def chip(text, colour="grey"):
    return f'<span class="chip {colour}">{text}</span>'


def readrow(colour, text):
    """One line of the 'today's read' scoreboard. colour: green / amber / red."""
    st.markdown(f'<div class="readrow {colour}">{text}</div>', unsafe_allow_html=True)


# ───────────── data health (which feeds worked on the last run) ─────────────
def health(name, ok, detail=""):
    st.session_state.setdefault("_health", {})[name] = (bool(ok), detail)


def health_panel():
    h = st.session_state.get("_health", {})
    if not h:
        st.caption("Open a page to see which data feeds are working.")
        return
    for name, (ok, detail) in sorted(h.items()):
        st.markdown(f"{'🟢' if ok else '🔴'} **{name}** {('· ' + detail) if detail else ''}")
    st.caption("Red means the feed did not respond (NSE often blocks scripts). Use the CSV upload for the option chain.")


def stretch_kwargs() -> dict:
    """Full-width kwargs that work on old and new Streamlit (use_container_width is deprecated from 1.50)."""
    try:
        major, minor = (int(x) for x in st.__version__.split(".")[:2])
    except Exception:
        return {"use_container_width": True}
    return {"width": "stretch"} if (major, minor) >= (1, 50) else {"use_container_width": True}


FULL = stretch_kwargs()
