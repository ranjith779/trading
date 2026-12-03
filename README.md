# Trader Desk v5 (Bank Nifty mode + full app + Trend-Pullback strategy + Trade lab)

Run from this folder:
    python -m pip install -r requirements.txt
    python -m streamlit run app.py        (or double-click run.bat)
Keep ALL .py files together. Your data (journal, paper trades, FII/DII history) is saved in the data/ folder.

## Bank Nifty mode (default) - 10 pages
| Page | What it does |
|---|---|
| 🏠 Dashboard | One-screen read: trend, chart setup, FII/DII bias, option-chain walls, India VIX, with a verdict; heavyweights and news in tabs |
| 🧭 Trend-pullback strategy | Rule-based CE/PE checklist (details below) |
| 🔭 Trade lab (P/L, Greeks) | NEW in v5. One-lot CE/PE: P/L at every index level and day, time decay, theta, gamma, technicals, news and the best ITM-first strike (details at the end) |
| 📈 Live chart | Auto-refreshing candlesticks (1m/5m/15m/1h/daily), EMA 9/21, prior-day high/low, day open and the option-chain call wall / put wall / max pain drawn on the chart |
| 🧾 Option chain & OI | NSE-style chain (calls | strike | puts) with OI bars, change in OI, IV, LTP; OI chart; fresh OI and build-up classification; max pain curve; IV smile; plain-language reading; send a strike to Position coach |
| 🏦 FII/DII footprint | Bias score from FII futures/options, FII/DII cash, put/call ratio and bank breadth; history; "did it work?" test |
| 🎯 Option analysis | Strategy builder with IV percentile, payoff curve, P&L heatmap, Greeks, probability of profit and trade checks |
| 🧑‍🏫 Position coach | Understand an option you hold: P&L scenarios, chart-level exits, strike comparison, English / Tamil summary |
| 🧪 Backtest | Rules tested on years of Bank Nifty (simulated premiums) vs random entries |
| 📒 Journal & paper | Real-trade journal and paper trading |

"All stocks" mode adds the stock scanner, stock analysis and works with any F&O stock for the chain, live chart and option analysis.

## If the option chain says "not reachable"
1. NSE changed its API; this version uses the new endpoints (option-chain-contract-info + option-chain-v3).
2. NSE can still block scripts. Fallback: nseindia.com/option-chain -> choose BANKNIFTY and expiry -> Download (.csv) -> upload it in the sidebar (Option chain upload). Every page then uses that file.

## Honest limits
Yahoo data can lag; NSE feeds can fail (see the Data health panel in the sidebar); option premiums outside the chain are Black-Scholes estimates; the backtest simulates premiums; no holiday calendar is built in. Educational tool, not investment advice.


---
# NEW in v4: Trend + Pullback + Momentum option-buyer strategy

Page: **🧭 Trend-pullback strategy** (NIFTY and BANKNIFTY, 5-minute candles). Educational signals only. **No real orders are ever placed (PAPER TRADING only).**

## What it does
CE BUY needs ALL of: 15-minute higher highs and higher lows; price above session VWAP; 15m EMA20 above EMA50; market not sideways and not too volatile; a pullback to VWAP / EMA20 / a broken resistance that keeps the structure intact; then a COMPLETED 5-minute bullish candle closing above the previous candle's high; entry not stretched. PE BUY is the mirror image. Otherwise NO TRADE, with the reasons listed.

| Module | Role |
|---|---|
| trend_pullback_strategy.py | Candle cleaning and validation, VWAP, EMA, ATR, 15m structure, signals, support/resistance |
| tp_options.py | Contract selection: expiry, liquidity, spread, delta range, stale/missing quote rejection, expiry-day rules |
| tp_risk.py | Position sizing, daily-loss and trade limits, Indian option charges and slippage, kill switch |
| tp_exits.py | Invalidation, target, trailing, time and session-end exits (no look-ahead) |
| tp_backtest.py | Train / validation / unseen-test backtest with regimes and metrics |
| tp_paper.py | Persistent paper trading ledger (data/tp_paper.csv) with chart snapshots |
| tp_page.py | The Streamlit page |
| run_tp_backtest.py | Command-line backtest |

## Install and run (Windows)
    cd path\to\trader_app_v4
    python -m pip install -r requirements.txt
    python -m streamlit run app.py          (or double-click run.bat)
Choose **🧭 Trend-pullback strategy** in the sidebar.

## Run the automated tests (80+ tests, mocked data, no internet needed)
    python -m pip install -r requirements-dev.txt
    python -m pytest -q                     (or double-click run_tests.bat)

## Run a historical backtest
In the app: Backtest tab (Yahoo gives about 60 days of 5-minute data, or upload your own CSV). From the command line:
    python run_tp_backtest.py --csv my_5min_candles.csv --lot 30 --out trades.csv
    python run_tp_backtest.py --ticker ^NSEBANK
Verify the lot size on the NSE website: the app does not check it for you.

## Paper trading
Signal tab, "Enter PAPER trade". Trades are saved to data\tp_paper.csv. The journal tab shows P&L after charges and exports CSV. Fills are simulated (ask plus slippage when a live chain exists, else a Black-Scholes model price, clearly labelled).

## Safety switches
Kill switch in the page, or create the file data\KILL_SWITCH, or set TP_KILL_SWITCH=1 (see .env.example). It disables signals and new paper entries. No broker keys are needed or stored.

## Sample report: how to read the numbers
The run below used SYNTHETIC (computer-generated) candles to test the code. It says nothing about real markets.

    Trades 15 | wins 5 | losses 10 | win rate 33.3%
    Expectancy -0.47R | profit factor 0.23 | max drawdown -7.6R | max consecutive losses 5
    Modelled 1-lot P&L: gross Rs -12,445 | charges+slippage Rs 3,265 | net Rs -15,710

* **R** = profit in multiples of the planned index risk. -0.47R means the average trade lost about half of the planned risk.
* **Expectancy** = average R per trade. Needs to be positive after charges, and its 90% range should stay above zero.
* **Profit factor** = gross wins divided by gross losses. Below 1 loses money.
* **Max drawdown** = worst peak-to-trough fall. Ask whether you could sit through it.
* **Segments**: train and validation come first in time; the unseen test segment is the honest check. If it is much worse, the rules were fitted to the past.
* **Charges** (default rates are editable in the Charges tab: check them against your broker contract note) (brokerage, STT, exchange fees, GST, stamp duty, slippage) are subtracted. At small size they can eat a third of gross profit.
* Fewer than about 100 trades means the result is mostly luck.

## Known limits and data requirements
* Yahoo 5-minute candles are free, unofficial and can lag; index volume is usually 0, so VWAP is an equal-weight proxy and the volume rule is skipped (the page says so).
* No historical option-chain data is available here, so the backtest is an UNDERLYING-signal test with MODELLED premiums (assumed IV, no IV change). It is not proof that option buying would have been profitable.
* NSE may block the live chain; upload the downloaded CSV in the sidebar instead. Stale or missing quotes disable contract selection.
* No exchange-holiday calendar is built in; the lot size is read from lot_sizes.csv and must be verified by you.
* Gaps, wide spreads and slippage can make a real loss larger than the planned stop. The only hard cap on a buyer's loss is the premium paid.
* Live order execution is deliberately NOT implemented.
Educational tool, not investment advice. Past results do not predict future results.


---
# NEW in v5: Trade lab (page "🔭 Trade lab (P/L, Greeks)")

Bank Nifty only, ONE lot, default capital ₹50,000 (change it under "Your capital and rules"). Educational tool: it never places orders.

| Tab | What you see |
|---|---|
| 🏆 Best strike | Ranked strikes with the reason each one passes or is rejected, the best strike, a lower-cash alternative and a risk check. If nothing fits, a debit spread is suggested instead of a far OTM strike |
| 📈 P/L map | Net profit or loss for one lot at every index level (you choose the step, down to 10 points) for Now, +1, +3, +5, +10 days and Expiry, after slippage and all charges; break-evens; heat map; IV-change what-if; CSV download |
| ⏳ Decay & Greeks | Premium left each day if the index stays put, rupees lost per day, theta by days-to-expiry, gamma and delta curves, the index move needed per day to pay the theta rent, and a what-if that splits any scenario into delta, gamma, theta, vega and charges |
| 📊 Technical | Candles with EMA 20 / EMA 50, Fibonacci levels of the last swing, volume and MACD, with a rule-by-rule score (-100 to +100) |
| 📰 News & experts | Google News headlines, scored with a finance-adjusted VADER list and split into plain news and analyst / expert-quoting headlines |

## Why the best strike is ITM, not OTM
* Strike policy defaults to **ITM only**: every OTM strike is rejected, and a hard **delta floor of 0.40** applies to every policy (so cheap, far OTM "lottery tickets" can never win).
* The score rewards delta in the 0.55-0.80 zone (25%), low theta drag as a share of premium (20%), expected return over your holding period (25%), break-even within the expected move (10%), low time value (5%), tight spread (5%) and a smaller cash outlay (10%).
* ITM options carry more intrinsic value, so time decay takes a smaller share of the premium and the probability of finishing in profit is higher. The price you pay is a larger rupee outlay.
* With ₹50,000 a near-the-money lot costs about ₹34,000-40,000 and a 30% stop loses about ₹10,000-12,000 (20-24% of capital). That breaks the textbook 1-2% rule, and the page says so in a risk banner. Paper trade first, or use the spread it suggests.
* Rules you can change: policy (ITM only / ATM or ITM / any strike), premium stop-loss %, maximum lot cost % of capital, maximum loss at the stop % of capital, holding period, weight of technicals vs news, IV and index-level overrides, lot size and slippage.

## How the direction is chosen
Technical score (EMA 20/50: 30 points, MACD: 30, Fibonacci: 20, volume: 20, rescaled when a rule has no data) and news score are blended (70/30 by default). At least +-20 gives CALL or PUT, otherwise WAIT, and conflicting scores lower the conviction. This is a heuristic count of rules, **not a probability of profit**.

## Data and limits
* Index volume from Yahoo is usually zero. The page then tries the Bank Nifty ETF (BANKBEES.NS) as a proxy; if that fails too the volume rule is skipped and the page says so.
* Without the NSE option chain, premiums are Black-Scholes estimates at one flat IV (real chains have a volatility skew) and the strike table is a model. With the chain (live or the uploaded CSV) ask prices, spreads, volume and open interest are used and IV is backed out from each premium.
* "Expert" sentiment is headline-level: it cannot hear TV experts or judge tone. Read the headlines yourself.
* The scenario P/L assumes you sell at the model value (IV unchanged unless you change it). Real exits depend on spreads, gaps and IV. Expiry settlement is approximated.
* Verify the lot size and charge rates (Charges tab on the strategy page) with your broker.
Educational tool, not investment advice.
