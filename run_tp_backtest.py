"""run_tp_backtest.py - command-line backtest of the Trend + Pullback + Momentum strategy.

Usage (Windows):
    python run_tp_backtest.py --csv my_5min_candles.csv --lot 30
    python run_tp_backtest.py --ticker ^NSEBANK            (Yahoo gives only the last ~60 days of 5-minute data)
    python run_tp_backtest.py --csv x.csv --out report.csv   (also saves every trade)

CSV columns: Datetime (or Date/Timestamp), Open, High, Low, Close[, Volume]; times are read as Asia/Kolkata.
This is an UNDERLYING-signal backtest with MODELLED option premiums. It is not proof of option profitability."""
import argparse
import sys

import pandas as pd

import tp_backtest as BT
import trend_pullback_strategy as S


def load_candles(args) -> pd.DataFrame:
    if args.csv:
        with open(args.csv, "rb") as fh:
            d = BT.parse_candle_csv(fh.read())
        if d is None:
            sys.exit("Could not read the CSV: need a time column and Open/High/Low/Close columns.")
        return d
    import yfinance as yf
    raw = yf.Ticker(args.ticker).history(period="60d", interval="5m")
    if raw is None or raw.empty:
        sys.exit("No data from Yahoo Finance (blocked or offline). Use --csv with your own candles.")
    return S.to_ist_naive(raw[["Open", "High", "Low", "Close", "Volume"]])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", help="5-minute candle CSV file")
    ap.add_argument("--ticker", default="^NSEBANK", help="Yahoo ticker when no CSV is given (^NSEBANK or ^NSEI)")
    ap.add_argument("--lot", type=int, default=30, help="lot size used for the modelled rupee P&L (verify with NSE)")
    ap.add_argument("--iv", type=float, default=0.15, help="assumed annual IV for modelled premiums")
    ap.add_argument("--dte", type=float, default=30.0, help="assumed days to expiry of the modelled option")
    ap.add_argument("--out", help="save all trades to this CSV")
    a = ap.parse_args(argv)
    res = BT.run_backtest(load_candles(a), bcfg=BT.BTConfig(lot=a.lot, assumed_iv=a.iv, assumed_dte=a.dte))
    for n in res["notes"]:
        print("NOTE:", n)
    tr = res["trades"]
    if tr.empty:
        print("No completed trades.")
        return 0
    m = BT.metrics(tr)
    print(f"\nTrades {m['trades']} | wins {m['wins']} | losses {m['losses']} | win rate {m['win_rate']:.1f}%")
    print(f"Expectancy {m['expectancy_R']:+.2f}R | profit factor {m['profit_factor_R']:.2f} | max drawdown {m['max_dd_R']:.1f}R | max consecutive losses {m['max_consec_losses']}")
    print(f"Modelled 1-lot P&L: gross Rs {m['gross_money']:,.0f} | charges+slippage Rs {m['costs_money']:,.0f} | net Rs {m['net_money']:,.0f}")
    print("\nBy segment (chronological train / validation / unseen test):")
    print(BT.segment_table(tr).round(2).to_string(index=False))
    print("\nBy market regime:")
    print(BT.regime_table(tr).round(2).to_string(index=False))
    print("\nRead this carefully:")
    for line in BT.verdict(tr):
        print(" -", line)
    if a.out:
        tr.to_csv(a.out, index=False)
        print("\nTrades saved to", a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
