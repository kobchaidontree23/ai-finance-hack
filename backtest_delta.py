"""SMA crossover backtest for DELTA.BK (Delta Electronics Thailand, SET)."""

import yfinance as yf
import pandas as pd

TICKER = "DELTA.BK"
SHORT_WINDOW = 50
LONG_WINDOW = 200
INITIAL_CAPITAL = 1_000_000  # THB
PERIOD = "5y"


def run_backtest():
    data = yf.download(TICKER, period=PERIOD, interval="1d", auto_adjust=True)
    if data.empty:
        raise SystemExit(f"No data returned for {TICKER}")

    close = data["Close"].squeeze()
    df = pd.DataFrame(index=close.index)
    df["close"] = close
    df["sma_short"] = close.rolling(SHORT_WINDOW).mean()
    df["sma_long"] = close.rolling(LONG_WINDOW).mean()
    df = df.dropna()

    df["signal"] = (df["sma_short"] > df["sma_long"]).astype(int)
    df["position"] = df["signal"].shift(1).fillna(0)

    df["daily_return"] = df["close"].pct_change().fillna(0)
    df["strategy_return"] = df["daily_return"] * df["position"]

    df["buy_hold_equity"] = INITIAL_CAPITAL * (1 + df["daily_return"]).cumprod()
    df["strategy_equity"] = INITIAL_CAPITAL * (1 + df["strategy_return"]).cumprod()

    trades = df["position"].diff().fillna(0)
    n_trades = int((trades != 0).sum())

    strategy_total_return = df["strategy_equity"].iloc[-1] / INITIAL_CAPITAL - 1
    buy_hold_total_return = df["buy_hold_equity"].iloc[-1] / INITIAL_CAPITAL - 1

    running_max = df["strategy_equity"].cummax()
    drawdown = df["strategy_equity"] / running_max - 1
    max_drawdown = drawdown.min()

    daily_std = df["strategy_return"].std()
    sharpe = (df["strategy_return"].mean() / daily_std) * (252 ** 0.5) if daily_std else float("nan")

    print(f"Backtest: {TICKER} SMA({SHORT_WINDOW}/{LONG_WINDOW}) crossover")
    print(f"Period: {df.index[0].date()} to {df.index[-1].date()}")
    print(f"Trades: {n_trades}")
    print(f"Initial capital: {INITIAL_CAPITAL:,.0f} THB")
    print(f"Final strategy equity: {df['strategy_equity'].iloc[-1]:,.0f} THB")
    print(f"Strategy total return: {strategy_total_return:.2%}")
    print(f"Buy & hold total return: {buy_hold_total_return:.2%}")
    print(f"Max drawdown: {max_drawdown:.2%}")
    print(f"Annualized Sharpe (rf=0): {sharpe:.2f}")

    df.to_csv("backtest_delta_results.csv")
    print("\nFull daily results saved to backtest_delta_results.csv")


if __name__ == "__main__":
    run_backtest()
