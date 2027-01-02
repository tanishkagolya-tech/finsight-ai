"""Live price loading for the app. Raw prices are never stored in the repository."""
from datetime import datetime, timezone

import pandas as pd

TICKERS = {"BTC": "BTC-USD", "ETH": "ETH-USD"}


class DataUnavailable(Exception):
    pass


def load_close(symbol: str, start: str = "2020-01-01") -> pd.Series:
    if symbol not in TICKERS:
        raise ValueError(f"Unknown symbol {symbol}; use one of {list(TICKERS)}")
    try:
        import yfinance as yf
        df = yf.download(TICKERS[symbol], start=start, progress=False, auto_adjust=True)
    except Exception as e:
        raise DataUnavailable(f"Could not download {symbol}: {e}") from e
    if df is None or df.empty:
        raise DataUnavailable(f"No data returned for {symbol}")
    df.columns = df.columns.get_level_values(0)
    close = df["Close"].dropna()
    close.index = pd.to_datetime(close.index)
    if close.index.tz is not None:
        close.index = close.index.tz_localize(None)
    if close.index[-1].date() >= datetime.now(timezone.utc).date():
        close = close.iloc[:-1]                      # today's row is incomplete
    return close