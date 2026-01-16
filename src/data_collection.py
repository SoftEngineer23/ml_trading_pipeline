"""Fetch OHLCV data from yfinance and save to parquet."""

import os
import yfinance as yf
import pandas as pd
from datetime import datetime

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TICKER, START_DATE, END_DATE, RAW_DATA_DIR, INTERVAL


def fetch_data(ticker=TICKER, start=START_DATE, end=END_DATE, interval=INTERVAL):
    """
    Fetch OHLCV data from yfinance.

    Args:
        ticker: Stock/futures ticker symbol
        start: Start date string (YYYY-MM-DD)
        end: End date string (YYYY-MM-DD)
        interval: Data interval (1h, 1d, etc.)

    Returns:
        DataFrame with OHLCV data
    """
    print(f"Fetching {ticker} {interval} data from {start} to {end}...")

    df = yf.download(ticker, start=start, end=end, interval=interval, progress=False)

    if df.empty:
        raise ValueError(f"No data returned for {ticker}")

    # Flatten multi-level columns if present
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    # Ensure index is datetime
    df.index = pd.to_datetime(df.index)
    df.index.name = 'Date'

    print(f"Fetched {len(df)} rows")
    return df


def save_raw_data(df, ticker=TICKER):
    """
    Save raw OHLCV data to parquet.

    Args:
        df: DataFrame with OHLCV data
        ticker: Ticker symbol for filename

    Returns:
        Path to saved file
    """
    os.makedirs(RAW_DATA_DIR, exist_ok=True)

    filename = f"{ticker.replace('=', '_')}_raw.parquet"
    filepath = os.path.join(RAW_DATA_DIR, filename)

    df.to_parquet(filepath)
    print(f"Saved raw data to {filepath}")

    return filepath


def load_raw_data(ticker=TICKER):
    """
    Load raw OHLCV data from parquet.

    Args:
        ticker: Ticker symbol

    Returns:
        DataFrame with OHLCV data
    """
    filename = f"{ticker.replace('=', '_')}_raw.parquet"
    filepath = os.path.join(RAW_DATA_DIR, filename)

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Raw data not found: {filepath}")

    df = pd.read_parquet(filepath)
    print(f"Loaded {len(df)} rows from {filepath}")

    return df


def fetch_and_save(ticker=TICKER, start=START_DATE, end=END_DATE):
    """Fetch data and save to parquet in one step."""
    df = fetch_data(ticker, start, end)
    filepath = save_raw_data(df, ticker)
    return df, filepath


if __name__ == "__main__":
    # Test the module
    df, path = fetch_and_save()
    print(f"\nData shape: {df.shape}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")
    print(f"\nSample:\n{df.head()}")
