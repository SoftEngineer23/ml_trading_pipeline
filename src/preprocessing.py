"""Clean and preprocess raw OHLCV data."""

import os
import pandas as pd
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import TICKER, RAW_DATA_DIR, PROCESSED_DATA_DIR


def load_raw_data(ticker=TICKER):
    """Load raw data from parquet."""
    filename = f"{ticker.replace('=', '_')}_raw.parquet"
    filepath = os.path.join(RAW_DATA_DIR, filename)

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Raw data not found: {filepath}")

    return pd.read_parquet(filepath)


def clean_data(df):
    """
    Clean OHLCV data.

    Steps:
    - Remove rows with missing values
    - Remove duplicate indices
    - Sort by date
    - Validate OHLC relationships

    Args:
        df: Raw OHLCV DataFrame

    Returns:
        Cleaned DataFrame
    """
    print(f"Cleaning data. Starting rows: {len(df)}")

    df = df.copy()

    # Remove missing values
    initial_len = len(df)
    df = df.dropna()
    if len(df) < initial_len:
        print(f"  Dropped {initial_len - len(df)} rows with missing values")

    # Remove duplicate indices
    initial_len = len(df)
    df = df[~df.index.duplicated(keep='first')]
    if len(df) < initial_len:
        print(f"  Dropped {initial_len - len(df)} duplicate rows")

    # Sort by date
    df = df.sort_index()

    # Validate OHLC relationships (High >= Low, etc.)
    invalid_mask = (df['High'] < df['Low']) | (df['High'] < df['Open']) | (df['High'] < df['Close']) | (df['Low'] > df['Open']) | (df['Low'] > df['Close'])

    invalid_count = invalid_mask.sum()
    if invalid_count > 0:
        print(f"  Dropping {invalid_count} rows with invalid OHLC relationships")
        df = df[~invalid_mask]

    # Ensure positive volume
    df = df[df['Volume'] > 0]

    print(f"Cleaning complete. Final rows: {len(df)}")
    return df


def save_processed_data(df, ticker=TICKER):
    """
    Save processed data to parquet.

    Args:
        df: Processed DataFrame
        ticker: Ticker symbol for filename

    Returns:
        Path to saved file
    """
    os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)

    filename = f"{ticker.replace('=', '_')}_processed.parquet"
    filepath = os.path.join(PROCESSED_DATA_DIR, filename)

    df.to_parquet(filepath)
    print(f"Saved processed data to {filepath}")

    return filepath


def load_processed_data(ticker=TICKER):
    """Load processed data from parquet."""
    filename = f"{ticker.replace('=', '_')}_processed.parquet"
    filepath = os.path.join(PROCESSED_DATA_DIR, filename)

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Processed data not found: {filepath}")

    return pd.read_parquet(filepath)


def preprocess_pipeline(ticker=TICKER):
    """Run full preprocessing pipeline."""
    df = load_raw_data(ticker)
    df = clean_data(df)
    filepath = save_processed_data(df, ticker)
    return df, filepath


if __name__ == "__main__":
    # Test the module
    df, path = preprocess_pipeline()
    print(f"\nProcessed data shape: {df.shape}")
    print(f"\nSample:\n{df.head()}")
