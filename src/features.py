"""Feature engineering with generic technical indicators."""

import os
import pandas as pd
import pandas_ta as ta
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import (
    TICKER, PROCESSED_DATA_DIR,
    RSI_LENGTH, EMA_SHORT, EMA_LONG, ATR_LENGTH,
    VOLATILITY_WINDOW, VOLUME_WINDOW
)


def load_processed_data(ticker=TICKER):
    """Load processed data from parquet."""
    filename = f"{ticker.replace('=', '_')}_processed.parquet"
    filepath = os.path.join(PROCESSED_DATA_DIR, filename)

    if not os.path.exists(filepath):
        raise FileNotFoundError(f"Processed data not found: {filepath}")

    return pd.read_parquet(filepath)


def add_features(df):
    """
    Add technical indicator features to DataFrame.

    These are generic indicators - not the proprietary features
    used in the live trading system.

    Args:
        df: OHLCV DataFrame

    Returns:
        DataFrame with added feature columns
    """
    df = df.copy()

    # RSI - Relative Strength Index
    df['rsi'] = ta.rsi(df['Close'], length=RSI_LENGTH)

    # EMAs and crossover
    df['ema_short'] = ta.ema(df['Close'], length=EMA_SHORT)
    df['ema_long'] = ta.ema(df['Close'], length=EMA_LONG)
    df['ema_crossover'] = (df['ema_short'] > df['ema_long']).astype(int)

    # ATR - Average True Range (volatility)
    df['atr'] = ta.atr(df['High'], df['Low'], df['Close'], length=ATR_LENGTH)

    # Rolling volatility (standard deviation of returns)
    df['returns'] = df['Close'].pct_change()
    df['volatility'] = df['returns'].rolling(VOLATILITY_WINDOW).std()

    # Volume ratio (current vs average)
    df['volume_sma'] = df['Volume'].rolling(VOLUME_WINDOW).mean()
    df['volume_ratio'] = df['Volume'] / df['volume_sma']

    # Price momentum
    df['momentum_5'] = df['Close'].pct_change(5)
    df['momentum_10'] = df['Close'].pct_change(10)

    # Distance from EMAs (normalized)
    df['dist_ema_short'] = (df['Close'] - df['ema_short']) / df['Close']
    df['dist_ema_long'] = (df['Close'] - df['ema_long']) / df['Close']

    # MACD
    macd = ta.macd(df['Close'])
    if macd is not None:
        df['macd'] = macd.iloc[:, 0]  # MACD line
        df['macd_signal'] = macd.iloc[:, 1]  # Signal line
        df['macd_hist'] = macd.iloc[:, 2]  # Histogram

    return df


def create_target(df, lookahead=3):
    """
    Create target variable for prediction.

    Target: 1 if price moves >= 1 ATR within next `lookahead` candles, 0 otherwise.
    This captures meaningful price moves, not just direction.

    Args:
        df: DataFrame with OHLCV and ATR
        lookahead: Number of candles to look ahead

    Returns:
        DataFrame with 'target' column added
    """
    df = df.copy()

    # Ensure ATR exists
    if 'atr' not in df.columns:
        df['atr'] = ta.atr(df['High'], df['Low'], df['Close'], length=ATR_LENGTH)

    # Calculate max price move in next `lookahead` candles
    future_highs = df['High'].shift(-1).rolling(window=lookahead, min_periods=1).max().shift(-lookahead + 1)
    future_lows = df['Low'].shift(-1).rolling(window=lookahead, min_periods=1).min().shift(-lookahead + 1)

    # Max move up or down from current close
    df['max_up_move'] = future_highs - df['Close']
    df['max_down_move'] = df['Close'] - future_lows
    df['max_move'] = np.maximum(df['max_up_move'], df['max_down_move'])

    # Target: 1 if max move >= 1 ATR
    df['target'] = np.where(
        df['max_move'].isna() | df['atr'].isna(),
        np.nan,
        (df['max_move'] >= df['atr']).astype(int)
    )

    return df


def get_feature_columns():
    """Return list of feature column names."""
    return [
        'rsi', 'ema_crossover', 'atr', 'volatility', 'volume_ratio',
        'momentum_5', 'momentum_10', 'dist_ema_short', 'dist_ema_long',
        'macd', 'macd_signal', 'macd_hist'
    ]


def prepare_features(df):
    """
    Full feature preparation pipeline.

    Args:
        df: OHLCV DataFrame

    Returns:
        DataFrame with features and target, NaN rows dropped
    """
    df = add_features(df)
    df = create_target(df)

    # Drop rows with NaN (from rolling calculations and target shift)
    feature_cols = get_feature_columns()
    required_cols = feature_cols + ['target']
    df = df.dropna(subset=required_cols)

    print(f"Prepared {len(df)} samples with {len(feature_cols)} features")
    return df


def feature_pipeline(ticker=TICKER):
    """Run full feature engineering pipeline."""
    df = load_processed_data(ticker)
    df = prepare_features(df)
    return df


if __name__ == "__main__":
    # Test the module
    df = feature_pipeline()
    print(f"\nFeature data shape: {df.shape}")
    print(f"\nFeature columns: {get_feature_columns()}")
    print(f"\nTarget distribution:\n{df['target'].value_counts(normalize=True)}")
    print(f"\nSample:\n{df[get_feature_columns()].head()}")
