"""Generate trade signals based on model predictions and confidence threshold."""

import os
import pandas as pd
import numpy as np

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import CONFIDENCE_THRESHOLD, MODEL_PATH
from src.model import load_model, predict
from src.features import get_feature_columns


def generate_signals(predictions_df, threshold=CONFIDENCE_THRESHOLD):
    """
    Generate trade signals based on predictions and confidence.

    Signal logic:
    - If confidence > threshold and prediction = 1 (up): signal = 1 (long)
    - If confidence > threshold and prediction = 0 (down): signal = -1 (short)
    - Otherwise: signal = 0 (no trade)

    Args:
        predictions_df: DataFrame with prediction, confidence columns
        threshold: Minimum confidence to generate signal

    Returns:
        DataFrame with signal column added
    """
    df = predictions_df.copy()

    # Initialize signals to 0 (no trade)
    df['signal'] = 0

    # High confidence long signals
    long_mask = (df['confidence'] >= threshold) & (df['prediction'] == 1)
    df.loc[long_mask, 'signal'] = 1

    # High confidence short signals
    short_mask = (df['confidence'] >= threshold) & (df['prediction'] == 0)
    df.loc[short_mask, 'signal'] = -1

    # Summary
    n_long = (df['signal'] == 1).sum()
    n_short = (df['signal'] == -1).sum()
    n_no_trade = (df['signal'] == 0).sum()

    print(f"Signal generation (threshold={threshold:.0%}):")
    print(f"  Long signals: {n_long} ({n_long/len(df):.1%})")
    print(f"  Short signals: {n_short} ({n_short/len(df):.1%})")
    print(f"  No trade: {n_no_trade} ({n_no_trade/len(df):.1%})")

    return df


def get_latest_signal(df, model=None):
    """
    Get the signal for the most recent data point.

    Args:
        df: DataFrame with features
        model: Trained model (loads from disk if None)

    Returns:
        Dict with latest signal info
    """
    if model is None:
        model = load_model()

    feature_cols = get_feature_columns()
    X = df[feature_cols].iloc[[-1]]  # Last row only

    # Get prediction
    pred_df = predict(model, X)
    signal_df = generate_signals(pred_df)

    latest = signal_df.iloc[0]

    result = {
        'date': X.index[0],
        'signal': int(latest['signal']),
        'signal_name': {1: 'LONG', -1: 'SHORT', 0: 'NO_TRADE'}[int(latest['signal'])],
        'prediction': int(latest['prediction']),
        'confidence': float(latest['confidence']),
        'prob_up': float(latest['prob_up']),
        'prob_down': float(latest['prob_down'])
    }

    return result


def backtest_signals(df, signals_df):
    """
    Simple backtest of signal performance.

    Args:
        df: OHLCV DataFrame with returns
        signals_df: DataFrame with signals

    Returns:
        Dict with backtest metrics
    """
    # Merge signals with price data
    combined = df.copy()
    combined['signal'] = signals_df['signal']
    combined['returns'] = combined['Close'].pct_change()

    # Strategy returns: signal * next day return (shifted to avoid lookahead)
    combined['strategy_returns'] = combined['signal'].shift(1) * combined['returns']
    combined = combined.dropna()

    # Calculate metrics
    total_return = (1 + combined['strategy_returns']).prod() - 1
    n_trades = (combined['signal'] != 0).sum()

    # Win rate (for days we had a position)
    trade_returns = combined[combined['signal'].shift(1) != 0]['strategy_returns']
    win_rate = (trade_returns > 0).mean() if len(trade_returns) > 0 else 0

    # Sharpe ratio (annualized)
    if combined['strategy_returns'].std() > 0:
        sharpe = (combined['strategy_returns'].mean() / combined['strategy_returns'].std()) * np.sqrt(252)
    else:
        sharpe = 0

    metrics = {
        'total_return': total_return,
        'n_trades': int(n_trades),
        'win_rate': win_rate,
        'sharpe_ratio': sharpe
    }

    print("\nBacktest Results:")
    print(f"  Total Return: {total_return:.2%}")
    print(f"  Number of Trades: {n_trades}")
    print(f"  Win Rate: {win_rate:.2%}")
    print(f"  Sharpe Ratio: {sharpe:.2f}")

    return metrics


if __name__ == "__main__":
    # Test the module
    from src.features import feature_pipeline, get_feature_columns
    from src.model import load_model, predict

    # Load data and model
    df = feature_pipeline()
    model = load_model()

    # Generate predictions
    feature_cols = get_feature_columns()
    X = df[feature_cols]
    predictions = predict(model, X)

    # Generate signals
    signals = generate_signals(predictions)

    # Get latest signal
    print("\nLatest Signal:")
    latest = get_latest_signal(df, model)
    for k, v in latest.items():
        print(f"  {k}: {v}")

    # Backtest
    metrics = backtest_signals(df, signals)
