"""Main pipeline orchestrator for the futures prediction framework."""

import argparse
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import TICKER, CONFIDENCE_THRESHOLD, TRAIN_END_DATE
from src.data_collection import fetch_and_save, load_raw_data
from src.preprocessing import preprocess_pipeline
from src.features import feature_pipeline, get_feature_columns
from src.model import train_model, save_model, load_model, predict, get_feature_importance
from src.signals import generate_signals, backtest_signals
from src.database import init_database, insert_trade, get_trade_stats


def run_data_pipeline():
    """Fetch and preprocess data."""
    print("=" * 60)
    print("STEP 1: Data Collection")
    print("=" * 60)
    df, _ = fetch_and_save()

    print("\n" + "=" * 60)
    print("STEP 2: Preprocessing")
    print("=" * 60)
    df, _ = preprocess_pipeline()

    return df


def run_full_pipeline():
    """Run the complete pipeline with proper train/test split."""
    print("\n" + "=" * 60)
    print("FUTURES PREDICTION FRAMEWORK - FULL PIPELINE")
    print("=" * 60 + "\n")

    # Initialize database
    init_database()

    # Step 1-2: Data collection and preprocessing
    run_data_pipeline()

    # Step 3: Feature engineering
    print("\n" + "=" * 60)
    print("STEP 3: Feature Engineering")
    print("=" * 60)
    df = feature_pipeline()

    # Step 4: Split into train/test by date
    print("\n" + "=" * 60)
    print("STEP 4: Train/Test Split")
    print("=" * 60)
    train_end = TRAIN_END_DATE
    train_df = df[df.index <= train_end]
    test_df = df[df.index > train_end]

    print(f"Train period: {train_df.index.min().date()} to {train_df.index.max().date()} ({len(train_df)} samples)")
    print(f"Test period:  {test_df.index.min().date()} to {test_df.index.max().date()} ({len(test_df)} samples)")

    # Step 5: Train model on training data only
    print("\n" + "=" * 60)
    print("STEP 5: Model Training (In-Sample Only)")
    print("=" * 60)
    feature_cols = get_feature_columns()
    X_train = train_df[feature_cols]
    y_train = train_df['target']

    model, cv_scores = train_model(X_train, y_train)
    save_model(model)

    print("\nFeature Importance:")
    importance = get_feature_importance(model, feature_cols)
    print(importance.head(10))

    # Step 6: Generate predictions on both sets
    print("\n" + "=" * 60)
    print("STEP 6: Signal Generation")
    print("=" * 60)

    # In-sample predictions
    X_train = train_df[feature_cols]
    train_predictions = predict(model, X_train)
    train_signals = generate_signals(train_predictions)

    # Out-of-sample predictions
    X_test = test_df[feature_cols]
    test_predictions = predict(model, X_test)
    test_signals = generate_signals(test_predictions)

    # Step 7: Backtest both sets
    print("\n" + "=" * 60)
    print("STEP 7: Backtest Results")
    print("=" * 60)

    print("\n--- In-Sample Performance (2021-2024) ---")
    train_metrics = backtest_signals(train_df, train_signals)

    print("\n--- Out-of-Sample Performance (2025) ---")
    test_metrics = backtest_signals(test_df, test_signals)

    # Step 8: Log all trades to database
    print("\n" + "=" * 60)
    print("STEP 8: Logging Trades to Database")
    print("=" * 60)

    # Log in-sample trades
    in_sample_count = log_all_trades(train_df, train_signals, 'in_sample')
    print(f"Logged {in_sample_count} in-sample trades")

    # Log out-of-sample trades
    out_sample_count = log_all_trades(test_df, test_signals, 'out_of_sample')
    print(f"Logged {out_sample_count} out-of-sample trades")

    # Print summary
    print("\n" + "=" * 60)
    print("PIPELINE COMPLETE - SUMMARY")
    print("=" * 60)
    print(f"\nIn-Sample (2021-2024):")
    print(f"  Total Return: {train_metrics['total_return']:.2%}")
    print(f"  Sharpe Ratio: {train_metrics['sharpe_ratio']:.2f}")
    print(f"  Win Rate: {train_metrics['win_rate']:.2%}")
    print(f"  Trades: {train_metrics['n_trades']}")

    print(f"\nOut-of-Sample (2025):")
    print(f"  Total Return: {test_metrics['total_return']:.2%}")
    print(f"  Sharpe Ratio: {test_metrics['sharpe_ratio']:.2f}")
    print(f"  Win Rate: {test_metrics['win_rate']:.2%}")
    print(f"  Trades: {test_metrics['n_trades']}")

    return {
        'model': model,
        'train_data': train_df,
        'test_data': test_df,
        'train_signals': train_signals,
        'test_signals': test_signals,
        'train_metrics': train_metrics,
        'test_metrics': test_metrics
    }


def log_all_trades(df, signals_df, sample_type):
    """
    Log all trades from backtest to database.

    Args:
        df: OHLCV DataFrame
        signals_df: DataFrame with signals
        sample_type: 'in_sample' or 'out_of_sample'

    Returns:
        Number of trades logged
    """
    combined = df.copy()
    combined['signal'] = signals_df['signal']
    combined['confidence'] = signals_df['confidence']
    combined['returns'] = combined['Close'].pct_change()

    # Calculate trade returns (signal from previous day * today's return)
    combined['trade_return'] = combined['signal'].shift(1) * combined['returns']

    trade_count = 0

    for i in range(1, len(combined)):
        prev_signal = combined['signal'].iloc[i - 1]

        if prev_signal != 0:
            trade_date = str(combined.index[i].date())
            direction = 'LONG' if prev_signal == 1 else 'SHORT'
            confidence = float(combined['confidence'].iloc[i - 1])
            entry_price = float(combined['Close'].iloc[i - 1])
            exit_price = float(combined['Close'].iloc[i])
            trade_return = combined['trade_return'].iloc[i]
            return_pct = float(trade_return * 100) if not pd.isna(trade_return) else 0.0
            outcome = 'WIN' if trade_return > 0 else 'LOSS'

            insert_trade(
                ticker=TICKER,
                direction=direction,
                confidence=confidence,
                entry_price=entry_price,
                exit_price=exit_price,
                return_pct=return_pct,
                outcome=outcome,
                sample_type=sample_type,
                trade_date=trade_date
            )
            trade_count += 1

    return trade_count


def run_prediction_only():
    """Run prediction on latest data using existing model."""
    print("\n" + "=" * 60)
    print("PREDICTION ONLY MODE")
    print("=" * 60 + "\n")

    # Fetch latest data
    fetch_and_save()
    preprocess_pipeline()

    # Generate prediction
    df = feature_pipeline()
    model = load_model()

    feature_cols = get_feature_columns()
    X = df[feature_cols].iloc[[-1]]

    predictions = predict(model, X)
    signals = generate_signals(predictions)

    latest = signals.iloc[0]
    signal_name = {1: 'LONG', -1: 'SHORT', 0: 'NO_TRADE'}[int(latest['signal'])]

    print(f"Date: {X.index[0].date()}")
    print(f"Signal: {signal_name}")
    print(f"Confidence: {latest['confidence']:.1%}")
    print(f"Prob Up: {latest['prob_up']:.1%}")
    print(f"Prob Down: {latest['prob_down']:.1%}")

    return latest


# Need pandas for log_all_trades
import pandas as pd


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Futures Prediction Framework")
    parser.add_argument(
        '--mode',
        choices=['full', 'predict'],
        default='full',
        help='Pipeline mode: full or predict'
    )

    args = parser.parse_args()

    if args.mode == 'full':
        run_full_pipeline()
    elif args.mode == 'predict':
        run_prediction_only()
