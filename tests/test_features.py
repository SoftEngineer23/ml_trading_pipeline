"""Tests for feature engineering module."""

import pytest
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.features import add_features, create_target, get_feature_columns, prepare_features
import pandas_ta as ta


@pytest.fixture
def sample_ohlcv():
    """Create sample OHLCV data for testing."""
    n = 100
    dates = pd.date_range('2023-01-01', periods=n, freq='D')

    # Create realistic price movement
    np.random.seed(42)
    returns = np.random.normal(0.001, 0.02, n)
    close = 100 * np.cumprod(1 + returns)

    data = {
        'Open': close * (1 + np.random.uniform(-0.01, 0.01, n)),
        'High': close * (1 + np.random.uniform(0, 0.02, n)),
        'Low': close * (1 - np.random.uniform(0, 0.02, n)),
        'Close': close,
        'Volume': np.random.randint(1000000, 5000000, n)
    }

    df = pd.DataFrame(data, index=dates)
    # Ensure High >= Close, Open, Low and Low <= Close, Open
    df['High'] = df[['Open', 'High', 'Close']].max(axis=1)
    df['Low'] = df[['Open', 'Low', 'Close']].min(axis=1)

    return df


class TestAddFeatures:
    """Tests for add_features function."""

    def test_adds_rsi(self, sample_ohlcv):
        """RSI feature should be added."""
        df = add_features(sample_ohlcv)
        assert 'rsi' in df.columns

    def test_adds_ema_columns(self, sample_ohlcv):
        """EMA features should be added."""
        df = add_features(sample_ohlcv)
        assert 'ema_short' in df.columns
        assert 'ema_long' in df.columns
        assert 'ema_crossover' in df.columns

    def test_adds_atr(self, sample_ohlcv):
        """ATR feature should be added."""
        df = add_features(sample_ohlcv)
        assert 'atr' in df.columns

    def test_adds_volatility(self, sample_ohlcv):
        """Volatility feature should be added."""
        df = add_features(sample_ohlcv)
        assert 'volatility' in df.columns

    def test_adds_volume_ratio(self, sample_ohlcv):
        """Volume ratio feature should be added."""
        df = add_features(sample_ohlcv)
        assert 'volume_ratio' in df.columns

    def test_adds_momentum(self, sample_ohlcv):
        """Momentum features should be added."""
        df = add_features(sample_ohlcv)
        assert 'momentum_5' in df.columns
        assert 'momentum_10' in df.columns

    def test_adds_macd(self, sample_ohlcv):
        """MACD features should be added."""
        df = add_features(sample_ohlcv)
        assert 'macd' in df.columns
        assert 'macd_signal' in df.columns
        assert 'macd_hist' in df.columns

    def test_does_not_modify_original(self, sample_ohlcv):
        """Original DataFrame should not be modified."""
        original_cols = list(sample_ohlcv.columns)
        add_features(sample_ohlcv)
        assert list(sample_ohlcv.columns) == original_cols

    def test_rsi_in_valid_range(self, sample_ohlcv):
        """RSI should be between 0 and 100."""
        df = add_features(sample_ohlcv)
        rsi_valid = df['rsi'].dropna()
        assert (rsi_valid >= 0).all()
        assert (rsi_valid <= 100).all()

    def test_ema_crossover_is_binary(self, sample_ohlcv):
        """EMA crossover should be 0 or 1."""
        df = add_features(sample_ohlcv)
        crossover = df['ema_crossover'].dropna()
        assert crossover.isin([0, 1]).all()


class TestCreateTarget:
    """Tests for create_target function."""

    def test_adds_target_column(self, sample_ohlcv):
        """Target column should be added."""
        df = add_features(sample_ohlcv)  # Need ATR first
        df = create_target(df)
        assert 'target' in df.columns

    def test_adds_max_move_column(self, sample_ohlcv):
        """Max move column should be added."""
        df = add_features(sample_ohlcv)
        df = create_target(df)
        assert 'max_move' in df.columns

    def test_target_is_binary(self, sample_ohlcv):
        """Target should be 0 or 1."""
        df = add_features(sample_ohlcv)
        df = create_target(df)
        target_valid = df['target'].dropna()
        assert target_valid.isin([0, 1]).all()

    def test_target_based_on_atr(self, sample_ohlcv):
        """Target should be 1 when max move >= ATR."""
        df = add_features(sample_ohlcv)
        df = create_target(df)

        # Check rows where we have valid data
        valid = df[df['target'].notna() & df['atr'].notna() & df['max_move'].notna()]
        for _, row in valid.iterrows():
            expected = 1 if row['max_move'] >= row['atr'] else 0
            assert row['target'] == expected

    def test_last_rows_have_nan_target(self, sample_ohlcv):
        """Last few rows should have NaN target (no future data)."""
        df = add_features(sample_ohlcv)
        df = create_target(df, lookahead=3)
        # At least the last row should be NaN
        assert pd.isna(df['target'].iloc[-1])

    def test_lookahead_parameter(self, sample_ohlcv):
        """Different lookahead values should work."""
        df = add_features(sample_ohlcv)
        df1 = create_target(df.copy(), lookahead=1)
        df5 = create_target(df.copy(), lookahead=5)

        # Both should have target columns
        assert 'target' in df1.columns
        assert 'target' in df5.columns


class TestGetFeatureColumns:
    """Tests for get_feature_columns function."""

    def test_returns_list(self):
        """Should return a list."""
        cols = get_feature_columns()
        assert isinstance(cols, list)

    def test_returns_non_empty(self):
        """Should return non-empty list."""
        cols = get_feature_columns()
        assert len(cols) > 0

    def test_all_strings(self):
        """All items should be strings."""
        cols = get_feature_columns()
        assert all(isinstance(c, str) for c in cols)


class TestPrepareFeatures:
    """Tests for prepare_features function."""

    def test_returns_dataframe(self, sample_ohlcv):
        """Should return DataFrame."""
        df = prepare_features(sample_ohlcv)
        assert isinstance(df, pd.DataFrame)

    def test_has_all_feature_columns(self, sample_ohlcv):
        """Should have all feature columns."""
        df = prepare_features(sample_ohlcv)
        feature_cols = get_feature_columns()
        for col in feature_cols:
            assert col in df.columns

    def test_has_target_column(self, sample_ohlcv):
        """Should have target column."""
        df = prepare_features(sample_ohlcv)
        assert 'target' in df.columns

    def test_no_nan_in_features(self, sample_ohlcv):
        """Feature columns should have no NaN values."""
        df = prepare_features(sample_ohlcv)
        feature_cols = get_feature_columns()
        for col in feature_cols:
            assert not df[col].isna().any()

    def test_no_nan_in_target(self, sample_ohlcv):
        """Target column should have no NaN values."""
        df = prepare_features(sample_ohlcv)
        assert not df['target'].isna().any()
