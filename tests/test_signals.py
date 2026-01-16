"""Tests for signal generation module."""

import pytest
import pandas as pd
import numpy as np

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.signals import generate_signals


@pytest.fixture
def sample_predictions():
    """Create sample prediction data for testing."""
    n = 100
    dates = pd.date_range('2023-01-01', periods=n, freq='D')

    np.random.seed(42)

    # Create mix of confident and uncertain predictions
    predictions = np.random.randint(0, 2, n)
    confidences = np.random.uniform(0.5, 0.95, n)

    df = pd.DataFrame({
        'prediction': predictions,
        'prob_up': np.where(predictions == 1, confidences, 1 - confidences),
        'prob_down': np.where(predictions == 0, confidences, 1 - confidences),
        'confidence': confidences
    }, index=dates)

    return df


@pytest.fixture
def high_confidence_predictions():
    """Predictions where all are high confidence."""
    n = 50
    dates = pd.date_range('2023-01-01', periods=n, freq='D')

    predictions = [1, 0] * (n // 2)  # Alternating
    confidences = [0.85] * n  # All above 70%

    return pd.DataFrame({
        'prediction': predictions,
        'prob_up': [0.85 if p == 1 else 0.15 for p in predictions],
        'prob_down': [0.15 if p == 1 else 0.85 for p in predictions],
        'confidence': confidences
    }, index=dates)


@pytest.fixture
def low_confidence_predictions():
    """Predictions where all are low confidence."""
    n = 50
    dates = pd.date_range('2023-01-01', periods=n, freq='D')

    predictions = [1, 0] * (n // 2)
    confidences = [0.55] * n  # All below 70%

    return pd.DataFrame({
        'prediction': predictions,
        'prob_up': [0.55 if p == 1 else 0.45 for p in predictions],
        'prob_down': [0.45 if p == 1 else 0.55 for p in predictions],
        'confidence': confidences
    }, index=dates)


class TestGenerateSignals:
    """Tests for generate_signals function."""

    def test_returns_dataframe(self, sample_predictions):
        """Should return DataFrame."""
        result = generate_signals(sample_predictions)
        assert isinstance(result, pd.DataFrame)

    def test_adds_signal_column(self, sample_predictions):
        """Should add signal column."""
        result = generate_signals(sample_predictions)
        assert 'signal' in result.columns

    def test_signals_are_valid_values(self, sample_predictions):
        """Signals should be -1, 0, or 1."""
        result = generate_signals(sample_predictions)
        assert result['signal'].isin([-1, 0, 1]).all()

    def test_high_confidence_up_is_long(self, sample_predictions):
        """High confidence up prediction should be long signal."""
        result = generate_signals(sample_predictions, threshold=0.70)

        # Find rows with high confidence up predictions
        mask = (sample_predictions['confidence'] >= 0.70) & (sample_predictions['prediction'] == 1)

        if mask.any():
            assert (result.loc[mask, 'signal'] == 1).all()

    def test_high_confidence_down_is_short(self, sample_predictions):
        """High confidence down prediction should be short signal."""
        result = generate_signals(sample_predictions, threshold=0.70)

        # Find rows with high confidence down predictions
        mask = (sample_predictions['confidence'] >= 0.70) & (sample_predictions['prediction'] == 0)

        if mask.any():
            assert (result.loc[mask, 'signal'] == -1).all()

    def test_low_confidence_is_no_trade(self, sample_predictions):
        """Low confidence predictions should be no trade."""
        result = generate_signals(sample_predictions, threshold=0.70)

        # Find rows with low confidence
        mask = sample_predictions['confidence'] < 0.70

        if mask.any():
            assert (result.loc[mask, 'signal'] == 0).all()

    def test_all_high_confidence_produces_signals(self, high_confidence_predictions):
        """All high confidence predictions should generate signals."""
        result = generate_signals(high_confidence_predictions, threshold=0.70)
        assert (result['signal'] != 0).all()

    def test_all_low_confidence_produces_no_signals(self, low_confidence_predictions):
        """All low confidence predictions should produce no signals."""
        result = generate_signals(low_confidence_predictions, threshold=0.70)
        assert (result['signal'] == 0).all()

    def test_threshold_parameter_works(self, sample_predictions):
        """Different thresholds should produce different signal counts."""
        result_low = generate_signals(sample_predictions, threshold=0.60)
        result_high = generate_signals(sample_predictions, threshold=0.90)

        n_signals_low = (result_low['signal'] != 0).sum()
        n_signals_high = (result_high['signal'] != 0).sum()

        # Lower threshold should produce more signals
        assert n_signals_low >= n_signals_high

    def test_preserves_index(self, sample_predictions):
        """Should preserve original index."""
        result = generate_signals(sample_predictions)
        pd.testing.assert_index_equal(result.index, sample_predictions.index)

    def test_preserves_original_columns(self, sample_predictions):
        """Should preserve original columns."""
        result = generate_signals(sample_predictions)
        for col in sample_predictions.columns:
            assert col in result.columns

    def test_does_not_modify_input(self, sample_predictions):
        """Should not modify input DataFrame."""
        original_cols = list(sample_predictions.columns)
        generate_signals(sample_predictions)
        assert list(sample_predictions.columns) == original_cols

    def test_exact_threshold_is_included(self):
        """Confidence exactly at threshold should generate signal."""
        df = pd.DataFrame({
            'prediction': [1],
            'prob_up': [0.70],
            'prob_down': [0.30],
            'confidence': [0.70]
        }, index=pd.date_range('2023-01-01', periods=1))

        result = generate_signals(df, threshold=0.70)
        assert result['signal'].iloc[0] == 1

    def test_just_below_threshold_is_excluded(self):
        """Confidence just below threshold should be no trade."""
        df = pd.DataFrame({
            'prediction': [1],
            'prob_up': [0.69],
            'prob_down': [0.31],
            'confidence': [0.69]
        }, index=pd.date_range('2023-01-01', periods=1))

        result = generate_signals(df, threshold=0.70)
        assert result['signal'].iloc[0] == 0
