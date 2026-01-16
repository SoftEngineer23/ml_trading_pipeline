"""XGBoost model training, evaluation, and prediction."""

import os
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import MODEL_PATH, MODEL_DIR, RANDOM_STATE
from src.features import get_feature_columns


def train_model(X, y, n_splits=5):
    """
    Train XGBoost classifier with time-series cross-validation.

    Uses walk-forward validation to prevent lookahead bias.

    Args:
        X: Feature DataFrame
        y: Target Series
        n_splits: Number of CV splits

    Returns:
        Trained model, CV scores dict
    """
    print(f"Training model with {n_splits}-fold time-series CV...")

    # Time-series cross-validation
    tscv = TimeSeriesSplit(n_splits=n_splits)

    cv_scores = {
        'accuracy': [],
        'precision': [],
        'recall': [],
        'f1': []
    }

    # Run cross-validation
    for fold, (train_idx, val_idx) in enumerate(tscv.split(X)):
        X_train, X_val = X.iloc[train_idx], X.iloc[val_idx]
        y_train, y_val = y.iloc[train_idx], y.iloc[val_idx]

        model = XGBClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=RANDOM_STATE,
            use_label_encoder=False,
            eval_metric='logloss',
            verbosity=0
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)

        cv_scores['accuracy'].append(accuracy_score(y_val, y_pred))
        cv_scores['precision'].append(precision_score(y_val, y_pred, zero_division=0))
        cv_scores['recall'].append(recall_score(y_val, y_pred, zero_division=0))
        cv_scores['f1'].append(f1_score(y_val, y_pred, zero_division=0))

        print(f"  Fold {fold + 1}: Accuracy={cv_scores['accuracy'][-1]:.3f}, F1={cv_scores['f1'][-1]:.3f}")

    # Print average scores
    print("\nCross-validation results:")
    for metric, scores in cv_scores.items():
        print(f"  {metric}: {np.mean(scores):.3f} (+/- {np.std(scores):.3f})")

    # Train final model on all data
    print("\nTraining final model on full dataset...")
    final_model = XGBClassifier(
        n_estimators=100,
        max_depth=5,
        learning_rate=0.1,
        random_state=RANDOM_STATE,
        use_label_encoder=False,
        eval_metric='logloss',
        verbosity=0
    )
    final_model.fit(X, y)

    return final_model, cv_scores


def evaluate_model(model, X, y):
    """
    Evaluate model performance.

    Args:
        model: Trained model
        X: Feature DataFrame
        y: True labels

    Returns:
        Dict of metrics
    """
    y_pred = model.predict(X)
    y_proba = model.predict_proba(X)[:, 1]

    metrics = {
        'accuracy': accuracy_score(y, y_pred),
        'precision': precision_score(y, y_pred, zero_division=0),
        'recall': recall_score(y, y_pred, zero_division=0),
        'f1': f1_score(y, y_pred, zero_division=0)
    }

    print("\nModel Evaluation:")
    print(classification_report(y, y_pred))

    return metrics


def save_model(model, path=MODEL_PATH):
    """Save trained model to disk."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(model, path)
    print(f"Model saved to {path}")


def load_model(path=MODEL_PATH):
    """Load trained model from disk."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Model not found: {path}")
    model = joblib.load(path)
    print(f"Model loaded from {path}")
    return model


def predict(model, X):
    """
    Generate predictions with probability scores.

    Args:
        model: Trained model
        X: Feature DataFrame

    Returns:
        DataFrame with predictions and probabilities
    """
    predictions = model.predict(X)
    probabilities = model.predict_proba(X)

    result = pd.DataFrame({
        'prediction': predictions,
        'prob_down': probabilities[:, 0],
        'prob_up': probabilities[:, 1],
        'confidence': np.maximum(probabilities[:, 0], probabilities[:, 1])
    }, index=X.index)

    return result


def get_feature_importance(model, feature_names=None):
    """Get feature importance from trained model."""
    if feature_names is None:
        feature_names = get_feature_columns()

    importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    return importance


if __name__ == "__main__":
    # Test the module
    from src.features import feature_pipeline, get_feature_columns

    # Load and prepare data
    df = feature_pipeline()
    feature_cols = get_feature_columns()

    X = df[feature_cols]
    y = df['target']

    # Train model
    model, cv_scores = train_model(X, y)

    # Evaluate
    metrics = evaluate_model(model, X, y)

    # Save model
    save_model(model)

    # Show feature importance
    print("\nFeature Importance:")
    importance = get_feature_importance(model, feature_cols)
    print(importance)
