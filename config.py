"""Central configuration for the financial prediction framework."""

import os

# Paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")
MODEL_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODEL_DIR, "xgb_model.pkl")
DB_PATH = os.path.join(BASE_DIR, "trades.db")

# Data settings
TICKER = "SPY"
INTERVAL = "1h"
START_DATE = "2024-01-31"
END_DATE = "2025-12-31"

# Model settings
CONFIDENCE_THRESHOLD = 0.70
TRAIN_END_DATE = "2025-06-01"
RANDOM_STATE = 42

# Feature settings
RSI_LENGTH = 14
EMA_SHORT = 10
EMA_LONG = 50
ATR_LENGTH = 14
VOLATILITY_WINDOW = 20
VOLUME_WINDOW = 20
