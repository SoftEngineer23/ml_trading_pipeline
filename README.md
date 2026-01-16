# ML Trading Pipeline

A machine learning pipeline for market prediction, demonstrating end-to-end ML system architecture.

## Dashboard

![Dashboard](dashboard.png)

## Disclaimer

**This project is for educational and portfolio demonstration purposes only.**

- This is a sanitized version of a live trading system using generic technical indicators
- There is no trading edge or alpha in this code - the features shown here are intentionally generic
- This is NOT financial advice
- Past performance is not indicative of future results
- Do not use this for actual trading decisions

The purpose of this repository is to demonstrate ML pipeline architecture and software engineering practices, not to provide a profitable trading strategy.

## What This Demonstrates

This project showcases a complete ML pipeline for time-series prediction:

```
Data Collection (yfinance)
        |
        v
Preprocessing (cleaning, parquet storage)
        |
        v
Feature Engineering (technical indicators)
        |
        v
Model Training (XGBoost with time-series CV)
        |
        v
Signal Generation (confidence threshold)
        |
        v
Trade Logging (SQLite)
        |
        v
Dashboard (performance visualization)
```

## About the Production System

This is a stripped-down, public version of a live trading system. The production system differs in several ways:

- Proprietary features (not generic technical indicators)
- Futures data with multiple timeframes
- Separate models for long and short predictions
- Additional ML and mechanical strategies in the portfolio

**Live Performance (as of Jan 2026):**
- Win Rate: ~60%
- Sharpe Ratio: ~1.89

These metrics are from the production system using proprietary features, not this public codebase.

## Technical Implementation

### Prediction Target

The model predicts whether price will move >= 1 ATR within the next 3 candles. This captures meaningful price moves rather than just direction.

### Key Design Decisions

| Decision | Rationale |
|----------|-----------|
| **Parquet storage** | Efficient columnar format for time-series data |
| **Time-series CV** | Walk-forward validation prevents lookahead bias |
| **Confidence threshold (70%)** | Filters low-quality signals |
| **Train/test split by date** | Proper OOS evaluation |
| **SQLite trade log** | Full audit trail for analysis |

### Tech Stack

- **Data**: yfinance, pandas, pyarrow
- **Features**: pandas-ta (technical indicators)
- **Model**: XGBoost
- **Validation**: scikit-learn (TimeSeriesSplit)
- **Storage**: Parquet (data), SQLite (trades)
- **Dashboard**: Flask

## Quick Start

```bash
# Clone and setup
git clone https://github.com/yourusername/ml-trading-pipeline.git
cd ml-trading-pipeline

# Create virtual environment
python -m venv venv
source venv/bin/activate  # or .\venv\Scripts\activate on Windows

# Install dependencies
pip install -r requirements.txt

# Run full pipeline
python main.py

# Launch dashboard
python dashboard/app.py
```

Dashboard available at http://localhost:5001

## Project Structure

```
ml-trading-pipeline/
|-- config.py              # Central configuration
|-- main.py                # Pipeline orchestrator
|-- requirements.txt
|-- src/
|   |-- data_collection.py # Fetch data from yfinance
|   |-- preprocessing.py   # Clean and validate data
|   |-- features.py        # Feature engineering
|   |-- model.py           # XGBoost training/prediction
|   |-- signals.py         # Signal generation
|   |-- database.py        # Trade logging
|-- dashboard/
|   |-- app.py             # Flask dashboard
|-- tests/
|   |-- test_features.py
|   |-- test_signals.py
```

## Running Tests

```bash
pytest tests/ -v
```

## License

MIT
