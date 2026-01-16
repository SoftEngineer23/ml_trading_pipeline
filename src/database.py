"""SQLite database for trade logging."""

import os
import sqlite3
from datetime import datetime
import pandas as pd

import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DB_PATH


def get_connection():
    """Get database connection."""
    return sqlite3.connect(DB_PATH)


def init_database():
    """Initialize database with trades table."""
    conn = get_connection()
    cursor = conn.cursor()

    cursor.execute('''
        CREATE TABLE IF NOT EXISTS trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            timestamp TEXT NOT NULL,
            ticker TEXT NOT NULL,
            direction TEXT NOT NULL,
            confidence REAL NOT NULL,
            entry_price REAL,
            exit_price REAL,
            return_pct REAL,
            outcome TEXT,
            sample_type TEXT DEFAULT 'live',
            created_at TEXT DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    conn.commit()
    conn.close()
    print(f"Database initialized at {DB_PATH}")


def insert_trade(ticker, direction, confidence, entry_price=None,
                 exit_price=None, return_pct=None, outcome=None,
                 sample_type='live', trade_date=None):
    """
    Insert a new trade record.

    Args:
        ticker: Ticker symbol
        direction: 'LONG' or 'SHORT'
        confidence: Model confidence score
        entry_price: Entry price (optional)
        exit_price: Exit price (optional)
        return_pct: Return percentage (optional)
        outcome: 'WIN' or 'LOSS' (optional)
        sample_type: 'in_sample', 'out_of_sample', or 'live'
        trade_date: Date of the trade (optional, defaults to now)

    Returns:
        ID of inserted trade
    """
    conn = get_connection()
    cursor = conn.cursor()

    timestamp = trade_date if trade_date else datetime.now().isoformat()

    cursor.execute('''
        INSERT INTO trades (timestamp, ticker, direction, confidence,
                          entry_price, exit_price, return_pct, outcome, sample_type)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
    ''', (timestamp, ticker, direction, confidence, entry_price,
          exit_price, return_pct, outcome, sample_type))

    trade_id = cursor.lastrowid
    conn.commit()
    conn.close()

    return trade_id


def update_trade(trade_id, exit_price=None, return_pct=None, outcome=None):
    """
    Update an existing trade with exit info.

    Args:
        trade_id: ID of trade to update
        exit_price: Exit price
        return_pct: Return percentage
        outcome: 'WIN' or 'LOSS'
    """
    conn = get_connection()
    cursor = conn.cursor()

    updates = []
    values = []

    if exit_price is not None:
        updates.append("exit_price = ?")
        values.append(exit_price)
    if return_pct is not None:
        updates.append("return_pct = ?")
        values.append(return_pct)
    if outcome is not None:
        updates.append("outcome = ?")
        values.append(outcome)

    if updates:
        values.append(trade_id)
        query = f"UPDATE trades SET {', '.join(updates)} WHERE id = ?"
        cursor.execute(query, values)
        conn.commit()

    conn.close()


def get_all_trades():
    """
    Get all trades as DataFrame.

    Returns:
        DataFrame with all trades
    """
    conn = get_connection()
    df = pd.read_sql_query("SELECT * FROM trades ORDER BY timestamp DESC", conn)
    conn.close()
    return df


def get_trade_stats():
    """
    Calculate trade statistics.

    Returns:
        Dict with trade statistics
    """
    df = get_all_trades()

    if len(df) == 0:
        return {
            'total_trades': 0,
            'win_rate': 0,
            'avg_return': 0,
            'total_return': 0,
            'avg_confidence': 0
        }

    completed = df[df['outcome'].notna()]

    stats = {
        'total_trades': len(df),
        'completed_trades': len(completed),
        'win_rate': (completed['outcome'] == 'WIN').mean() if len(completed) > 0 else 0,
        'avg_return': completed['return_pct'].mean() if len(completed) > 0 else 0,
        'total_return': completed['return_pct'].sum() if len(completed) > 0 else 0,
        'avg_confidence': df['confidence'].mean(),
        'long_trades': (df['direction'] == 'LONG').sum(),
        'short_trades': (df['direction'] == 'SHORT').sum()
    }

    return stats


def get_recent_trades(n=10):
    """Get n most recent trades."""
    conn = get_connection()
    df = pd.read_sql_query(
        f"SELECT * FROM trades ORDER BY timestamp DESC LIMIT {n}",
        conn
    )
    conn.close()
    return df


if __name__ == "__main__":
    # Test the module
    init_database()

    # Insert some test trades
    trade_id = insert_trade(
        ticker="SPY",
        direction="LONG",
        confidence=0.75,
        entry_price=450.00
    )

    # Update with exit
    update_trade(
        trade_id,
        exit_price=455.00,
        return_pct=1.11,
        outcome="WIN"
    )

    # Insert another trade
    insert_trade(
        ticker="SPY",
        direction="SHORT",
        confidence=0.72,
        entry_price=455.00,
        exit_price=452.00,
        return_pct=0.66,
        outcome="WIN"
    )

    # Show stats
    print("\nTrade Statistics:")
    stats = get_trade_stats()
    for k, v in stats.items():
        print(f"  {k}: {v}")

    # Show recent trades
    print("\nRecent Trades:")
    print(get_recent_trades())
