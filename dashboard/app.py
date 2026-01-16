"""Flask dashboard for trade visualization."""

import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from flask import Flask, jsonify, render_template_string
from flask_cors import CORS
import pandas as pd
import numpy as np

from config import TICKER
from src.database import init_database, get_all_trades, get_trade_stats, get_recent_trades

app = Flask(__name__)
CORS(app)

# HTML template for dashboard
DASHBOARD_HTML = '''
<!DOCTYPE html>
<html>
<head>
    <title>ML Trading Dashboard</title>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body {
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
            background: #0f0f0f;
            color: #e0e0e0;
            padding: 20px;
        }
        .container { max-width: 1400px; margin: 0 auto; }
        h1 {
            color: #fff;
            margin-bottom: 10px;
            font-size: 24px;
        }
        .subtitle {
            color: #888;
            margin-bottom: 20px;
            font-size: 14px;
        }
        .grid {
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(200px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }
        .card {
            background: #1a1a1a;
            border-radius: 12px;
            padding: 20px;
            border: 1px solid #2a2a2a;
        }
        .card h3 {
            color: #888;
            font-size: 12px;
            text-transform: uppercase;
            margin-bottom: 8px;
        }
        .card .value {
            font-size: 28px;
            font-weight: 600;
            color: #fff;
        }
        .card .value.positive { color: #22c55e; }
        .card .value.negative { color: #ef4444; }
        .card .label {
            color: #666;
            font-size: 11px;
            margin-top: 4px;
        }
        .chart-container {
            background: #1a1a1a;
            border-radius: 12px;
            padding: 20px;
            border: 1px solid #2a2a2a;
            margin-bottom: 30px;
        }
        .chart-title {
            color: #fff;
            font-size: 16px;
            margin-bottom: 15px;
        }
        .section-title {
            color: #fff;
            margin-bottom: 15px;
            font-size: 18px;
        }
        table {
            width: 100%;
            border-collapse: collapse;
            background: #1a1a1a;
            border-radius: 12px;
            overflow: hidden;
        }
        th, td {
            padding: 12px 16px;
            text-align: left;
            border-bottom: 1px solid #2a2a2a;
        }
        th {
            background: #252525;
            color: #888;
            font-size: 12px;
            text-transform: uppercase;
        }
        .long { color: #22c55e; }
        .short { color: #ef4444; }
        .win { color: #22c55e; }
        .loss { color: #ef4444; }
        .in_sample { color: #888; }
        .out_of_sample { color: #3b82f6; }
        .error-msg {
            background: #2a1a1a;
            border: 1px solid #ef4444;
            color: #ef4444;
            padding: 15px;
            border-radius: 8px;
            margin-bottom: 20px;
            display: none;
        }
    </style>
</head>
<body>
    <div class="container">
        <h1>ML Trading Dashboard</h1>
        <p class="subtitle">XGBoost Classification Model - SPY Hourly (1 ATR move prediction)</p>

        <div id="error-container" class="error-msg"></div>

        <div class="grid" id="stats-grid">
            <div class="card">
                <h3>Total Trades</h3>
                <div class="value" id="total-trades">-</div>
                <div class="label" id="trade-breakdown"></div>
            </div>
            <div class="card">
                <h3>Win Rate</h3>
                <div class="value" id="win-rate">-</div>
            </div>
            <div class="card">
                <h3>Total Return</h3>
                <div class="value" id="total-return">-</div>
            </div>
            <div class="card">
                <h3>Avg Confidence</h3>
                <div class="value" id="avg-confidence">-</div>
            </div>
            <div class="card">
                <h3>Long Trades</h3>
                <div class="value" id="long-trades">-</div>
            </div>
            <div class="card">
                <h3>Short Trades</h3>
                <div class="value" id="short-trades">-</div>
            </div>
        </div>

        <div class="chart-container">
            <div class="chart-title">Cumulative Returns</div>
            <canvas id="equity-chart" height="100"></canvas>
        </div>

        <h2 class="section-title">Recent Trades</h2>
        <table id="trades-table">
            <thead>
                <tr>
                    <th>Date</th>
                    <th>Ticker</th>
                    <th>Direction</th>
                    <th>Confidence</th>
                    <th>Entry</th>
                    <th>Exit</th>
                    <th>Return</th>
                    <th>Outcome</th>
                    <th>Sample</th>
                </tr>
            </thead>
            <tbody id="trades-body">
            </tbody>
        </table>
    </div>

    <script>
        function showError(msg) {
            const el = document.getElementById('error-container');
            el.textContent = 'Error: ' + msg;
            el.style.display = 'block';
        }

        async function loadStats() {
            try {
                const res = await fetch('/api/stats');
                const stats = await res.json();

                if (stats.error) {
                    showError(stats.error);
                    return;
                }

                document.getElementById('total-trades').textContent = stats.total_trades || 0;
                document.getElementById('trade-breakdown').textContent =
                    `${stats.in_sample_trades || 0} in-sample, ${stats.out_of_sample_trades || 0} OOS`;

                const winRate = document.getElementById('win-rate');
                const wr = stats.win_rate || 0;
                winRate.textContent = (wr * 100).toFixed(1) + '%';
                winRate.className = 'value ' + (wr >= 0.5 ? 'positive' : 'negative');

                const totalReturn = document.getElementById('total-return');
                const tr = stats.total_return || 0;
                totalReturn.textContent = tr.toFixed(2) + '%';
                totalReturn.className = 'value ' + (tr >= 0 ? 'positive' : 'negative');

                const avgConf = stats.avg_confidence || 0;
                document.getElementById('avg-confidence').textContent = (avgConf * 100).toFixed(1) + '%';

                document.getElementById('long-trades').textContent = stats.long_trades || 0;
                document.getElementById('short-trades').textContent = stats.short_trades || 0;
            } catch (e) {
                showError('Failed to load stats: ' + e.message);
            }
        }

        async function loadTrades() {
            try {
                const res = await fetch('/api/trades');
                const trades = await res.json();

                const tbody = document.getElementById('trades-body');
                tbody.innerHTML = '';

                if (!trades || trades.length === 0) {
                    tbody.innerHTML = '<tr><td colspan="9" style="text-align:center;color:#666;">No trades found</td></tr>';
                    return;
                }

                trades.forEach(trade => {
                    const row = document.createElement('tr');
                    const sampleType = trade.sample_type || 'unknown';
                    row.innerHTML = `
                        <td>${trade.timestamp ? trade.timestamp.split('T')[0] : '-'}</td>
                        <td>${trade.ticker || '-'}</td>
                        <td class="${(trade.direction || '').toLowerCase()}">${trade.direction || '-'}</td>
                        <td>${trade.confidence ? (trade.confidence * 100).toFixed(1) + '%' : '-'}</td>
                        <td>${trade.entry_price ? '$' + trade.entry_price.toFixed(2) : '-'}</td>
                        <td>${trade.exit_price ? '$' + trade.exit_price.toFixed(2) : '-'}</td>
                        <td class="${(trade.return_pct || 0) >= 0 ? 'positive' : 'negative'}">
                            ${trade.return_pct != null ? trade.return_pct.toFixed(2) + '%' : '-'}
                        </td>
                        <td class="${(trade.outcome || '').toLowerCase()}">
                            ${trade.outcome || '-'}
                        </td>
                        <td class="${sampleType.replace('-', '_')}">${sampleType}</td>
                    `;
                    tbody.appendChild(row);
                });
            } catch (e) {
                showError('Failed to load trades: ' + e.message);
            }
        }

        async function loadEquityCurve() {
            try {
                const res = await fetch('/api/equity');
                const data = await res.json();

                if (data.error) {
                    console.log('Equity curve error:', data.error);
                    return;
                }

                if (data.dates && data.dates.length > 0) {
                    const ctx = document.getElementById('equity-chart').getContext('2d');
                    new Chart(ctx, {
                        type: 'line',
                        data: {
                            labels: data.dates,
                            datasets: [{
                                label: 'Cumulative Return',
                                data: data.values,
                                borderColor: '#3b82f6',
                                backgroundColor: 'rgba(59, 130, 246, 0.1)',
                                fill: true,
                                tension: 0.1,
                                pointRadius: 0
                            }]
                        },
                        options: {
                            responsive: true,
                            plugins: {
                                legend: { display: false }
                            },
                            scales: {
                                x: {
                                    grid: { color: '#2a2a2a' },
                                    ticks: { color: '#888', maxTicksLimit: 10 }
                                },
                                y: {
                                    grid: { color: '#2a2a2a' },
                                    ticks: { color: '#888' }
                                }
                            }
                        }
                    });
                }
            } catch (e) {
                console.log('Equity curve error:', e.message);
            }
        }

        // Load all data
        loadStats();
        loadTrades();
        loadEquityCurve();
    </script>
</body>
</html>
'''


@app.route('/')
def dashboard():
    """Render main dashboard."""
    return render_template_string(DASHBOARD_HTML)


@app.route('/api/stats')
def api_stats():
    """Get trade statistics."""
    try:
        df = get_all_trades()

        if len(df) == 0:
            return jsonify({
                'total_trades': 0,
                'win_rate': 0,
                'total_return': 0,
                'avg_confidence': 0,
                'long_trades': 0,
                'short_trades': 0,
                'in_sample_trades': 0,
                'out_of_sample_trades': 0
            })

        completed = df[df['outcome'].notna()]

        stats = {
            'total_trades': len(df),
            'completed_trades': len(completed),
            'win_rate': (completed['outcome'] == 'WIN').mean() if len(completed) > 0 else 0,
            'avg_return': completed['return_pct'].mean() if len(completed) > 0 else 0,
            'total_return': completed['return_pct'].sum() if len(completed) > 0 else 0,
            'avg_confidence': df['confidence'].mean(),
            'long_trades': int((df['direction'] == 'LONG').sum()),
            'short_trades': int((df['direction'] == 'SHORT').sum()),
            'in_sample_trades': int((df['sample_type'] == 'in_sample').sum()) if 'sample_type' in df.columns else 0,
            'out_of_sample_trades': int((df['sample_type'] == 'out_of_sample').sum()) if 'sample_type' in df.columns else 0
        }

        return jsonify(stats)
    except Exception as e:
        return jsonify({
            'total_trades': 0,
            'win_rate': 0,
            'total_return': 0,
            'avg_confidence': 0,
            'error': str(e)
        })


@app.route('/api/trades')
def api_trades():
    """Get recent trades."""
    try:
        trades = get_recent_trades(50)
        # Convert any bytes to strings
        for col in trades.columns:
            if trades[col].dtype == object:
                trades[col] = trades[col].apply(lambda x: x.decode('utf-8') if isinstance(x, bytes) else x)
        return jsonify(trades.to_dict('records'))
    except Exception as e:
        return jsonify({'error': str(e)})


@app.route('/api/equity')
def api_equity():
    """Get equity curve from trade history."""
    try:
        df = get_all_trades()

        if len(df) == 0 or 'return_pct' not in df.columns:
            return jsonify({'dates': [], 'values': []})

        # Sort by timestamp
        df['timestamp'] = pd.to_datetime(df['timestamp'])
        df = df.sort_values('timestamp')

        # Filter to completed trades
        df = df[df['return_pct'].notna()]

        if len(df) == 0:
            return jsonify({'dates': [], 'values': []})

        # Calculate cumulative return
        df['return_decimal'] = df['return_pct'] / 100
        df['cumulative'] = (1 + df['return_decimal']).cumprod()

        # Sample if too many points
        if len(df) > 200:
            step = len(df) // 200
            df = df.iloc[::step]

        return jsonify({
            'dates': df['timestamp'].dt.strftime('%Y-%m-%d').tolist(),
            'values': df['cumulative'].tolist()
        })
    except Exception as e:
        return jsonify({'dates': [], 'values': [], 'error': str(e)})


if __name__ == '__main__':
    init_database()
    print("Starting dashboard at http://localhost:5001")
    app.run(debug=True, port=5001)
