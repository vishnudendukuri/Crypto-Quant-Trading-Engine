24/7 Crypto Perpetual Futures Quant Trading & Microstructure Engine

An asynchronous, event-driven quantitative trading engine and real-time FastAPI monitoring terminal built in Python.

Key Quantitative & Engineering Features

• Level-2 Order Book Microstructure: Computes real-time Top-5 Order Book Imbalance (OBI), Volume-Weighted Stoikov Micro-Price Skew, and Bid-Ask Spread in basis points (bps).
• Fractional Kelly Position Sizing (0.25x): Dynamically scales contract sizing using Bayesian-smoothed rolling win rates, paired with ATR stop-losses and isolated-margin liquidation distance checks.
• Self-Improving Mistake Memory (k-NN Regime Filter): Persists trade fingerprints (z_score, obi, sentiment, volume_ratio, utc_hour) in SQLite and blocks new entries that cluster near historical losing regimes.
• Risk Circuit Breakers: Enforces a rolling 24-hour maximum drawdown kill-switch (-2.5%) and measures Implementation Shortfall (slippage in bps) and tick-to-trade latency.
• Walk-Forward Out-of-Sample Backtester: Zero look-ahead backtesting framework (backtest_quant.py & generate_report.py) splitting data 70/30 In-Sample vs. Out-of-Sample with explicit taker fees and slippage.

Walk-Forward Backtest Performance (Net of Costs)

Evaluated using a strict zero look-ahead 70/30 In-Sample vs. Out-of-Sample walk-forward split across 6,000 live 15m candles (BTC/USDT:USDT Binance Perpetual Futures) with conservative execution cost modeling (5 bps taker fee/side + 3 bps slippage/side = 16 bps round-trip hurdle).

	In-Sample (70%)	Out-of-Sample (30%)
Trades
	36	6
Wins
	15	2
Losses
	21	4
Win Rate
	41.67%	33.33%
Profit Factor
	0.71	0.35
Gross PnL
	$7.50	$-16.66
Fees+Slip
	-$57.48	-$9.56
Net PnL
	$-28.42	$-22.64
Net Return
	-0.28%	-0.23%
Max DD
	-0.58%	-0.23%
Sharpe
	-0.84	-1.01
Sortino
	-2.11	-1.60

• OOS Losing Regimes Blocked by k-NN Filter: 165
• 24h Circuit Breaker Triggers: 0

![Walk-Forward Equity Curve](equity_curve.png)

Key Findings & Next Research Iterations

• Execution Cost Drag: While raw In-Sample gross PnL is positive (+$7.50), crossing the spread on every entry and exit (16 bps round-trip taker + slippage drag = -$57.48) turns net expectancy negative (-$28.42). The next iteration shifts entry execution to passive post-only limit orders (2 bps maker fee) and widens target holding horizons.
• k-NN Filter Selectivity: The SQLite k-NN mistake memory blocked 165 Out-of-Sample setups clustering near historical losing regimes, keeping OOS max drawdown contained at -0.23% while highlighting the need to calibrate the distance threshold (KNN_LOSS_THRESHOLD) to increase OOS trade sample size.
• Full Transparency: Every executed trade—including all losing stop-loss exits—is logged with gross PnL, fees, slippage, and net PnL in backtest_results.csv.

Project Structure

• crypto_futures_quant.py — Core async quant trading engine, risk manager, and SQLite mistake learner.
• dashboard_app.py — Live FastAPI localhost dashboard (http://127.0.0.1:8000) displaying market microstructure, active signals, and mistake history.
• backtest_quant.py — Historical walk-forward backtester generating Sharpe, Sortino, Max Drawdown, and t-statistics.
• generate_report.py — End-to-end post-cost walk-forward evaluator exporting trade logs (backtest_results.csv) and equity/drawdown curves (assets/equity_curve.png).
• seed_memory.py — Utility script to initialize historical regime patterns in SQLite.

Quick Start

bash
python -m venv venv
venv\Scripts\activate
pip install ccxt aiohttp numpy pandas matplotlib tabulate vaderSentiment fastapi uvicorn
python generate_report.py
python dashboard_app.py
