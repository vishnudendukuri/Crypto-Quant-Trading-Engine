# 24/7 Crypto Perpetual Futures Quant Trading & Microstructure Engine

An asynchronous, event-driven quantitative trading engine and real-time FastAPI monitoring terminal built in Python.

## Key Quantitative & Engineering Features
- **Level-2 Order Book Microstructure:** Computes real-time Top-5 Order Book Imbalance (OBI), Volume-Weighted Stoikov Micro-Price Skew, and Bid-Ask Spread in basis points (bps).
- **Fractional Kelly Position Sizing (`0.25x`):** Dynamically scales contract sizing using Bayesian-smoothed rolling win rates, paired with ATR stop-losses and isolated-margin liquidation distance checks.
- **Self-Improving Mistake Memory (k-NN Regime Filter):** Persists trade fingerprints (`z_score`, `obi`, `sentiment`, `volume_ratio`, `utc_hour`) in SQLite and blocks new entries that cluster near historical losing regimes.
- **Risk Circuit Breakers:** Enforces a rolling 24-hour maximum drawdown kill-switch (`-2.5%`) and measures Implementation Shortfall (slippage in bps) and tick-to-trade latency.
- **Walk-Forward Out-of-Sample Backtester:** Zero look-ahead backtesting framework (`backtest_quant.py`) splitting data 70/30 In-Sample vs. Out-of-Sample with explicit taker fees and slippage.

## Project Structure
- `crypto_futures_quant.py` — Core async quant trading engine, risk manager, and SQLite mistake learner.
- `dashboard_app.py` — Live FastAPI localhost dashboard (`http://127.0.0.1:8000`) displaying market microstructure, active signals, and mistake history.
- `backtest_quant.py` — Historical walk-forward backtester generating Sharpe, Sortino, Max Drawdown, and t-statistics.
- `seed_memory.py` — Utility script to initialize historical regime patterns in SQLite.

## Quick Start
```bash
python -m venv venv
venv\Scripts\activate
pip install ccxt aiohttp numpy vaderSentiment fastapi uvicorn
python dashboard_app.py
