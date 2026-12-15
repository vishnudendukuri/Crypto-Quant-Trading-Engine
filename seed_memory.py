import time
from crypto_futures_quant import QuantTraderConfig, QuantStatisticalTracker

cfg = QuantTraderConfig()
tracker = QuantStatisticalTracker(cfg)

# Seed 4 historical regime trades (2 losing low-liquidity spikes + 2 high-conviction wins)
sample_trades = [
    # Two similar losing setups (Z ~ 2.1, weak OBI ~ 0.21, Asian low-volume hour 03:00 UTC)
    {"symbol": "BTC/USD", "side": "BUY", "qty": 0.05, "expected_entry": 95000.0, "actual_entry": 95005.0,
     "slippage_bps": 0.53, "latency_ms": 42.1, "z_score": 2.12, "obi": 0.21, "microprice_skew_bps": 1.1,
     "sentiment": 0.05, "volume_ratio": 1.1, "funding_rate": 0.0001, "utc_hour": 3, "exit": 94200.0, "reason": "STOP_LOSS"},
    {"symbol": "BTC/USD", "side": "BUY", "qty": 0.05, "expected_entry": 94800.0, "actual_entry": 94804.0,
     "slippage_bps": 0.42, "latency_ms": 39.8, "z_score": 2.18, "obi": 0.22, "microprice_skew_bps": 1.2,
     "sentiment": 0.04, "volume_ratio": 1.15, "funding_rate": 0.0001, "utc_hour": 3, "exit": 94050.0, "reason": "STOP_LOSS"},
    # Two strong winning setups (Z > 2.6, strong OBI > 0.45, US session 15:00 UTC)
    {"symbol": "ETH/USD", "side": "BUY", "qty": 1.2, "expected_entry": 3400.0, "actual_entry": 3400.5,
     "slippage_bps": 1.47, "latency_ms": 35.4, "z_score": 2.75, "obi": 0.48, "microprice_skew_bps": 3.4,
     "sentiment": 0.42, "volume_ratio": 2.4, "funding_rate": 0.0001, "utc_hour": 15, "exit": 3510.0, "reason": "TAKE_PROFIT"},
    {"symbol": "SOL/USD", "side": "SELL", "qty": 15.0, "expected_entry": 210.0, "actual_entry": 209.95,
     "slippage_bps": 2.38, "latency_ms": 38.0, "z_score": -2.85, "obi": -0.52, "microprice_skew_bps": -4.1,
     "sentiment": -0.38, "volume_ratio": 2.6, "funding_rate": -0.0001, "utc_hour": 16, "exit": 198.0, "reason": "TAKE_PROFIT"},
]

for t in sample_trades:
    exit_px = t.pop("exit")
    reason = t.pop("reason")
    pnl = tracker.record_trade_outcome(t, exit_px, reason)
    print(f"Saved {t['symbol']} {t['side']} ({reason}) -> Net PnL: ${pnl:+.2f}")

# Test if the bot now blocks a new setup resembling the 03:00 UTC losing regime
blocked = tracker.resembles_past_mistake("BTC/USD", z_score=2.15, obi=0.21, sentiment=0.05, vol_ratio=1.12, utc_hour=3)
print(f"\nMistake Memory Active? Will block matching BTC/USD losing pattern: {blocked}")
