import asyncio
import csv
import time
from collections import deque
from datetime import datetime, timezone
import ccxt.async_support as ccxt
import numpy as np


# ==========================================================
# 1. BACKTEST CONFIGURATION (NO LOOK-AHEAD BIAS)
# ==========================================================
EXCHANGE_ID = "bybit"
SYMBOLS = ["BTC/USDT:USDT", "ETH/USDT:USDT", "SOL/USDT:USDT"]
TIMEFRAME = "15m"
CANDLES_TO_FETCH = 3000           # ~31 days of 15m bars per symbol (9,000 total bars)
IN_SAMPLE_RATIO = 0.70            # First 70% In-Sample, Last 30% Out-of-Sample

INITIAL_CAPITAL = 10_000.0        # $10,000 USDT starting equity
KELLY_FRACTION = 0.25             # Quarter-Kelly position sizing
MAX_RISK_PER_TRADE = 0.01         # Max 1% risk per trade
REWARD_TO_RISK = 2.2              # 1 : 2.2 Risk-Reward ratio
ZSCORE_THRESHOLD = 2.0            # Breakout Z-score threshold
VOL_RATIO_THRESHOLD = 1.6         # Volume surge filter
TAKER_FEE_BPS = 5.0               # 5 bps (0.05%) entry + 5 bps exit
SLIPPAGE_BPS = 1.5                # 1.5 bps realistic slippage per side


# ==========================================================
# 2. IN-MEMORY MISTAKE LEARNER FOR BACKTEST VALIDATION
# ==========================================================
class BacktestMistakeLearner:
    def __init__(self):
        self.losses: list[np.ndarray] = []
        self.outcomes: deque[int] = deque(maxlen=25)  # 1 = win, 0 = loss
        self.blocked_mistakes_count: int = 0

    def _features(self, z_score: float, vol_ratio: float, utc_hour: int) -> np.ndarray:
        return np.array([
            min(abs(z_score) / 5.0, 1.5),
            min(vol_ratio / 5.0, 1.5),
            utc_hour / 24.0,
        ], dtype=float)

    def record(self, z_score: float, vol_ratio: float, utc_hour: int, is_win: bool):
        self.outcomes.append(1 if is_win else 0)
        if not is_win:
            self.losses.append(self._features(z_score, vol_ratio, utc_hour))
            if len(self.losses) > 60:
                self.losses.pop(0)

    def get_kelly_risk(self) -> float:
        wins = sum(self.outcomes)
        p_win = (wins + 11.0) / (len(self.outcomes) + 20.0)
        full_kelly = max(0.0, p_win - ((1.0 - p_win) / REWARD_TO_RISK))
        return float(np.clip(full_kelly * KELLY_FRACTION, 0.0025, MAX_RISK_PER_TRADE))

    def should_block(self, z_score: float, vol_ratio: float, utc_hour: int) -> bool:
        if len(self.losses) < 2:
            return False
        curr = self._features(z_score, vol_ratio, utc_hour)
        matches = sum(1 for past in self.losses if np.linalg.norm(curr - past) <= 0.35)
        if matches >= 2:
            self.blocked_mistakes_count += 1
            return True
        return False


# ==========================================================
# 3. HISTORICAL DATA DOWNLOADER
# ==========================================================
async def fetch_historical_ohlcv(exchange: ccxt.Exchange, symbol: str, total_bars: int) -> list:
    all_bars = []
    since = exchange.milliseconds() - (total_bars * 15 * 60 * 1000)
    while len(all_bars) < total_bars:
        batch = await exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, since=since, limit=1000)
        if not batch:
            break
        all_bars.extend(batch)
        since = batch[-1][0] + 1
        if len(batch) < 1000:
            break
    return all_bars[-total_bars:]


# ==========================================================
# 4. WALK-FORWARD SIMULATION ENGINE
# ==========================================================
def simulate_symbol(symbol: str, ohlcv: list, learner: BacktestMistakeLearner, start_idx: int, end_idx: int) -> list[dict]:
    trades = []
    timestamps = np.array([b[0] for b in ohlcv], dtype=np.int64)
    opens = np.array([b[1] for b in ohlcv], dtype=float)
    highs = np.array([b[2] for b in ohlcv], dtype=float)
    lows = np.array([b[3] for b in ohlcv], dtype=float)
    closes = np.array([b[4] for b in ohlcv], dtype=float)
    volumes = np.array([b[5] for b in ohlcv], dtype=float)

    equity = INITIAL_CAPITAL
    in_trade = False
    pos = {}

    # Step bar-by-bar using ONLY past bars [i-25 : i] (strictly zero look-ahead bias)
    for i in range(max(25, start_idx), end_idx):
        if in_trade:
            # Check intra-bar Stop-Loss or Take-Profit execution
            if pos["side"] == "BUY":
                if lows[i] <= pos["sl"]:
                    exit_px = pos["sl"] * (1.0 - SLIPPAGE_BPS / 10_000.0)
                    pnl = (exit_px - pos["entry"]) * pos["qty"] - pos["fees"]
                    is_win = pnl > 0
                    learner.record(pos["z"], pos["vol_ratio"], pos["hour"], is_win)
                    equity += pnl
                    trades.append({**pos, "exit": round(exit_px, 4), "pnl": round(pnl, 2), "result": "STOP_LOSS"})
                    in_trade = False
                elif highs[i] >= pos["tp"]:
                    exit_px = pos["tp"] * (1.0 - SLIPPAGE_BPS / 10_000.0)
                    pnl = (exit_px - pos["entry"]) * pos["qty"] - pos["fees"]
                    is_win = pnl > 0
                    learner.record(pos["z"], pos["vol_ratio"], pos["hour"], is_win)
                    equity += pnl
                    trades.append({**pos, "exit": round(exit_px, 4), "pnl": round(pnl, 2), "result": "TAKE_PROFIT"})
                    in_trade = False
            else:  # SELL
                if highs[i] >= pos["sl"]:
                    exit_px = pos["sl"] * (1.0 + SLIPPAGE_BPS / 10_000.0)
                    pnl = (pos["entry"] - exit_px) * pos["qty"] - pos["fees"]
                    is_win = pnl > 0
                    learner.record(pos["z"], pos["vol_ratio"], pos["hour"], is_win)
                    equity += pnl
                    trades.append({**pos, "exit": round(exit_px, 4), "pnl": round(pnl, 2), "result": "STOP_LOSS"})
                    in_trade = False
                elif lows[i] <= pos["tp"]:
                    exit_px = pos["tp"] * (1.0 + SLIPPAGE_BPS / 10_000.0)
                    pnl = (pos["entry"] - exit_px) * pos["qty"] - pos["fees"]
                    is_win = pnl > 0
                    learner.record(pos["z"], pos["vol_ratio"], pos["hour"], is_win)
                    equity += pnl
                    trades.append({**pos, "exit": round(exit_px, 4), "pnl": round(pnl, 2), "result": "TAKE_PROFIT"})
                    in_trade = False
            continue

        # Compute features strictly from closed bars up to index i-1
        win_closes = closes[i - 25 : i]
        win_highs = highs[i - 25 : i]
        win_lows = lows[i - 25 : i]
        win_vols = volumes[i - 25 : i]

        returns = np.diff(win_closes) / win_closes[:-1]
        z_score = (returns[-1] - np.mean(returns[:-1])) / (np.std(returns[:-1]) + 1e-9)
        vol_ratio = win_vols[-1] / (np.mean(win_vols[:-1]) + 1e-9)
        slope = np.polyfit(np.arange(5), win_closes[-5:], 1)[0]
        utc_hour = datetime.fromtimestamp(timestamps[i] / 1000.0, tz=timezone.utc).hour

        direction = None
        if z_score >= ZSCORE_THRESHOLD and vol_ratio >= VOL_RATIO_THRESHOLD and slope > 0:
            direction = "BUY"
        elif z_score <= -ZSCORE_THRESHOLD and vol_ratio >= VOL_RATIO_THRESHOLD and slope < 0:
            direction = "SELL"

        if not direction:
            continue

        if learner.should_block(z_score, vol_ratio, utc_hour):
            continue

        tr = np.maximum(win_highs[1:] - win_lows[1:], np.abs(win_highs[1:] - win_closes[:-1]))
        atr = float(np.mean(tr[-14:]))

        raw_entry = opens[i]
        entry_px = raw_entry * (1.0 + SLIPPAGE_BPS / 10_000.0) if direction == "BUY" else raw_entry * (1.0 - SLIPPAGE_BPS / 10_000.0)
        stop_dist = max(atr * 1.5, entry_px * 0.004)
        reward_dist = stop_dist * REWARD_TO_RISK

        risk_pct = learner.get_kelly_risk()
        risk_usdt = equity * risk_pct
        qty = risk_usdt / stop_dist
        round_trip_fees = (entry_px * qty) * ((TAKER_FEE_BPS * 2.0) / 10_000.0)

        pos = {
            "symbol": symbol,
            "side": direction,
            "entry": round(entry_px, 4),
            "sl": round(entry_px - stop_dist if direction == "BUY" else entry_px + stop_dist, 4),
            "tp": round(entry_px + reward_dist if direction == "BUY" else entry_px - reward_dist, 4),
            "qty": round(qty, 4),
            "fees": round_trip_fees,
            "z": round(float(z_score), 2),
            "vol_ratio": round(float(vol_ratio), 2),
            "hour": utc_hour,
        }
        in_trade = True

    return trades


# ==========================================================
# 5. INSTITUTIONAL PERFORMANCE REPORT GENERATOR
# ==========================================================
def print_quant_report(label: str, trades: list[dict], blocked_count: int):
    print("\n" + "=" * 62)
    print(f"  {label}")
    print("=" * 62)
    if not trades:
        print("  No trades triggered in this window.")
        return

    pnls = np.array([t["pnl"] for t in trades], dtype=float)
    wins = pnls[pnls > 0]
    losses = pnls[pnls <= 0]

    total_pnl = float(np.sum(pnls))
    win_rate = (len(wins) / len(pnls)) * 100.0
    profit_factor = float(np.sum(wins) / (abs(np.sum(losses)) + 1e-9))

    # Equity curve & Maximum Drawdown %
    equity_curve = INITIAL_CAPITAL + np.cumsum(pnls)
    running_max = np.maximum.accumulate(np.insert(equity_curve, 0, INITIAL_CAPITAL))[1:]
    drawdowns = (equity_curve - running_max) / running_max
    max_dd_pct = float(np.min(drawdowns)) * 100.0

    # Annualized Sharpe & Sortino Ratios (assuming ~250 active trading days/yr)
    trade_returns = pnls / INITIAL_CAPITAL
    mean_ret = float(np.mean(trade_returns))
    std_ret = float(np.std(trade_returns)) + 1e-9
    downside_std = float(np.std(trade_returns[trade_returns < 0])) + 1e-9 if len(losses) > 0 else 1e-9

    trades_per_year = max(len(pnls) * 12, 1)
    sharpe = (mean_ret / std_ret) * np.sqrt(trades_per_year)
    sortino = (mean_ret / downside_std) * np.sqrt(trades_per_year)
    t_stat = (mean_ret / std_ret) * np.sqrt(len(pnls))

    print(f"  Total Trades Executed   : {len(pnls)} (Mistake Filter Blocked: {blocked_count})")
    print(f"  Net Profit / Loss       : ${total_pnl:+,.2f} ({(total_pnl / INITIAL_CAPITAL) * 100:+.2f}%)")
    print(f"  Win Rate                : {win_rate:.2f}%")
    print(f"  Profit Factor           : {profit_factor:.2f}")
    print(f"  Annualized Sharpe Ratio : {sharpe:.2f}")
    print(f"  Annualized Sortino Ratio: {sortino:.2f}")
    print(f"  Maximum Drawdown        : {max_dd_pct:.2f}%")
    print(f"  Statistical t-Statistic : {t_stat:.2f} (>2.0 = 95%+ statistical confidence)")
    print("=" * 62)


async def run_full_backtest():
    exchange = getattr(ccxt, EXCHANGE_ID)({"enableRateLimit": True, "options": {"defaultType": "swap"}})
    print(f"Downloading {CANDLES_TO_FETCH} historical 15m bars per pair from {EXCHANGE_ID.upper()}...")

    try:
        all_data = {}
        for sym in SYMBOLS:
            all_data[sym] = await fetch_historical_ohlcv(exchange, sym, CANDLES_TO_FETCH)
            print(f"  Loaded {len(all_data[sym])} bars for {sym}")

        learner = BacktestMistakeLearner()
        is_trades, oos_trades = [], []

        for sym, ohlcv in all_data.items():
            split_idx = int(len(ohlcv) * IN_SAMPLE_RATIO)
            is_trades.extend(simulate_symbol(sym, ohlcv, learner, 25, split_idx))
            oos_trades.extend(simulate_symbol(sym, ohlcv, learner, split_idx, len(ohlcv)))

        print_quant_report("IN-SAMPLE TRAINING PERIOD (First 70% Data)", is_trades, learner.blocked_mistakes_count)
        print_quant_report("OUT-OF-SAMPLE VALIDATION (Last 30% Unseen Data)", oos_trades, learner.blocked_mistakes_count)

        # Save CSV report for GitHub & Resume verification
        with open("backtest_results.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=["symbol", "side", "entry", "exit", "qty", "pnl", "result", "z", "vol_ratio", "hour"])
            writer.writeheader()
            writer.writerows(is_trades + oos_trades)
        print("\nSaved full trade-by-trade audit log to 'backtest_results.csv'.")

    finally:
        await exchange.close()


if __name__ == "__main__":
    asyncio.run(run_full_backtest())
