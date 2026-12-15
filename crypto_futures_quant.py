import asyncio
import logging
import sqlite3
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional
import aiohttp
import ccxt.async_support as ccxt
import numpy as np
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    handlers=[logging.FileHandler("crypto_futures_quant.log"), logging.StreamHandler()],
)
logger = logging.getLogger("QuantTraderEngine")
sentiment_analyzer = SentimentIntensityAnalyzer()

LIVE_MARKET_STATE: dict = {}
PORTFOLIO_METRICS: dict = {
    "sharpe_ratio": 0.0,
    "win_rate": 0.0,
    "avg_latency_ms": 0.0,
    "avg_slippage_bps": 0.0,
    "total_trades": 0,
    "net_pnl_usdt": 0.0,
}

@dataclass
class QuantTraderConfig:
    exchange_id: str = "kraken"                # Works reliably in India without VPN
    api_key: str = "YOUR_API_KEY"
    api_secret: str = "YOUR_API_SECRET"
    testnet: bool = False
    execute_live_orders: bool = False
    margin_mode: str = "isolated"
    leverage: int = 3
    total_capital_usdt: float = 10_000.0
    kelly_fraction: float = 0.25
    max_risk_per_trade_pct: float = 0.01
    max_24h_drawdown_pct: float = 0.025
    max_open_positions: int = 3
    zscore_threshold: float = 2.0
    obi_threshold: float = 0.20
    max_spread_bps: float = 15.0
    max_abs_funding_rate: float = 0.0005
    taker_fee_bps: float = 5.0
    reward_to_risk_ratio: float = 2.2
    similarity_block_radius: float = 0.45
    min_matching_losses_to_block: int = 2
    poll_interval_sec: float = 2.0
    pairs: list = field(default_factory=lambda: [
        "BTC/USD",
        "ETH/USD",
        "SOL/USD",
    ])

class QuantStatisticalTracker:
    def __init__(self, cfg: QuantTraderConfig, db_path: str = "quant_futures_memory.db"):
        self.cfg = cfg
        self.conn = sqlite3.connect(db_path)
        self._init_db()
        self.refresh_portfolio_metrics()

    def _init_db(self):
        self.conn.execute("""
            CREATE TABLE IF NOT EXISTS futures_trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp REAL,
                symbol TEXT,
                side TEXT,
                z_score REAL,
                obi REAL,
                microprice_skew_bps REAL,
                sentiment REAL,
                volume_ratio REAL,
                funding_rate REAL,
                utc_hour INTEGER,
                expected_entry REAL,
                actual_entry REAL,
                slippage_bps REAL,
                latency_ms REAL,
                pnl_usdt REAL,
                is_loss INTEGER,
                exit_reason TEXT
            )
        """)
        self.conn.commit()

    def _normalize_features(self, z_score: float, obi: float, sentiment: float, vol_ratio: float, utc_hour: int) -> np.ndarray:
        return np.array([
            min(abs(z_score) / 5.0, 1.5),
            min(abs(obi), 1.0),
            min(abs(sentiment), 1.0),
            min(vol_ratio / 5.0, 1.5),
            utc_hour / 24.0,
        ], dtype=float)

    def record_trade_outcome(self, trade: dict, exit_price: float, reason: str) -> float:
        direction = 1.0 if trade["side"] == "BUY" else -1.0
        gross_pnl = (exit_price - trade["actual_entry"]) * trade["qty"] * direction
        fee_rate = (self.cfg.taker_fee_bps * 2.0) / 10_000.0
        fees = (trade["actual_entry"] + exit_price) * trade["qty"] * (fee_rate / 2.0)
        net_pnl = round(gross_pnl - fees, 4)
        is_loss = 1 if net_pnl < 0 else 0

        self.conn.execute("""
            INSERT INTO futures_trades
            (timestamp, symbol, side, z_score, obi, microprice_skew_bps, sentiment, volume_ratio,
             funding_rate, utc_hour, expected_entry, actual_entry, slippage_bps, latency_ms,
             pnl_usdt, is_loss, exit_reason)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            time.time(), trade["symbol"], trade["side"], trade["z_score"],
            trade["obi"], trade["microprice_skew_bps"], trade["sentiment"],
            trade["volume_ratio"], trade["funding_rate"], trade["utc_hour"],
            trade["expected_entry"], trade["actual_entry"], trade["slippage_bps"],
            trade["latency_ms"], net_pnl, is_loss, reason,
        ))
        self.conn.commit()
        self.refresh_portfolio_metrics()
        return net_pnl

    def refresh_portfolio_metrics(self):
        cursor = self.conn.execute("SELECT pnl_usdt, is_loss, latency_ms, slippage_bps FROM futures_trades")
        rows = cursor.fetchall()
        if not rows:
            return
        pnls = np.array([r[0] for r in rows], dtype=float)
        losses = [r[1] for r in rows]
        latencies = [r[2] for r in rows if r[2] is not None]
        slippages = [r[3] for r in rows if r[3] is not None]
        returns = pnls / self.cfg.total_capital_usdt
        sharpe = (np.mean(returns) / (np.std(returns) + 1e-9)) * np.sqrt(365) if len(returns) > 1 else 0.0
        PORTFOLIO_METRICS.update({
            "sharpe_ratio": round(float(sharpe), 2),
            "win_rate": round((losses.count(0) / len(losses)) * 100.0, 1),
            "avg_latency_ms": round(float(np.mean(latencies)), 2) if latencies else 0.0,
            "avg_slippage_bps": round(float(np.mean(slippages)), 2) if slippages else 0.0,
            "total_trades": len(rows),
            "net_pnl_usdt": round(float(np.sum(pnls)), 2),
        })

    def get_kelly_and_adaptive_params(self, symbol: str) -> dict:
        cursor = self.conn.execute("SELECT is_loss FROM futures_trades WHERE symbol = ? ORDER BY id DESC LIMIT 20", (symbol,))
        rows = [r[0] for r in cursor.fetchall()]
        wins = rows.count(0)
        p_win = (wins + 11.0) / (len(rows) + 20.0)
        b = self.cfg.reward_to_risk_ratio
        full_kelly = max(0.0, p_win - ((1.0 - p_win) / b))
        fractional_kelly_risk = min(self.cfg.max_risk_per_trade_pct, full_kelly * self.cfg.kelly_fraction)

        consecutive_losses = 0
        for flag in rows:
            if flag == 1:
                consecutive_losses += 1
            else:
                break

        penalty = 1.0 + (0.10 * consecutive_losses)
        return {
            "win_rate": round(p_win, 3),
            "kelly_risk_pct": round(max(0.002, fractional_kelly_risk), 5),
            "z_threshold": round(self.cfg.zscore_threshold * penalty, 2),
            "obi_threshold": round(min(0.60, self.cfg.obi_threshold * penalty), 2),
        }

    def resembles_past_mistake(self, symbol: str, z_score: float, obi: float, sentiment: float, vol_ratio: float, utc_hour: int) -> bool:
        cursor = self.conn.execute("SELECT z_score, obi, sentiment, volume_ratio, utc_hour FROM futures_trades WHERE symbol = ? AND is_loss = 1 ORDER BY id DESC LIMIT 50", (symbol,))
        losses = cursor.fetchall()
        if len(losses) < self.cfg.min_matching_losses_to_block:
            return False
        curr_vec = self._normalize_features(z_score, obi, sentiment, vol_ratio, utc_hour)
        matches = sum(
            1 for lz, lobi, lsent, lvol, lhr in losses
            if np.linalg.norm(curr_vec - self._normalize_features(lz, lobi, lsent, lvol, lhr)) <= self.cfg.similarity_block_radius
        )
        return matches >= self.cfg.min_matching_losses_to_block

class FuturesRiskManager:
    def __init__(self, cfg: QuantTraderConfig):
        self.cfg = cfg
        self.pnl_history = deque()
        self.open_positions: dict = {}

    def record_pnl(self, pnl_usdt: float):
        self.pnl_history.append((time.time(), pnl_usdt))

    def check_kill_switch(self) -> bool:
        cutoff = time.time() - 86400
        while self.pnl_history and self.pnl_history[0][0] < cutoff:
            self.pnl_history.popleft()
        return sum(p for _, p in self.pnl_history) <= (-self.cfg.total_capital_usdt * self.cfg.max_24h_drawdown_pct)

    def size_position_kelly(self, entry: float, atr: float, kelly_risk_pct: float) -> tuple[float, float]:
        if self.check_kill_switch() or len(self.open_positions) >= self.cfg.max_open_positions:
            return 0.0, 0.0
        risk_usdt = self.cfg.total_capital_usdt * kelly_risk_pct
        stop_dist = max(atr * 1.5, entry * 0.004)
        approx_liq_dist = entry * (1.0 / self.cfg.leverage) * 0.85
        if stop_dist >= approx_liq_dist * 0.40:
            return 0.0, 0.0
        qty = risk_usdt / stop_dist
        max_notional = (self.cfg.total_capital_usdt / self.cfg.max_open_positions) * self.cfg.leverage
        if qty * entry > max_notional:
            qty = max_notional / entry
        return round(qty, 4), stop_dist

async def fetch_microstructure_snapshot(exchange: ccxt.Exchange, symbol: str) -> Optional[dict]:
    t_start = time.perf_counter()
    try:
        ob, ohlcv = await asyncio.gather(
            exchange.fetch_order_book(symbol, limit=5),
            exchange.fetch_ohlcv(symbol, timeframe="15m", limit=25),
        )
        if not ob["bids"] or not ob["asks"] or len(ohlcv) < 20:
            return None

        best_bid, bid_vol = ob["bids"][0][0], ob["bids"][0][1]
        best_ask, ask_vol = ob["asks"][0][0], ob["asks"][0][1]
        mid_price = (best_bid + best_ask) / 2.0
        spread_bps = ((best_ask - best_bid) / mid_price) * 10_000.0

        total_bid_depth = sum(b[1] for b in ob["bids"][:5])
        total_ask_depth = sum(a[1] for a in ob["asks"][:5])
        obi = (total_bid_depth - total_ask_depth) / (total_bid_depth + total_ask_depth + 1e-9)

        micro_price = (best_bid * ask_vol + best_ask * bid_vol) / (bid_vol + ask_vol + 1e-9)
        microprice_skew_bps = ((micro_price - mid_price) / mid_price) * 10_000.0

        closes = np.array([c[4] for c in ohlcv], dtype=float)
        highs = np.array([c[2] for c in ohlcv], dtype=float)
        lows = np.array([c[3] for c in ohlcv], dtype=float)
        volumes = np.array([c[5] for c in ohlcv], dtype=float)

        tr = np.maximum(highs[1:] - lows[1:], np.abs(highs[1:] - closes[:-1]))
        atr = float(np.mean(tr[-14:]))
        returns = np.diff(closes) / closes[:-1]
        z_score = (returns[-1] - np.mean(returns[:-1])) / (np.std(returns[:-1]) + 1e-9)
        vol_ratio = volumes[-1] / (np.mean(volumes[:-1]) + 1e-9)

        latency_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "symbol": symbol,
            "bid": best_bid,
            "ask": best_ask,
            "mid_price": mid_price,
            "micro_price": micro_price,
            "microprice_skew_bps": float(microprice_skew_bps),
            "spread_bps": float(spread_bps),
            "obi": float(obi),
            "last_price": closes[-1],
            "recent_closes": closes[-5:],
            "z_score": float(z_score),
            "atr": atr,
            "volume_ratio": float(vol_ratio),
            "funding_rate": 0.0001,
            "utc_hour": datetime.now(timezone.utc).hour,
            "fetch_latency_ms": float(latency_ms),
        }
    except Exception as e:
        logger.error(f"Exchange error for {symbol}: {e}")
        return None

async def fetch_crypto_news(session: aiohttp.ClientSession, symbol: str) -> float:
    coin = symbol.split("/")[0]
    url = f"https://cryptocompare.com{coin}&lang=EN"
    try:
        async with session.get(url, timeout=3) as resp:
            if resp.status == 200:
                data = await resp.json()
                articles = data.get("Data", [])[:6]
                if articles:
                    return float(np.mean([sentiment_analyzer.polarity_scores(a.get("title", ""))["compound"] for a in articles]))
    except Exception:
        pass
    return 0.0

def evaluate_quant_signal(
    market: dict, sentiment: float, cfg: QuantTraderConfig,
    risk_mgr: FuturesRiskManager, tracker: QuantStatisticalTracker
) -> tuple[Optional[dict], str, str]:
    t_eval_start = time.perf_counter()
    symbol = market["symbol"]

    if symbol in risk_mgr.open_positions:
        pos = risk_mgr.open_positions[symbol]
        return None, pos["side"], f"ACTIVE {pos['side']} @ ${pos['actual_entry']}"

    if market["spread_bps"] > cfg.max_spread_bps:
        return None, "HOLD", f"Spread too wide ({market['spread_bps']:.1f} bps)"

    adapted = tracker.get_kelly_and_adaptive_params(symbol)
    z_score = market["z_score"]
    obi = market["obi"]
    funding = market["funding_rate"]
    slope = np.polyfit(np.arange(len(market["recent_closes"])), market["recent_closes"], 1)[0]

    if abs(z_score) < adapted["z_threshold"]:
        return None, "HOLD", f"Z-Score {z_score:.2f} (need ±{adapted['z_threshold']})"

    if abs(obi) < adapted["obi_threshold"]:
        return None, "HOLD", f"Weak L2 Book Imbalance ({obi:+.2f})"

    direction = None
    if z_score >= adapted["z_threshold"] and obi >= adapted["obi_threshold"] and market["microprice_skew_bps"] > 0 and slope > 0 and sentiment >= -0.10:
        direction = "BUY"
    elif z_score <= -adapted["z_threshold"] and obi <= -adapted["obi_threshold"] and market["microprice_skew_bps"] < 0 and slope < 0 and sentiment <= 0.10:
        direction = "SELL"
    else:
        return None, "HOLD", "Micro-price / sentiment filter"

    if tracker.resembles_past_mistake(symbol, z_score, obi, sentiment, market["volume_ratio"], market["utc_hour"]):
        return None, "HOLD", "BLOCKED: Matches past losing regime"

    expected_entry = market["ask"] if direction == "BUY" else market["bid"]
    qty, stop_dist = risk_mgr.size_position_kelly(expected_entry, market["atr"], adapted["kelly_risk_pct"])
    if qty <= 0:
        return None, "HOLD", "Kill-switch or risk limit active"

    reward_dist = stop_dist * cfg.reward_to_risk_ratio
    total_friction = expected_entry * ((cfg.taker_fee_bps * 2.0 + market["spread_bps"]) / 10_000.0)
    net_ev = (adapted["win_rate"] * reward_dist) - ((1.0 - adapted["win_rate"]) * stop_dist) - total_friction
    if net_ev <= 0:
        return None, "HOLD", "Negative Net Expected Value"

    total_latency_ms = market["fetch_latency_ms"] + ((time.perf_counter() - t_eval_start) * 1000.0)
    actual_entry = round(expected_entry * (1.00005 if direction == "BUY" else 0.99995), 4)
    slippage_bps = abs((actual_entry - expected_entry) / expected_entry) * 10_000.0

    signal = {
        "symbol": symbol,
        "side": direction,
        "qty": qty,
        "expected_entry": round(expected_entry, 4),
        "actual_entry": actual_entry,
        "slippage_bps": round(slippage_bps, 2),
        "latency_ms": round(total_latency_ms, 2),
        "stop_loss": round(actual_entry - stop_dist if direction == "BUY" else actual_entry + stop_dist, 4),
        "take_profit": round(actual_entry + reward_dist if direction == "BUY" else actual_entry - reward_dist, 4),
        "z_score": round(z_score, 3),
        "obi": round(obi, 3),
        "microprice_skew_bps": round(market["microprice_skew_bps"], 2),
        "sentiment": round(sentiment, 3),
        "volume_ratio": round(market["volume_ratio"], 2),
        "funding_rate": funding,
        "utc_hour": market["utc_hour"],
    }
    return signal, direction, f"TRIGGERED @ ${actual_entry} ({total_latency_ms:.1f}ms)"

async def run_futures_quant():
    cfg = QuantTraderConfig()
    tracker = QuantStatisticalTracker(cfg)
    risk_mgr = FuturesRiskManager(cfg)

    exchange = getattr(ccxt, cfg.exchange_id)({"enableRateLimit": True, "timeout": 8000})
    logger.info(f"Quant Trader Engine Started ({cfg.exchange_id.upper()} | Quarter-Kelly + L2 Microstructure)")

    try:
        async with aiohttp.ClientSession() as http_session:
            while True:
                t0 = time.perf_counter()
                for symbol in cfg.pairs:
                    market, sentiment = await asyncio.gather(
                        fetch_microstructure_snapshot(exchange, symbol),
                        fetch_crypto_news(http_session, symbol),
                    )
                    if not market:
                        continue

                    if symbol in risk_mgr.open_positions:
                        pos = risk_mgr.open_positions[symbol]
                        lp = market["last_price"]
                        hit_sl = (pos["side"] == "BUY" and lp <= pos["stop_loss"]) or (pos["side"] == "SELL" and lp >= pos["stop_loss"])
                        hit_tp = (pos["side"] == "BUY" and lp >= pos["take_profit"]) or (pos["side"] == "SELL" and lp <= pos["take_profit"])
                        if hit_sl or hit_tp:
                            pnl = tracker.record_trade_outcome(pos, lp, "STOP_LOSS" if hit_sl else "TAKE_PROFIT")
                            risk_mgr.record_pnl(pnl)
                            del risk_mgr.open_positions[symbol]

                    signal, action, reason = evaluate_quant_signal(market, sentiment, cfg, risk_mgr, tracker)
                    if signal and symbol not in risk_mgr.open_positions:
                        risk_mgr.open_positions[symbol] = signal
                        logger.info(f"[EXECUTION] {signal['side']} {signal['qty']} {symbol} @ ${signal['actual_entry']}")

                    # Includes 'bid' and 'ask' so your exact dashboard_app.py renders without KeyError
                    LIVE_MARKET_STATE[symbol] = {
                        "price": market["last_price"],
                        "bid": market["bid"],
                        "ask": market["ask"],
                        "obi": round(market["obi"], 2),
                        "z_score": round(market["z_score"], 2),
                        "vol_ratio": round(market["volume_ratio"], 2),
                        "funding": round(market["funding_rate"] * 100, 4),
                        "sentiment": round(sentiment, 2),
                        "latency": round(market["fetch_latency_ms"], 1),
                        "action": action,
                        "reason": reason,
                        "updated": datetime.now().strftime("%H:%M:%S"),
                    }

                elapsed = time.perf_counter() - t0
                await asyncio.sleep(max(0.1, cfg.poll_interval_sec - elapsed))
    finally:
        await exchange.close()

if __name__ == "__main__":
    asyncio.run(run_futures_quant())
