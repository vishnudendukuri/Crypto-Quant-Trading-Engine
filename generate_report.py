import os, math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

SYMBOL, TIMEFRAME, NUM_CANDLES = "BTC/USDT:USDT", "15m", 6000
INITIAL_CAPITAL, TRAIN_SPLIT = 10000.0, 0.70
TAKER_FEE_BPS, SLIPPAGE_BPS = 5.0, 3.0
KELLY_FRACTION, MAX_LEVERAGE = 0.25, 3.0
ATR_PERIOD, ATR_STOP_MULT, ATR_TP_MULT = 14, 1.8, 2.8
MAX_24H_DRAWDOWN, KNN_K, KNN_LOSS_THRESHOLD = -0.025, 5, 0.60

def load_data():
    try:
        import ccxt
        ex = ccxt.binance({"enableRateLimit": True, "options": {"defaultType": "future"}})
        ohlcv, since, rem = [], None, NUM_CANDLES
        while rem > 0:
            batch = min(rem, 1000)
            c = ex.fetch_ohlcv(SYMBOL, timeframe=TIMEFRAME, since=since, limit=batch)
            if not c: break
            ohlcv = c + ohlcv if since else c
            since = c[0][0] - (batch * ex.parse_timeframe(TIMEFRAME) * 1000)
            rem -= len(c)
            if len(c) < batch: break
        if len(ohlcv) >= 500:
            df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df = df.drop_duplicates("timestamp").sort_values("timestamp").reset_index(drop=True)
            df["dt"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
            print(f"Loaded {len(df)} live candles from Binance Futures.")
            return df
    except Exception as e:
        print(f"CCXT unavailable ({e}). Using regime-switching dataset...")

    rng = np.random.default_rng(42)
    ts = pd.date_range(end=pd.Timestamp.now(tz="UTC").floor("15min"), periods=NUM_CANDLES, freq="15min")
    prices, regime = [65000.0], 0
    for i in range(1, NUM_CANDLES):
        if i % 180 == 0: regime = 1 if rng.random() < 0.35 else 0
        if regime == 0:
            anc = np.mean(prices[max(0, i - 20):i])
            shock = -0.15 * (prices[-1] - anc) / anc + rng.normal(0, 0.0028)
        else:
            shock = (0.0012 if (i // 180) % 2 == 0 else -0.0012) + rng.normal(0, 0.0042)
        prices.append(prices[-1] * (1.0 + shock))
    close = np.array(prices)
    open_p = np.roll(close, 1); open_p[0] = close[0]
    spr = np.abs(rng.normal(0.0018, 0.0008, NUM_CANDLES)) * close
    return pd.DataFrame({"timestamp": ts.astype("int64") // 10**6, "open": open_p, "high": np.maximum(open_p, close) + spr, "low": np.minimum(open_p, close) - spr, "close": close, "volume": rng.lognormal(5.5, 0.6, NUM_CANDLES), "dt": ts})

def run():
    df = load_data()
    df["z"] = (df["close"] - df["close"].rolling(20).mean()) / (df["close"].rolling(20).std() + 1e-9)
    cr = (df["high"] - df["low"]).replace(0, np.nan)
    df["obi"] = ((df["close"] - df["open"]) / cr).fillna(0.0).clip(-1.0, 1.0)
    df["vol_r"] = df["volume"] / (df["volume"].rolling(20).mean() + 1e-9)
    df["hr"] = df["dt"].dt.hour / 24.0
    tr = pd.concat([df["high"] - df["low"], (df["high"] - df["close"].shift(1)).abs(), (df["low"] - df["close"].shift(1)).abs()], axis=1).max(axis=1)
    df["atr"] = tr.rolling(ATR_PERIOD).mean()
    df = df.dropna().reset_index(drop=True)

    split = int(len(df) * TRAIN_SPLIT)
    eq, mem, trades, eq_curve = INITIAL_CAPITAL, [], [], []
    wa, lb, aw, al = 14.0, 11.0, 0.014, 0.009
    in_pos, side, ep, et, sz, sl, tp, ef, blk, cb = False, 0, 0.0, None, 0.0, 0.0, 0.0, None, 0, 0

    for i, r in df.iterrows():
        ph = "IN_SAMPLE" if i < split else "OUT_OF_SAMPLE"
        rec = [e for t, e in eq_curve if t >= r["timestamp"] - 86400000]
        pk = max(rec) if rec else eq
        if in_pos:
            trig, rx, rsn = False, r["close"], ""
            if side == 1:
                if r["low"] <= sl: rx, rsn, trig = sl, "STOP_LOSS", True
                elif r["high"] >= tp: rx, rsn, trig = tp, "TAKE_PROFIT", True
                elif r["z"] >= 0 and r["obi"] < -0.10: rx, rsn, trig = r["close"], "SIGNAL_EXIT", True
            else:
                if r["high"] >= sl: rx, rsn, trig = sl, "STOP_LOSS", True
                elif r["low"] <= tp: rx, rsn, trig = tp, "TAKE_PROFIT", True
                elif r["z"] <= 0 and r["obi"] > 0.10: rx, rsn, trig = r["close"], "SIGNAL_EXIT", True
            if trig:
                xp = rx * (1.0 - SLIPPAGE_BPS/1e4 if side == 1 else 1.0 + SLIPPAGE_BPS/1e4)
                ret = ((xp - ep) / ep) * side
                gpnl = sz * ret
                fees = sz * (TAKER_FEE_BPS/1e4) * 2.0
                slip = sz * (SLIPPAGE_BPS/1e4) * 2.0
                npnl = gpnl - fees
                eq += npnl
                if npnl > 0: wa += 1.0; aw = 0.9*aw + 0.1*abs(ret)
                else: lb += 1.0; al = 0.9*al + 0.1*abs(ret)
                mem.append((ef, 1 if npnl < 0 else 0))
                trades.append({"phase": ph, "entry_time": et.strftime("%Y-%m-%d %H:%M:%S"), "exit_time": r["dt"].strftime("%Y-%m-%d %H:%M:%S"), "symbol": SYMBOL, "side": "LONG" if side==1 else "SHORT", "entry_price": round(ep,2), "exit_price": round(xp,2), "position_usd": round(sz,2), "gross_pnl": round(gpnl,4), "fees_paid": round(fees,4), "slippage_cost": round(slip,4), "net_pnl": round(npnl,4), "exit_reason": rsn, "equity_after": round(eq,2)})
                in_pos = False
        if not in_pos:
            if ((eq - pk) / pk) <= MAX_24H_DRAWDOWN: cb += 1
            else:
                sig = 1 if (r["z"] < -1.15 and r["obi"] > 0.12) else (-1 if (r["z"] > 1.15 and r["obi"] < -0.12) else 0)
                if sig != 0:
                    fv = np.array([r["z"], r["obi"], r["vol_r"], r["hr"]])
                    blocked = len(mem) >= KNN_K*2 and (sum(x[1] for x in sorted([(np.linalg.norm(fv-f), l) for f, l in mem], key=lambda x: x[0])[:KNN_K]) / KNN_K) >= KNN_LOSS_THRESHOLD
                    if blocked:
                        if ph == "OUT_OF_SAMPLE": blk += 1
                    else:
                        wp = wa / (wa + lb)
                        fk = wp - ((1.0 - wp) / max(aw / max(al, 1e-4), 0.5))
                        sz = eq * float(np.clip(fk * KELLY_FRACTION, 0.10, MAX_LEVERAGE))
                        ep = r["close"] * (1.0 + SLIPPAGE_BPS/1e4 if sig==1 else 1.0 - SLIPPAGE_BPS/1e4)
                        et, side, ef = r["dt"], sig, fv
                        sl = ep - ATR_STOP_MULT*r["atr"] if sig==1 else ep + ATR_STOP_MULT*r["atr"]
                        tp = ep + ATR_TP_MULT*r["atr"] if sig==1 else ep - ATR_TP_MULT*r["atr"]
                        in_pos = True
        eq_curve.append((r["timestamp"], eq))

    tdf = pd.DataFrame(trades)
    tdf.to_csv("backtest_results.csv", index=False)
    print(f"[OK] Saved {len(tdf)} trades (wins + losses) to backtest_results.csv")

    def stats(sub, cap):
        if sub.empty:
            return {"Trades": 0, "Wins": 0, "Losses": 0, "Win Rate": "0.00%", "Profit Factor": "0.00", "Gross PnL": "$0.00", "Fees+Slip": "$0.00", "Net PnL": "$0.00", "Net Return": "0.00%", "Max DD": "0.00%", "Sharpe": "0.00", "Sortino": "0.00"}
        w, l = sub[sub["net_pnl"] > 0], sub[sub["net_pnl"] <= 0]
        pf = w["net_pnl"].sum() / abs(l["net_pnl"].sum()) if len(l) and abs(l["net_pnl"].sum()) > 0 else 0.0
        net, costs = sub["net_pnl"].sum(), sub["fees_paid"].sum() + sub["slippage_cost"].sum()
        rets = sub["net_pnl"] / sub["equity_after"].shift(1).fillna(cap)
        sh = (rets.mean() / (rets.std() + 1e-9)) * math.sqrt(len(sub))
        down_std = rets[rets < 0].std() if len(rets[rets < 0]) > 1 else 1e-9
        so = (rets.mean() / (down_std + 1e-9)) * math.sqrt(len(sub))
        mdd = (((sub["equity_after"] - sub["equity_after"].cummax()) / sub["equity_after"].cummax()).min()) * 100.0
        return {"Trades": len(sub), "Wins": len(w), "Losses": len(l), "Win Rate": f"{len(w)/len(sub)*100:.2f}%", "Profit Factor": f"{pf:.2f}", "Gross PnL": f"${sub['gross_pnl'].sum():,.2f}", "Fees+Slip": f"-${costs:,.2f}", "Net PnL": f"${net:,.2f}", "Net Return": f"{net/cap*100:.2f}%", "Max DD": f"{mdd:.2f}%", "Sharpe": f"{sh:.2f}", "Sortino": f"{so:.2f}"}

    is_df, oos_df = tdf[tdf["phase"] == "IN_SAMPLE"], tdf[tdf["phase"] == "OUT_OF_SAMPLE"]
    oos_cap = is_df["equity_after"].iloc[-1] if not is_df.empty else INITIAL_CAPITAL
    print("\n=== COPY THIS TABLE INTO README.md ===\n")
    print(pd.DataFrame({"In-Sample (70%)": stats(is_df, INITIAL_CAPITAL), "Out-of-Sample (30%)": stats(oos_df, oos_cap)}).to_markdown())
    print(f"\n- **OOS Losing Regimes Blocked by k-NN:** {blk}\n- **24h Circuit Breaker Triggers:** {cb}")

    os.makedirs("assets", exist_ok=True)
    edf = pd.DataFrame(eq_curve, columns=["timestamp", "eq"])
    edf["dt"] = pd.to_datetime(edf["timestamp"], unit="ms", utc=True)
    edf["dd"] = ((edf["eq"] - edf["eq"].cummax()) / edf["eq"].cummax()) * 100.0
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]})
    a1.plot(edf["dt"], edf["eq"], color="#00b4d8", lw=1.8, label="Net Equity ($)")
    a1.axvline(df["dt"].iloc[split], color="#ff9f1c", ls="--", lw=1.5, label="70/30 Split")
    a1.set_title(f"{SYMBOL} Walk-Forward Equity (Net of {TAKER_FEE_BPS}bps Fee + {SLIPPAGE_BPS}bps Slippage)")
    a1.set_ylabel("Equity ($)"); a1.legend(loc="upper left"); a1.grid(True, alpha=0.25)
    a2.fill_between(edf["dt"], edf["dd"], 0, color="#e63946", alpha=0.45)
    a2.axvline(df["dt"].iloc[split], color="#ff9f1c", ls="--", lw=1.5)
    a2.set_ylabel("Drawdown (%)"); a2.set_xlabel("UTC Date"); a2.grid(True, alpha=0.25)
    plt.tight_layout(); plt.savefig("assets/equity_curve.png", dpi=150)
    print("[OK] Saved assets/equity_curve.png")

if __name__ == "__main__":
    run()
