import asyncio
import sqlite3
from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
import uvicorn

from crypto_futures_quant import LIVE_MARKET_STATE, PORTFOLIO_METRICS, run_futures_quant

bot_task = None
bot_running = False

@asynccontextmanager
async def lifespan(app: FastAPI):
    global bot_task, bot_running
    bot_running = True
    bot_task = asyncio.create_task(run_futures_quant())
    yield
    if bot_task:
        bot_task.cancel()

app = FastAPI(lifespan=lifespan)

def get_recent_trades():
    try:
        conn = sqlite3.connect("quant_futures_memory.db")
        cursor = conn.execute(
            "SELECT symbol, side, z_score, obi, pnl_usdt, is_loss, exit_reason FROM futures_trades ORDER BY id DESC LIMIT 15"
        )
        rows = cursor.fetchall()
        conn.close()
        return rows
    except Exception:
        return []

def get_recent_logs():
    try:
        with open("crypto_futures_quant.log", "r") as f:
            return "".join(f.readlines()[-15:])
    except Exception:
        return "Waiting for bot logs..."

@app.post("/toggle")
async def toggle_bot():
    global bot_task, bot_running
    if bot_running and bot_task:
        bot_task.cancel()
        bot_running = False
    else:
        bot_running = True
        bot_task = asyncio.create_task(run_futures_quant())
    return {"running": bot_running}

def format_action_badge(action: str) -> str:
    if action == "BUY":
        return "<span style='background:#10b981;color:#fff;padding:4px 10px;border-radius:4px;font-weight:bold'>BUY</span>"
    if action == "SELL":
        return "<span style='background:#ef4444;color:#fff;padding:4px 10px;border-radius:4px;font-weight:bold'>SELL</span>"
    return "<span style='background:#f59e0b;color:#0f172a;padding:4px 10px;border-radius:4px;font-weight:bold'>HOLD</span>"

@app.get("/", response_class=HTMLResponse)
async def dashboard():
    trades = get_recent_trades()
    logs = get_recent_logs()
    status_color = "#10b981" if bot_running else "#ef4444"
    status_text = "RUNNING 24/7" if bot_running else "STOPPED"

    price_rows = "".join(
        f"<tr>"
        f"<td><strong>{sym}</strong></td>"
        f"<td style='color:#38bdf8;font-weight:bold'>${data['price']:,.2f}</td>"
        f"<td>{format_action_badge(data.get('action', 'HOLD'))}</td>"
        f"<td style='color:#cbd5e1'>{data.get('reason', 'Scanning...')}</td>"
        f"<td>{data.get('obi', 0.0):+.2f}</td>"
        f"<td>{data['z_score']}</td>"
        f"<td>{data['sentiment']}</td>"
        f"<td>{data['funding']}%</td>"
        f"<td>{data.get('latency', 0)} ms</td>"
        f"<td>{data['updated']}</td>"
        f"</tr>"
        for sym, data in LIVE_MARKET_STATE.items()
    ) or "<tr><td colspan='10'>Fetching live prices & L2 order book... (refreshing in 3s)</td></tr>"

    trade_rows = "".join(
        f"<tr><td>{t[0]}</td><td>{t[1]}</td><td>{t[2]}</td><td>{t[3]:+.2f}</td>"
        f"<td style='color:{'#ef4444' if t[5] else '#10b981'}'>${t[4]:.2f}</td><td>{t[6]}</td></tr>"
        for t in trades
    ) or "<tr><td colspan='6'>No completed trades recorded in memory yet.</td></tr>"

    return f"""
    <!DOCTYPE html>
    <html>
    <head>
        <title>Quant Trader Microstructure Terminal</title>
        <meta http-equiv="refresh" content="3">
        <style>
            body {{ font-family: Arial, sans-serif; background: #0f172a; color: #f8fafc; padding: 24px; }}
            .header {{ display: flex; justify-content: space-between; align-items: center; }}
            .badge {{ background: {status_color}; padding: 8px 16px; border-radius: 6px; font-weight: bold; }}
            button {{ background: #3b82f6; color: white; border: none; padding: 10px 18px; border-radius: 6px; cursor: pointer; font-size: 14px; }}
            .cards {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 16px; margin: 20px 0; }}
            .card {{ background: #1e293b; padding: 16px; border-radius: 8px; border: 1px solid #334155; }}
            .card-title {{ font-size: 12px; color: #94a3b8; text-transform: uppercase; }}
            .card-val {{ font-size: 22px; font-weight: bold; color: #38bdf8; margin-top: 6px; }}
            table {{ width: 100%; border-collapse: collapse; margin-top: 12px; margin-bottom: 24px; background: #1e293b; }}
            th, td {{ padding: 12px; border-bottom: 1px solid #334155; text-align: left; }}
            pre {{ background: #020617; padding: 16px; border-radius: 8px; overflow-x: auto; color: #38bdf8; font-size: 13px; }}
        </style>
    </head>
    <body>
        <div class="header">
            <h1>24/7 Crypto Quant Trader Terminal</h1>
            <div>
                <span class="badge">{status_text}</span>
                <button onclick="fetch('/toggle', {{method:'POST'}}).then(() => location.reload())">
                    Start / Stop Bot
                </button>
            </div>
        </div>

        <div class="cards">
            <div class="card"><div class="card-title">Live Sharpe Ratio</div><div class="card-val">{PORTFOLIO_METRICS['sharpe_ratio']}</div></div>
            <div class="card"><div class="card-title">Win Rate</div><div class="card-val">{PORTFOLIO_METRICS['win_rate']}%</div></div>
            <div class="card"><div class="card-title">Avg Slippage</div><div class="card-val">{PORTFOLIO_METRICS['avg_slippage_bps']} bps</div></div>
            <div class="card"><div class="card-title">Net Realized PnL</div><div class="card-val">${PORTFOLIO_METRICS['net_pnl_usdt']:+.2f}</div></div>
        </div>

        <h2>Live Perpetual Futures Scanner & Level-2 Microstructure</h2>
        <table>
            <tr>
                <th>Contract</th><th>Last Price</th><th>Signal</th><th>Decision Reason</th>
                <th>L2 OBI</th><th>Z-Score</th><th>News</th><th>Funding</th><th>Latency</th><th>Updated</th>
            </tr>
            {price_rows}
        </table>

        <h2>Self-Improving Mistake Memory (Recent Trades)</h2>
        <table>
            <tr><th>Pair</th><th>Side</th><th>Z-Score</th><th>L2 OBI</th><th>Net PnL</th><th>Status / Mistake</th></tr>
            {trade_rows}
        </table>

        <h2>Live Execution Logs</h2>
        <pre>{logs}</pre>
    </body>
    </html>
    """

if __name__ == "__main__":
    uvicorn.run("dashboard_app:app", host="127.0.0.1", port=8000, reload=False)
