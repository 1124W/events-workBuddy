"""实时行情：从币安公开只读端点拉最新 K 线。

端点 data-api.binance.vision 是官方公开数据服务，无需 API key、不下单，
只读行情。实测在当前网络环境下可用，延迟 < 1 分钟。
"""
from __future__ import annotations

import json
import subprocess
import time
from urllib.parse import quote

import pandas as pd

API = "https://data-api.binance.vision/api/v3"

COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]
NUMERIC = [
    "open", "high", "low", "close", "volume", "quote_volume",
    "trades", "taker_buy_base", "taker_buy_quote",
]


def _get(path: str, timeout: int = 15) -> object:
    proc = subprocess.run(
        ["curl", "-g", "-sS", "-m", str(timeout), f"{API}{path}"],
        capture_output=True, text=True,
    )
    if proc.returncode != 0:
        raise ConnectionError(f"请求失败: {proc.stderr.strip()[:200]}")
    return json.loads(proc.stdout)


def fetch_bars(symbol: str = "BTCUSDT", limit: int = 500, interval: str = "1m") -> pd.DataFrame:
    """拉最近 limit 根 K 线（含当前未收盘的那根）。"""
    raw = _get(f"/klines?symbol={symbol}&interval={interval}&limit={min(limit, 1000)}")
    rows = []
    for k in raw:
        rows.append([k[0], k[1], k[2], k[3], k[4], k[5], k[6],
                     k[7], k[8], k[9], k[10], 0])
    df = pd.DataFrame(rows, columns=COLS)
    df["ts"] = pd.to_datetime(df["open_time"], unit="ms", utc=True)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["ts"] + NUMERIC]


def fetch_price(symbol: str = "BTCUSDT") -> float:
    return float(_get(f"/ticker/price?symbol={symbol}")["price"])


def fetch_prices(symbols: list[str]) -> dict[str, float]:
    """一次拉多个币的最新成交价，比逐个请求省一半往返。"""
    q = "[" + ",".join(f'"{s}"' for s in symbols) + "]"
    raw = _get(f"/ticker/price?symbols={q}")
    if isinstance(raw, dict):                     # 参数不被接受时返回错误对象
        raise ConnectionError(f"批量取价失败：{raw}")
    return {d["symbol"]: float(d["price"]) for d in raw}


def wait_next_bar(poll: float = 5.0, max_wait: float = 90.0) -> None:
    """阻塞到下一根 1 分钟 K 线开始。"""
    t0 = time.time()
    first = fetch_bars(limit=1)["ts"].iloc[-1]
    while time.time() - t0 < max_wait:
        time.sleep(poll)
        now = fetch_bars(limit=1)["ts"].iloc[-1]
        if now > first:
            return
