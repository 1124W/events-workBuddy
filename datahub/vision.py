"""从币安官方历史数据站（data.binance.vision）下载历史 K 线并本地缓存。

这是真实数据源，不是模拟数据：
  - 无需 API key、无需注册、不受实时接口的网络限制
  - 月度文件覆盖该币种上市至今全部历史
  - 1 分钟 K 线自带 taker 买入量，可还原成交不平衡

用法：
    from datahub.vision import load_klines
    df = load_klines("BTCUSDT", "2024-01", "2026-10")

下载一次后写入 data/*.parquet，后续直接读缓存。
"""
from __future__ import annotations

import subprocess
import zipfile
from pathlib import Path

import pandas as pd

BASE = "https://data.binance.vision/data/spot/monthly/klines"
ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
RAW_DIR = DATA_DIR / "raw"

COLS = [
    "open_time", "open", "high", "low", "close", "volume", "close_time",
    "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore",
]
NUMERIC = [
    "open", "high", "low", "close", "volume", "quote_volume",
    "trades", "taker_buy_base", "taker_buy_quote",
]


def _month_range(start: str, end: str) -> list[str]:
    """['2024-01', '2024-02', ...] 闭区间。"""
    s = pd.Period(start, freq="M")
    e = pd.Period(end, freq="M")
    return [str(p) for p in pd.period_range(s, e, freq="M")]


def _download(url: str, dest: Path, timeout: int = 180) -> bool:
    """用 curl 下载（已验证可穿透当前网络环境）。返回是否成功。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".part")
    proc = subprocess.run(
        ["curl", "-sS", "-L", "--fail", "-m", str(timeout), "-o", str(tmp), url],
        capture_output=True, text=True,
    )
    if proc.returncode != 0 or not tmp.exists() or tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        return False
    tmp.replace(dest)
    return True


def fetch_month(symbol: str, month: str) -> pd.DataFrame | None:
    """取单个 (币种, 月份) 的 1 分钟 K 线。缺失返回 None（该月未上市或文件未生成）。"""
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    zp = RAW_DIR / f"{symbol}-1m-{month}.zip"

    if not zp.exists():
        url = f"{BASE}/{symbol}/1m/{symbol}-1m-{month}.zip"
        if not _download(url, zp):
            return None

    try:
        with zipfile.ZipFile(zp) as z:
            name = z.namelist()[0]
            with z.open(name) as fh:
                df = pd.read_csv(fh, header=None, names=COLS)
    except (zipfile.BadZipFile, IndexError):
        zp.unlink(missing_ok=True)
        return None

    # 部分月份文件带表头
    if df.iloc[0]["open_time"] == "open_time":
        df = df.iloc[1:].reset_index(drop=True)

    df["open_time"] = df["open_time"].astype("int64")
    # 时间戳单位随年份变化：2025 年前是毫秒，之后是微秒
    unit = "us" if df["open_time"].iloc[0] > 1e15 else "ms"
    df["ts"] = pd.to_datetime(df["open_time"], unit=unit, utc=True)
    for c in NUMERIC:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df[["ts"] + NUMERIC]


def load_klines(symbol: str, start: str, end: str, verbose: bool = True) -> pd.DataFrame:
    """加载区间内全部 1 分钟 K 线，按时间排序去重。"""
    cache = DATA_DIR / f"{symbol}_1m_{start}_{end}.parquet"
    if cache.exists():
        if verbose:
            print(f"  [cache] {cache.name}")
        return pd.read_parquet(cache)

    frames, missing = [], []
    months = _month_range(start, end)
    for i, m in enumerate(months, 1):
        df = fetch_month(symbol, m)
        if df is None:
            missing.append(m)
        else:
            frames.append(df)
        if verbose and i % 6 == 0:
            print(f"  {symbol} {i}/{len(months)} 月", flush=True)

    if not frames:
        raise RuntimeError(f"{symbol} 在 {start}~{end} 没有任何数据")

    out = (
        pd.concat(frames, ignore_index=True)
        .drop_duplicates("ts")
        .sort_values("ts")
        .reset_index(drop=True)
    )
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    out.to_parquet(cache, index=False)

    if verbose:
        print(f"  {symbol}: {len(out):,} 根 1m  {out['ts'].min()} → {out['ts'].max()}"
              + (f"  缺 {len(missing)} 月" if missing else ""))
    return out
