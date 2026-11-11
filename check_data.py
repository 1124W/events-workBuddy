"""数据体检：确认拼接的历史 K 线没有错位、缺口、单位混乱。

任何回测结论都建立在数据正确的前提上。这个脚本检查六件事：
  1. 时间戳严格递增、无重复
  2. 间隔是否全为 60 秒（缺口会破坏 rolling 特征）
  3. 相邻 bar 的价格连续性（open[t] 应接近 close[t-1]）
  4. 月度文件边界是否存在跳空（拼接错位的典型症状）
  5. 各月文件的时间戳单位是否一致
  6. 年度价格变化 vs 上涨分钟占比（检查是否存在隐藏漂移）
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from datahub.vision import DATA_DIR, load_klines


def check(symbol: str = "BTCUSDT"):
    df = load_klines(symbol, "2023-11", "2026-10", verbose=False)
    print(f"=== {symbol} 数据体检 ===")
    print(f" 行数 {len(df):,}   区间 {df['ts'].min()} → {df['ts'].max()}")

    # 1. 单调性与重复
    mono = df["ts"].is_monotonic_increasing
    dup = df["ts"].duplicated().sum()
    print(f"\n[1] 时间戳递增 {mono}   重复 {dup}")

    # 2. 间隔
    dt = df["ts"].diff().dt.total_seconds().dropna()
    vc = dt.value_counts().head(5)
    print(f"\n[2] 间隔分布（秒，前 5 种）")
    for k, v in vc.items():
        print(f"     {k:>8.0f}s : {v:>8,}")
    gaps = (dt != 60).sum()
    print(f"     非 60s 的间隔 {gaps:,} 个（{gaps/len(dt)*100:.3f}%）")
    big = df.loc[dt[dt > 60].index]
    if len(big):
        print(f"     最大缺口 {dt.max():.0f}s 发生在 {big['ts'].iloc[0]}")

    # 3. 价格连续性
    jump = (df["open"] / df["close"].shift(1) - 1).abs() * 1e4
    print(f"\n[3] 相邻 bar 跳空（bp）：中位 {jump.median():.2f}  "
          f"p99 {jump.quantile(0.99):.2f}  最大 {jump.max():.1f}")
    worst = df.loc[jump.nlargest(5).index, "ts"].tolist()
    print(f"     最大的 5 个跳空发生在：{[str(t)[:16] for t in worst]}")

    # 4. 月度边界
    df["ym"] = df["ts"].dt.strftime("%Y-%m")
    edge = df.groupby("ym").apply(
        lambda g: pd.Series({
            "首": g["close"].iloc[0],
            "末": g["close"].iloc[-1],
            "bar数": len(g),
        }), include_groups=False
    )
    print(f"\n[4] 各月 bar 数（应恒为 44640 或略少）")
    bad = edge[edge["bar数"] < 43000]
    print(f"     bar 数不足 43000 的月份：{len(bad)} 个")
    if len(bad):
        print(bad.to_string())

    # 5. 年度漂移对照
    print(f"\n[5] 年度：价格变化 vs 上涨分钟占比")
    df["year"] = df["ts"].dt.year
    print(f" {'年':>6} {'首价':>10} {'末价':>10} {'年涨跌':>8} {'上涨分钟占比':>12}")
    for y, g in df.groupby("year"):
        up = (g["close"].diff() > 0).mean()
        chg = g["close"].iloc[-1] / g["close"].iloc[0] - 1
        print(f" {y:>6} {g['close'].iloc[0]:>10.0f} {g['close'].iloc[-1]:>10.0f} "
              f"{chg*100:>7.1f}% {up*100:>11.2f}%")
    up_all = (df["close"].diff() > 0).mean()
    print(f" 全区间：{df['close'].iloc[0]:.0f} → {df['close'].iloc[-1]:.0f} "
          f"（{(df['close'].iloc[-1]/df['close'].iloc[0]-1)*100:+.1f}%），"
          f"上涨分钟占比 {up_all*100:.2f}%")
    print(" → 若整体上涨但上涨分钟占比 <50%，说明分布正偏（少数大涨分钟贡献涨幅），")
    print("   这会让『无脑做跌』在多数分钟上成立，属于市场漂移而非预测能力。")

    # 6. 单位一致性
    print(f"\n[6] 原始文件时间戳量级抽查")
    for f in sorted((DATA_DIR / "raw").glob(f"{symbol}-1m-*.zip"))[:3] + \
             sorted((DATA_DIR / "raw").glob(f"{symbol}-1m-*.zip"))[-2:]:
        import zipfile
        with zipfile.ZipFile(f) as z:
            with z.open(z.namelist()[0]) as fh:
                v = fh.readline().decode().split(",")[0]
        mag = "微秒" if int(v) > 1e15 else "毫秒"
        print(f"     {f.name:<34} {v:>17}  {mag}")


if __name__ == "__main__":
    check(sys.argv[1] if len(sys.argv) > 1 else "BTCUSDT")
