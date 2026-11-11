"""结算口径核查：价格"没动"的那些分钟，到底占多少。

起因：同一批样本，把"平局"算作做跌胜利时胜率 56.32%，严格按"跌才算赢"
只有 48.53%。差 7.79pp。若真是平局造成的，那么之前看到的"做跌优势"
完全不存在，且实盘会直接亏钱（平台通常判平局退款或算未达成）。

这个脚本把三种结算规则的结果摆在一起：
  A. 涨才算赢（严格）      —— 最保守
  B. 平局算赢/退款          —— 对玩家最有利
  C. 平局算输               —— 对玩家最不利
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

PAYOUT = 0.80
BE = 1 / (1 + PAYOUT)


def analyze(path: str):
    f = pd.read_csv(path)
    f["conf"] = (f["p"] - 0.5).abs()
    f["side"] = np.where(f["p"] >= 0.5, "up", "down")
    # fwd_bp 是 close→next_close 的基点变动
    f["ret"] = f["fwd_bp"]

    print("=" * 74)
    print("全样本三种结算结果分布")
    print("=" * 74)
    n = len(f)
    up = (f["ret"] > 0).sum()
    flat = (f["ret"] == 0).sum()
    dn = (f["ret"] < 0).sum()
    print(f"  涨 {up:>10,} ({up/n*100:>6.3f}%)")
    print(f"  平 {flat:>10,} ({flat/n*100:>6.3f}%)   ← 关键")
    print(f"  跌 {dn:>10,} ({dn/n*100:>6.3f}%)")

    print("\n" + "=" * 74)
    print("按置信度分层：做跌方向的三种结算胜率")
    print("=" * 74)
    print(f" {'阈值':>5} {'笔数':>9} {'跌':>7} {'平':>7} {'涨':>7} "
          f"{'A 严格':>8} {'B 平算赢':>9} {'C 平算输':>9}")
    for mt in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10):
        s = f[(f["conf"] >= mt) & (f["side"] == "down")]
        if len(s) < 200:
            continue
        m = len(s)
        d = (s["ret"] < 0).sum() / m
        fl = (s["ret"] == 0).sum() / m
        u = (s["ret"] > 0).sum() / m
        print(f" {mt:>5.2f} {m:>9,} {d*100:>6.2f}% {fl*100:>6.2f}% {u*100:>6.2f}% "
              f"{d*100:>7.2f}% {(d+fl)*100:>8.2f}% {d*100:>8.2f}%")

    print("\n" + "=" * 74)
    print("做涨方向（严格口径，不受平局影响）")
    print("=" * 74)
    print(f" {'阈值':>5} {'笔数':>9} {'胜率':>8} {'EV/笔':>8} {'对保本':>8}")
    for mt in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12):
        s = f[(f["conf"] >= mt) & (f["side"] == "up")]
        if len(s) < 200:
            continue
        wr = (s["ret"] > 0).mean()
        print(f" {mt:>5.2f} {len(s):>9,} {wr*100:>7.2f}% {wr*1.8-1:>7.2%} "
              f"{'+' if wr > BE else '-':>8}")

    print("\n" + "=" * 74)
    print("平局的时间分布（判断是否只集中在低流动性时段）")
    print("=" * 74)
    g = f.assign(hour=pd.to_datetime(f["ts"], utc=True).dt.hour)
    h = g.groupby("hour")["ret"].apply(lambda x: (x == 0).mean())
    print(" 小时(UTC) " + " ".join(f"{i:>5}" for i in range(0, 24, 3)))
    print(" 平局占比  " + " ".join(f"{h.get(i, 0)*100:>5.1f}" for i in range(0, 24, 3)))


if __name__ == "__main__":
    analyze(sys.argv[1] if len(sys.argv) > 1 else "out/oos_BTCUSDT_h1_lr.csv")
