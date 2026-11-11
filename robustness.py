"""稳健性检验：判断"做跌优势"是预测能力，还是市场漂移 + 买卖价跳动。

三个必须回答的问题：
  Q1 超额从哪来？
     基线不是 50%。BTC 每分钟上涨的概率只有 48.4%，所以"无脑做跌"本身
     就有 51.6% 胜率。必须有这个对照，才知道模型到底贡献了多少。

  Q2 是不是只在下跌年份有效？
     按年拆开，看超额在各年是否稳定。只在一两年有效 = 不可用。

  Q3 是不是买卖价跳动（bid-ask bounce）造成的假象？
     用最后一笔成交价 close 做标签，会带上"这次成交在买价还是卖价"的抖动。
     换成下一根 bar 的开盘价（更接近连续价格），若优势大幅衰减，
     说明赚的是微观结构噪声——而事件合约平台结算用的是它自己的价格快照，
     未必是币安最后一笔成交价，这个优势大概率拿不到。
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from datahub.vision import load_klines

PAYOUT = 0.80
BREAKEVEN = 1 / (1 + PAYOUT)


def main(path: str, symbol: str = "BTCUSDT"):
    f = pd.read_csv(path)
    f["ts"] = pd.to_datetime(f["ts"], utc=True)
    bars = load_klines(symbol, "2023-11", "2026-10", verbose=False)
    b = bars[["ts", "open", "close"]].copy()
    b["next_open"] = b["open"].shift(-1)
    b["next_close"] = b["close"].shift(-1)
    m = f.merge(b, on="ts", how="inner").dropna(subset=["next_open", "next_close"])
    print(f"对齐后 {len(m):,} 条（原 {len(f):,}）")

    m["side"] = np.where(m["p"] >= 0.5, "up", "down")
    m["conf"] = (m["p"] - 0.5).abs()
    m["year"] = m["ts"].dt.year

    up = m["side"] == "up"
    # 三种结算口径
    m["win_close"] = np.where(up, m["next_close"] > m["close"], m["next_close"] < m["close"])
    m["win_open"] = np.where(up, m["next_open"] > m["close"], m["next_open"] < m["close"])
    m["win_rev"] = np.where(up, m["next_close"] < m["close"], m["next_close"] > m["close"])

    print(f"\n{'='*80}")
    print("Q1  模型超额 vs 无脑基线（conf 阈值分层，做跌方向）")
    print(f"{'='*80}")
    print(f" {'阈值':>5} {'笔数':>9} {'模型胜率':>9} {'基线胜率':>9} {'超额':>8} "
          f"{'模型EV':>8} {'基线EV':>8}")
    for mt in (0.0, 0.02, 0.04, 0.06, 0.08, 0.10):
        s = m[(m["conf"] >= mt) & (m["side"] == "down")]
        if len(s) < 200:
            continue
        wr = s["win_close"].mean()
        base = (s["next_close"] < s["close"]).mean()   # 同一批时刻无脑做跌
        print(f" {mt:>5.2f} {len(s):>9,} {wr*100:>8.2f}% {base*100:>8.2f}% "
              f"{(wr-base)*100:>+7.2f}% {wr*1.8-1:>7.2%} {base*1.8-1:>7.2%}")
    print(" 超额 = 模型挑时刻的能力；基线 = 那个时段天然有多少分钟在跌")

    print(f"\n{'='*80}")
    print("Q2  按年拆开（conf>=0.04，做跌）")
    print(f"{'='*80}")
    s = m[(m["conf"] >= 0.04) & (m["side"] == "down")]
    print(f" {'年':>6} {'笔数':>9} {'模型胜率':>9} {'基线胜率':>9} {'超额':>8} {'模型EV':>8}")
    for y, g in s.groupby("year"):
        wr, base = g["win_close"].mean(), (g["next_close"] < g["close"]).mean()
        print(f" {y:>6} {len(g):>9,} {wr*100:>8.2f}% {base*100:>8.2f}% "
              f"{(wr-base)*100:>+7.2f}% {wr*1.8-1:>7.2%}")

    print(f"\n{'='*80}")
    print("Q3  结算口径敏感性（conf>=0.04，做跌）")
    print(f"{'='*80}")
    print(f" {'口径':>26} {'胜率':>8} {'EV/笔':>8} {'判定':>10}")
    for label, col, note in [
        ("close→next_close（原始）", "win_close", ""),
        ("close→next_open（去跳动）", "win_open", ""),
        ("close→next_close（反向对照）", "win_rev", ""),
    ]:
        wr = s[col].mean()
        ok = "过保本" if wr > BREAKEVEN else "未过"
        print(f" {label:>26} {wr*100:>7.2f}% {wr*1.8-1:>7.2%} {ok:>10} {note}")
    print(" 反向对照应约为 1-正向胜率，用来确认计算无误")

    d = s["win_close"].mean() - s["win_open"].mean()
    print(f"\n close→close 比 close→open 高 {(d)*100:+.2f}pp")
    if d > 0.01:
        print(" → 优势中有相当部分来自『收盘价在买卖价之间跳动』。")
        print("   事件合约若用平台自己的指数价结算，这部分拿不到。实盘前必须实测平台 strike 口径。")
    elif d < -0.01:
        print(" → 换成开盘价后优势反而更强，说明不是跳动造成的，信号更稳。")
    else:
        print(" → 两种口径差异很小，跳动的贡献可以忽略。")

    # 波动率分层
    print(f"\n{'='*80}")
    print("附加：按波动率状态分层（conf>=0.04，做跌）")
    print(f"{'='*80}")
    rv = m["fwd_bp"].abs().rolling(60, min_periods=10).mean()
    s2 = m.loc[s.index].copy()
    s2["rv"] = rv.loc[s.index]
    s2 = s2.dropna(subset=["rv"])
    s2["q"] = pd.qcut(s2["rv"], 5, labels=False, duplicates="drop")
    print(f" {'波动分位':>8} {'笔数':>9} {'胜率':>8} {'基线':>8} {'超额':>8}")
    for q, g in s2.groupby("q"):
        wr, base = g["win_close"].mean(), (g["next_close"] < g["close"]).mean()
        print(f" {int(q)+1:>8} {len(g):>9,} {wr*100:>7.2f}% {base*100:>7.2f}% {(wr-base)*100:>+7.2f}%")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/oos_BTCUSDT_h1_lr.csv")
