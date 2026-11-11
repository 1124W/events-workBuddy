"""策略搜索 + 多重检验校正。

用法:
    python run_search.py                  # 纯随机游走（零假设样本）
    python run_search.py prices.csv       # 你的 1 分钟收盘价序列
    python run_search.py --drift 0.3      # 注入已知优势，检验工具能否识别
"""

import os
import sys
import time

from friction_lab.power import breakeven_winrate
from research.data import load_prices, synth_prices
from research.montecarlo import (best_of, null_distribution, p_value,
                                 summarize_null, verdict)
from research.strategies import evaluate, family

HORIZON = 60
STEP = 60
PAYOUT = 0.80
TRIALS = 200


def main():
    args = [a for a in sys.argv[1:]]
    drift = 0.0
    csv_path = None
    if "--drift" in args:
        k = args.index("--drift")
        drift = float(args[k + 1])
        del args[k:k + 2]
    if args:
        csv_path = args[0]

    if csv_path:
        prices = load_prices(csv_path)
        src = f"{csv_path}（{len(prices)} 根）"
    else:
        prices = synth_prices(30000, seed=7, vol_bp=8.0, drift_bp=drift)
        src = f"合成随机游走 {len(prices)} 根，drift={drift}bp/bar"

    rules = family()
    entries = list(range(130, len(prices) - HORIZON - 1, STEP))

    print("=" * 64)
    print(f"数据    : {src}")
    print(f"规则族  : {len(rules)} 个（多空 × 顺势/反转 × 5 回看 × 4 阈值）")
    print(f"入场    : 每 {STEP} 根一次，共 {len(entries)} 个时点")
    print(f"持有    : {HORIZON} 根    名义赔付: {PAYOUT}    保本: "
          f"{breakeven_winrate(PAYOUT)*100:.2f}%")
    print("=" * 64)

    t0 = time.time()
    obs_wr, obs_rule, obs_n = best_of(prices, rules, entries, HORIZON, min_trades=100)
    print(f"\n搜索完成（{time.time()-t0:.1f}s），最优规则：{obs_rule.name}")
    print(f"胜率 {obs_wr*100:.2f}%  交易 {obs_n} 笔")

    scored = []
    for r in rules:
        w, n = evaluate(prices, r, entries, HORIZON)
        if n >= 100:
            scored.append((w / n, n, r.name))
    scored.sort(reverse=True)
    print("\n前 6 名（这正是「挑选」的来源）:")
    print(f"  {'规则':<22}{'胜率':>8}{'笔数':>7}")
    for wr, n, name in scored[:6]:
        print(f"  {name:<22}{wr*100:>7.2f}%{n:>7}")

    print("\n随机择时蒙特卡洛（保持价格序列，只打乱入场时点）...")
    t0 = time.time()
    null_prices = synth_prices(len(prices), seed=99, vol_bp=8.0, drift_bp=0.0) \
        if (not csv_path and drift != 0.0) else prices
    dist = null_distribution(null_prices, rules, len(entries), HORIZON,
                             trials=TRIALS, seed=2026, min_trades=100)
    stats = summarize_null(dist)
    p = p_value(obs_wr, dist)
    print(f"完成（{time.time()-t0:.1f}s，{TRIALS} 次）\n")

    for line in verdict(obs_wr, stats, p, obs_n, PAYOUT, breakeven_winrate(PAYOUT),
                        n_rules=len(rules)):
        print(line)

    print("\n零分布直方（最优胜率的分布，不是单个策略的分布）:")
    lo = min(dist)
    hi = max(dist)
    buckets = [0] * 12
    for d in dist:
        idx = min(11, int((d - lo) / (hi - lo + 1e-12) * 12))
        buckets[idx] += 1
    for b, cnt in zip(range(12), buckets):
        left = lo + (hi - lo) * b / 12
        bar = "#" * int(cnt / max(buckets) * 46)
        print(f"  {left*100:5.2f}% |{bar}")
    print(f"\n注：价格区间 {prices[0]:.0f} → {prices[-1]:.0f}，共 {len(prices)} 根。")


if __name__ == "__main__":
    main()
