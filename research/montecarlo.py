"""多重检验校正：随机择时蒙特卡洛。

思路：策略族有 m 个候选，最优那个的胜率天然会被"挑选"抬高。
要判断它是不是真的，就得知道「在完全没有优势的情况下，
同一族策略、同样的样本量，最好那个能达到多少」。

做法：保持价格序列不变（真实波动结构保留），只把入场时点随机化，
重复多次，得到「最优胜率」的零分布。
"""

import statistics

from .strategies import Rule, evaluate


def best_of(prices, rules, entries, horizon: int, min_trades: int = 100):
    """在给定入场集合上，找出胜率最高的规则。"""
    best_wr = 0.0
    best_rule = None
    best_n = 0
    for r in rules:
        w, n = evaluate(prices, r, entries, horizon)
        if n < min_trades:
            continue
        wr = w / n
        if wr > best_wr:
            best_wr, best_rule, best_n = wr, r, n
    return best_wr, best_rule, best_n


def null_distribution(prices, rules, n_entries: int, horizon: int, trials: int,
                      seed: int, min_trades: int = 100):
    """随机择时下的「最优胜率」分布。"""
    import random
    rng = random.Random(seed)
    lo = max(r.lookback for r in rules) + 1
    hi = len(prices) - horizon - 1
    if hi <= lo:
        raise ValueError("价格序列太短，无法构造随机入场")
    dist = []
    for _ in range(trials):
        entries = [rng.randrange(lo, hi) for _ in range(n_entries)]
        wr, _, _ = best_of(prices, rules, entries, horizon, min_trades=min_trades)
        dist.append(wr)
    return dist


def summarize_null(dist):
    s = sorted(dist)
    n = len(s)
    return {
        "n": n,
        "mean": statistics.fmean(s),
        "median": s[n // 2],
        "p90": s[int(0.90 * n)],
        "p95": s[int(0.95 * n)],
        "max": s[-1],
    }


def p_value(observed: float, dist) -> float:
    """经验 p 值：零分布里有多大比例能达到观测值。"""
    return sum(1 for d in dist if d >= observed) / len(dist)


def verdict(observed: float, stats, p: float, n_trades: int, payout_b: float,
            breakeven: float, n_rules: int = 0) -> list[str]:
    lines = []
    lines.append(f"观测最优胜率      : {observed*100:.2f}%  (样本 {n_trades} 笔)")
    lines.append(f"随机择时零分布    : 中位数 {stats['median']*100:.2f}%  "
                 f"90分位 {stats['p90']*100:.2f}%  95分位 {stats['p95']*100:.2f}%")
    lines.append(f"经验 p 值         : {p:.3f}")
    lines.append(f"保本线            : {breakeven*100:.2f}%")
    if p > 0.10:
        lines.append("结论              : 无法排除噪声。这个胜率在纯随机择时下同样常见。")
    elif p > 0.05:
        lines.append("结论              : 边缘。样本不足以支持「有优势」的判断。")
    else:
        lines.append("结论              : 优于零分布 95 分位，值得用独立样本复核。")
    need = f"{stats['p95']*100:.2f}%"
    lines.append(f"要在这个样本量下宣称有优势，胜率需超过 {need}"
                 f"（{n_rules} 个规则被搜索后的 95 分位门槛）")
    return lines
