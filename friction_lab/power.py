"""统计功效工具：判断一份回测结果是否足以支撑结论。

不依赖任何第三方库。核心是回答两个问题：
  1. 我这份结果的置信区间是否跨过了保本线？
  2. 要证明目标优势，我需要多少笔样本？
"""

import math

Z_95 = 1.959964
Z_80 = 0.841621


def breakeven_winrate(payout_b: float) -> float:
    """固定赔率下的保本胜率。b=0.8 -> 55.56%。"""
    return 1.0 / (1.0 + payout_b)


def expected_value(p: float, payout_b: float) -> float:
    """每单位本金的期望收益。"""
    return p * (1.0 + payout_b) - 1.0


def kelly_fraction(p: float, payout_b: float) -> float:
    """全 Kelly 比例；负期望返回 0。"""
    return max(0.0, (p * (1.0 + payout_b) - 1.0) / payout_b)


def wilson_ci(k: int, n: int, z: float = Z_95) -> tuple[float, float]:
    """胜率的 Wilson 置信区间，小样本下比正态近似可靠。"""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + z * z / n
    center = p + z * z / (2.0 * n)
    half = z * math.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
    return ((center - half) / denom, (center + half) / denom)


def standard_error(p: float, n: int) -> float:
    if n <= 1:
        return float("inf")
    return math.sqrt(p * (1.0 - p) / n)


def required_n(p0: float, p1: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """单侧检验：区分 p1 与零假设 p0 所需样本量（两比例 z 检验近似）。"""
    z_a = 1.644854 if abs(alpha - 0.05) < 1e-9 else Z_95
    z_b = Z_80 if abs(power - 0.80) < 1e-9 else 1.281552
    d = abs(p1 - p0)
    if d < 1e-12:
        return 10 ** 9
    pbar = (p0 + p1) / 2.0
    num = z_a * math.sqrt(2.0 * pbar * (1.0 - pbar)) + z_b * math.sqrt(
        p0 * (1.0 - p0) + p1 * (1.0 - p1)
    )
    return int(math.ceil((num / d) ** 2))


def verdict(k: int, n: int, payout_b: float) -> dict:
    """给定盈亏笔数与赔率，给出能不能下结论的判断。"""
    p = k / n if n else 0.0
    lo, hi = wilson_ci(k, n)
    be = breakeven_winrate(payout_b)
    if lo > be:
        call = "有优势"
    elif hi < be:
        call = "证伪"
    else:
        call = "样本不足，无法判断"
    return {
        "trades": n,
        "wins": k,
        "win_rate": p,
        "ci_low": lo,
        "ci_high": hi,
        "breakeven": be,
        "se": standard_error(p, n),
        "call": call,
        "need_n_for_2pp": required_n(p, be + 0.02),
    }
