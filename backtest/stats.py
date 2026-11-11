"""统计工具：置信区间与显著性检验。"""
from __future__ import annotations

import math


def wilson_ci(wins: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson 得分区间。小样本比正态近似可靠得多，胜率类指标必须用它。"""
    if n == 0:
        return (float("nan"), float("nan"))
    p = wins / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, centre - half), min(1.0, centre + half))


def binom_p_value(wins: int, n: int, p0: float) -> float:
    """单侧二项检验：观测胜率是否显著高于 p0（H1: p > p0）。"""
    if n == 0:
        return float("nan")
    # 正态近似 + 连续性校正（减 0.5 票），n 上百后足够准
    se = math.sqrt(p0 * (1 - p0) / n)
    if se == 0:
        return float("nan")
    z = (wins - 0.5 - n * p0) / (n * se)
    return 0.5 * math.erfc(z / math.sqrt(2))
