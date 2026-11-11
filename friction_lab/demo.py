"""交易记录读取与演示数据生成。

真实使用时把回测引擎输出的 CSV 丢进来即可，只需这几列：
    trade_id, side, ret_bp, strike, stake, payout_b
其中 ret_bp 是「开仓价到结算价的变动（基点，正=涨）」——这一列是摩擦建模的关键，
缺了它就只能做赔率敏感度，做不了 strike 噪声翻转。
"""

import csv
import math
import random

from .settle import Trade

REQUIRED = ("side", "stake", "payout_b")


def load_csv(path: str) -> tuple[list[Trade], bool]:
    """返回 (trades, has_ret)。has_ret=False 表示无法做 strike 噪声分析。"""
    rows = []
    has_ret = None
    with open(path, encoding="utf-8-sig", newline="") as f:
        for i, r in enumerate(csv.DictReader(f)):
            missing = [k for k in REQUIRED if k not in r]
            if missing:
                raise ValueError(f"缺少必需列: {missing}")
            if has_ret is None:
                has_ret = "ret_bp" in r and r.get("ret_bp", "") != ""
            if has_ret:
                ret = float(r["ret_bp"])
            else:
                ret = 1.0 if str(r.get("win", "")).lower() in ("1", "true", "win") else -1.0
            rows.append(Trade(
                trade_id=r.get("trade_id") or f"t{i}",
                side=str(r["side"]).lower(),
                ret_bp=ret,
                strike=float(r.get("strike") or 0.0),
                stake=float(r["stake"]),
                payout_b=float(r["payout_b"]),
            ))
    return rows, bool(has_ret)


def _norm_ppf_guess(p: float, lo: float = -6.0, hi: float = 6.0) -> float:
    """标准正态分位数，二分法。只为生成演示数据，不追求极致精度。"""
    for _ in range(200):
        mid = (lo + hi) / 2
        cdf = 0.5 * (1.0 + math.erf(mid / math.sqrt(2.0)))
        if cdf < p:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def make_trades(n: int = 448, win_rate: float = 0.5558, vol_bp: float = 8.0,
                payout_b: float = 0.78, stake: float = 1.0,
                seed: int = 20261109) -> list[Trade]:
    """生成与工作总结里量级一致的演示交易：448 笔、55.58% 胜率、0.78 赔付。

    生成方式是"先定胜率，再反推漂移"，所以这是理想情况下的上限，
    真实回测里的分布通常更差。它的用途是校准工具链，不是替代真实数据。
    """
    rng = random.Random(seed)
    mu = vol_bp * _norm_ppf_guess(win_rate)
    out = []
    for i in range(n):
        side = "up" if rng.random() < 0.6 else "down"
        sign = 1.0 if side == "up" else -1.0
        ret = rng.gauss(sign * mu, vol_bp)
        out.append(Trade(f"demo{i:04d}", side, ret, 100000.0, stake, payout_b))

    # 抽样噪声会让胜率偏离目标，这里做一次确定性对齐，保证演示数字与工作总结一致
    def won(t: Trade) -> bool:
        return t.ret_bp > 0 if t.side == "up" else t.ret_bp < 0

    target = round(n * win_rate)
    order = list(range(n))
    rng.shuffle(order)
    for i in order:
        t = out[i]
        cur = sum(won(x) for x in out)
        if cur == target:
            break
        if cur > target and won(t):
            t.ret_bp = -abs(t.ret_bp)
        elif cur < target and not won(t):
            t.ret_bp = abs(t.ret_bp)
    return out
