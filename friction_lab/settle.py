"""摩擦层结算：把一份"干净"的成交记录重新按真实摩擦条件结算一遍。

设计取舍：不重放 tick，而是用「开仓到到期的价格变动 ret_bp」作为结算输入。
这样只需回测引擎输出一列 ret_bp，就能精确复现 strike 噪声导致的翻转，
不需要保存全量盘口。
"""

from dataclasses import dataclass, replace
import math
import random


@dataclass(frozen=True)
class Friction:
    """四层摩擦的参数。全部默认为 0 = 理想回测。"""

    strike_noise_bp: float = 0.0      # 平台 strike 与你观测价的偏差标准差
    latency_ms: float = 0.0           # 决策到被接受的延迟
    vol_bp_per_s: float = 1.0         # 标的价格的每秒波动，用于把延迟折算成价格噪声
    payout_delta: float = 0.0         # 赔付退化（手续费/大额差赔率），如 -0.02
    capacity_ratio: float = 1.0       # 实际成交金额占目标金额的比例
    no_fill_prob: float = 0.0         # 被拒单概率

    def effective_sigma(self) -> float:
        """strike 噪声与延迟噪声独立，方差相加。"""
        lat = self.vol_bp_per_s * self.latency_ms / 1000.0
        return math.hypot(self.strike_noise_bp, lat)


@dataclass
class Trade:
    """一笔候选交易。ret_bp = 开仓价到结算价的变动（基点，正=涨）。"""

    trade_id: str
    side: str                 # "up" | "down"
    ret_bp: float
    strike: float
    stake: float
    payout_b: float


@dataclass
class Outcome:
    trade_id: str
    filled: bool
    win: bool
    pnl: float
    flipped: bool             # 摩擦是否把结果翻转了
    sigma_bp: float
    payout_used: float


def _wins(side: str, edge_bp: float) -> bool:
    """edge_bp > 0 表示对你有利的方向。"""
    return edge_bp > 0 if side == "up" else edge_bp < 0


def settle(trade: Trade, fr: Friction, rng: random.Random) -> Outcome:
    sigma = fr.effective_sigma()

    if fr.no_fill_prob > 0.0 and rng.random() < fr.no_fill_prob:
        return Outcome(trade.trade_id, False, False, 0.0, False, sigma, trade.payout_b)

    if sigma > 0.0:
        # 平台 strike 相对你的观测价偏移 delta，等价于你的有效 edge 反向移动 delta
        delta = rng.gauss(0.0, sigma)
    else:
        delta = 0.0

    edge = trade.ret_bp - delta
    win = _wins(trade.side, edge)
    clean_win = _wins(trade.side, trade.ret_bp)
    flipped = win != clean_win

    payout = trade.payout_b + fr.payout_delta
    stake = trade.stake * fr.capacity_ratio
    pnl = payout * stake if win else -stake

    return Outcome(trade.trade_id, True, win, pnl, flipped, sigma, payout)


def settle_path(trades, fr: Friction, seed: int = 42):
    """按给定摩擦条件把整条交易链重结算一次。返回 outcome 列表。"""
    rng = random.Random(seed)
    return [settle(t, fr, rng) for t in trades]


def ladder(trade: Trade) -> list[Friction]:
    """逐层加噪的阶梯：用来定位利润被哪一层吃掉。"""
    return [
        Friction(),
        Friction(strike_noise_bp=0.5),
        Friction(strike_noise_bp=0.5, latency_ms=300.0),
        Friction(strike_noise_bp=0.5, latency_ms=300.0, payout_delta=-0.02),
        Friction(strike_noise_bp=0.5, latency_ms=300.0, payout_delta=-0.02,
                 no_fill_prob=0.08),
    ]


def with_vol(fr: Friction, vol_bp_per_s: float) -> Friction:
    return replace(fr, vol_bp_per_s=vol_bp_per_s)
