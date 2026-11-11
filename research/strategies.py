"""策略族：一组参数化的简单规则。

目的不是找到能赚钱的规则，而是造出一个足够大的"搜索空间"，
用来演示多重检验问题——搜得越多，最好的那个越好看。
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    lookback: int
    threshold_bp: float
    mode: str            # "mom" 顺势 / "rev" 反转

    @property
    def name(self) -> str:
        return f"L{self.lookback}_thr{self.threshold_bp:g}_{self.mode}"

    def side(self, prices, i):
        """返回 'up' / 'down' / None（不交易）。"""
        if i < self.lookback or i >= len(prices):
            return None
        base = prices[i - self.lookback]
        if base <= 0:
            return None
        r = (prices[i] - base) / base * 1e4
        if abs(r) <= self.threshold_bp:
            return None
        up = r > 0
        if self.mode == "rev":
            up = not up
        return "up" if up else "down"


def family() -> list[Rule]:
    out = []
    for lb in (5, 15, 30, 60, 120):
        for thr in (0.0, 5.0, 10.0, 20.0):
            for mode in ("mom", "rev"):
                out.append(Rule(lb, thr, mode))
    return out


def evaluate(prices, rule: Rule, entries, horizon: int):
    """在给定入场上评估一个规则，返回 (wins, n)。"""
    wins = 0
    n = 0
    limit = len(prices) - horizon
    for i in entries:
        if i >= limit:
            continue
        side = rule.side(prices, i)
        if side is None:
            continue
        fwd = prices[i + horizon] - prices[i]
        if fwd == 0.0:
            continue
        n += 1
        if (fwd > 0) == (side == "up"):
            wins += 1
    return wins, n
