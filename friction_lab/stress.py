"""压力测试：扫描摩擦参数网格，输出胜率与收益的衰减表。"""

from dataclasses import dataclass, asdict
import statistics

from .settle import Friction, Trade, settle_path


@dataclass
class Summary:
    label: str
    sigma_bp: float
    latency_ms: float
    payout_b: float
    filled: int
    wins: int
    win_rate: float
    total_pnl: float
    ev_per_trade: float
    flip_rate: float
    max_drawdown: float

    def as_dict(self):
        return asdict(self)

    @property
    def win_pct(self) -> float:
        return self.win_rate * 100.0


def _max_drawdown(pnls) -> float:
    equity = 0.0
    peak = 0.0
    worst = 0.0
    for x in pnls:
        equity += x
        peak = max(peak, equity)
        worst = max(worst, peak - equity)
    return worst


def summarize(trades, fr: Friction, label: str = "", seed: int = 42) -> Summary:
    outs = settle_path(trades, fr, seed=seed)
    filled = [o for o in outs if o.filled]
    wins = sum(1 for o in filled if o.win)
    pnls = [o.pnl for o in filled]
    n = len(filled)
    payout = (filled[0].payout_used if filled else fr.payout_delta + 0.0)
    flips = sum(1 for o in filled if o.flipped)
    return Summary(
        label=label,
        sigma_bp=fr.effective_sigma(),
        latency_ms=fr.latency_ms,
        payout_b=payout,
        filled=n,
        wins=wins,
        win_rate=(wins / n) if n else 0.0,
        total_pnl=sum(pnls),
        ev_per_trade=(sum(pnls) / n) if n else 0.0,
        flip_rate=(flips / n) if n else 0.0,
        max_drawdown=_max_drawdown(pnls),
    )


def scan_sigma(trades, sigmas, payout_delta: float = 0.0, latency_ms: float = 0.0,
               vol_bp_per_s: float = 8.0, seed: int = 42):
    """固定其它条件，只扫 strike 噪声。这是最该先看的一条曲线。"""
    rows = []
    for s in sigmas:
        fr = Friction(strike_noise_bp=s, latency_ms=latency_ms,
                      vol_bp_per_s=vol_bp_per_s, payout_delta=payout_delta)
        rows.append(summarize(trades, fr, label=f"sigma={s:.2f}bp", seed=seed))
    return rows


def scan_latency(trades, latencies_ms, strike_noise_bp: float = 0.5,
                 vol_bp_per_s: float = 8.0, payout_delta: float = 0.0,
                 seed: int = 42):
    rows = []
    for ms in latencies_ms:
        fr = Friction(strike_noise_bp=strike_noise_bp, latency_ms=ms,
                      vol_bp_per_s=vol_bp_per_s, payout_delta=payout_delta)
        rows.append(summarize(trades, fr, label=f"lat={ms:.0f}ms", seed=seed))
    return rows


def scan_payout(trades, payouts, strike_noise_bp: float = 0.5,
                latency_ms: float = 300.0, vol_bp_per_s: float = 8.0,
                seed: int = 42):
    """扫描赔付倍数，把"平台悄悄降赔"变成一条敏感度曲线。"""
    rows = []
    for b in payouts:
        nominal = trades[0].payout_b if trades else 0.8
        fr = Friction(strike_noise_bp=strike_noise_bp, latency_ms=latency_ms,
                      vol_bp_per_s=vol_bp_per_s, payout_delta=b - nominal)
        rows.append(summarize(trades, fr, label=f"payout={b:.2f}", seed=seed))
    return rows


def bootstrapped_pnl(trades, fr: Friction, rounds: int = 500, seed: int = 7):
    """对交易序列做 bootstrap，给出总盈亏的分布区间，避免被单一路径误导。"""
    import random
    rng = random.Random(seed)
    totals = []
    n = len(trades)
    for _ in range(rounds):
        sample = [trades[rng.randrange(n)] for _ in range(n)]
        outs = settle_path(sample, fr, seed=rng.randrange(10 ** 6))
        totals.append(sum(o.pnl for o in outs if o.filled))
    totals.sort()
    return {
        "p05": totals[int(0.05 * rounds)],
        "p50": totals[int(0.50 * rounds)],
        "p95": totals[int(0.95 * rounds)],
        "mean": statistics.fmean(totals),
    }
