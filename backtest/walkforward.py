"""按时间滚动的样本外验证（walk-forward）。

设计原则：
  1. 训练集和测试集按时间严格分离，绝不随机切分（随机切分会泄漏未来信息，
     是"回测出 60% 胜率"最常见的真实原因）
  2. 每个测试窗口之间不重叠
  3. 所有指标只在拼起来的样本外预测上计算，训练集表现一律不报

为什么不用 sklearn 的 TimeSeriesSplit：
  它按行数切，而行情数据的行密度不一致（停盘、缺失月份），
  按自然日切更贴近真实交易节奏。
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd


@dataclass
class Fold:
    t0: pd.Timestamp
    t1: pd.Timestamp
    n_train: int
    n_test: int
    auc: float


@dataclass
class Prediction:
    """样本外预测拼接头。"""
    ts: pd.Series
    p: np.ndarray
    y: np.ndarray
    fwd_bp: np.ndarray
    folds: list[Fold] = field(default_factory=list)

    def frame(self) -> pd.DataFrame:
        return pd.DataFrame({
            "ts": self.ts.values, "p": self.p, "y": self.y, "fwd_bp": self.fwd_bp,
        })


def walk_forward(
    df: pd.DataFrame,
    features: list[str],
    model_factory,
    train_days: int = 45,
    test_days: int = 7,
    start: str | None = None,
    end: str | None = None,
    verbose: bool = True,
) -> Prediction:
    """滚动训练/测试，返回样本外预测。

    model_factory: 无参可调用，返回一个实现了 fit / predict_proba 的对象。
    """
    d = df.sort_values("ts").reset_index(drop=True)
    d["ts"] = pd.to_datetime(d["ts"], utc=True)
    day = d["ts"].dt.floor("D")

    lo = pd.Timestamp(start, tz="UTC") if start else d["ts"].min()
    hi = pd.Timestamp(end, tz="UTC") if end else d["ts"].max()

    ts_all, p_all, y_all, f_all, folds = [], [], [], [], []

    test_start = lo + pd.Timedelta(days=train_days)
    while test_start <= hi:
        test_end = test_start + pd.Timedelta(days=test_days)
        tr = d[(d["ts"] >= test_start - pd.Timedelta(days=train_days)) & (d["ts"] < test_start)]
        te = d[(d["ts"] >= test_start) & (d["ts"] < test_end)]
        if len(tr) < 2000 or len(te) < 100:
            test_start = test_end
            continue

        model = model_factory()
        model.fit(tr[features].to_numpy(), tr["y"].to_numpy().astype(int))
        proba = model.predict_proba(te[features].to_numpy())[:, 1]

        auc = _auc(te["y"].to_numpy().astype(int), proba)
        folds.append(Fold(test_start, test_end, len(tr), len(te), auc))
        if verbose:
            print(f"  fold {test_start:%Y-%m-%d} → {test_end:%Y-%m-%d}  "
                  f"train {len(tr):>6,}  test {len(te):>5,}  AUC {auc:.4f}")

        ts_all.append(te["ts"].reset_index(drop=True))
        p_all.append(proba)
        y_all.append(te["y"].to_numpy())
        f_all.append(te["fwd_bp"].to_numpy())
        test_start = test_end

    if not p_all:
        raise RuntimeError("没有产生任何有效 fold，检查时间范围与样本量")

    return Prediction(
        ts=pd.concat(ts_all, ignore_index=True),
        p=np.concatenate(p_all),
        y=np.concatenate(y_all),
        fwd_bp=np.concatenate(f_all),
        folds=folds,
    )


def _auc(y: np.ndarray, p: np.ndarray) -> float:
    """秩基础 AUC，用平均秩处理并列（无第三方依赖）。"""
    from scipy.stats import rankdata  # noqa: F401  (sklearn 依赖已带 scipy)
    r = rankdata(p)
    n1 = y.sum()
    n0 = len(y) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def summarize(pred: Prediction, payout_b: float = 0.80,
              thresholds: tuple[float, ...] = (0.50, 0.52, 0.54, 0.56, 0.58, 0.60)) -> pd.DataFrame:
    """按概率阈值扫描策略表现。只统计 p >= 阈值的下注。"""
    from .stats import wilson_ci

    breakeven = 1.0 / (1.0 + payout_b)
    rows = []
    for q in thresholds:
        m = pred.p >= q
        n = int(m.sum())
        if n == 0:
            rows.append(dict(threshold=q, n=0, win=None, ci_lo=None, ci_hi=None,
                             ev_per_bet=None, total_pnl=None, tstat=None, per_day=None))
            continue
        wins = int(pred.y[m].sum())
        wr = wins / n
        lo, hi = wilson_ci(wins, n)
        ev = wr * (1.0 + payout_b) - 1.0
        # 每笔盈亏（本金=1）：赢 +b，输 -1
        pnl = pred.y[m] * payout_b - (1.0 - pred.y[m])
        total = float(pnl.sum())
        sd = float(pnl.std(ddof=1)) if n > 1 else float("nan")
        t = float(pnl.mean() / (sd / np.sqrt(n))) if n > 1 and sd > 0 else float("nan")
        span_days = max((pred.ts.max() - pred.ts.min()).days, 1)
        rows.append(dict(
            threshold=q, n=n, win=wr, ci_lo=lo, ci_hi=hi,
            ev_per_bet=ev, total_pnl=total, tstat=t, per_day=n / span_days,
        ))

    out = pd.DataFrame(rows)
    out.attrs["breakeven"] = breakeven
    out.attrs["auc"] = _auc(pred.y.astype(int), pred.p)
    out.attrs["n_oos"] = len(pred.y)
    out.attrs["base_win"] = float(pred.y.mean())
    return out


def decile_table(pred: Prediction, bins: int = 10) -> pd.DataFrame:
    """按预测概率分位分桶，看单调性。单调 = 模型真的在排序，不单调 = 噪声。"""
    f = pred.frame()
    f["bucket"] = pd.qcut(f["p"], bins, labels=False, duplicates="drop")
    g = f.groupby("bucket").agg(
        n=("y", "size"), p_mean=("p", "mean"), win=("y", "mean"),
        fwd_bp_mean=("fwd_bp", "mean"),
    ).reset_index()
    return g
