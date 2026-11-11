"""训练并持久化线上模型。

与回测用同一套特征和同样的正则强度，避免"回测一个模型、实盘另一个模型"。
"""
from __future__ import annotations

import pickle
from pathlib import Path

import pandas as pd

from datahub.features import FEATURES, make_dataset
from datahub.vision import load_klines

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"


def make_model(kind: str = "lr"):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if kind == "lr":
        return make_pipeline(
            StandardScaler(),
            LogisticRegression(C=0.05, max_iter=1000, solver="lbfgs"),
        )
    if kind == "gbm":
        return HistGradientBoostingClassifier(
            max_iter=150, max_depth=3, learning_rate=0.04,
            min_samples_leaf=200, l2_regularization=1.0, random_state=0,
        )
    raise ValueError(kind)


def train(symbol: str, horizon: int = 1, days: int = 0,
          kind: str = "lr", start: str = "2023-11", end: str = "2026-10",
          stride: int = 0):
    """训练并保存模型。

    days=0 时按周期自动取：短周期 60 天，30 分钟级取 240 天（样本更稀疏）。
    stride>0 时按整点降采样，让训练目标与实盘下注节奏一致。
    """
    if days <= 0:
        days = 240 if horizon >= 10 else 60

    bars = load_klines(symbol, start, end, verbose=False)
    ds = make_dataset(bars, horizon=horizon)
    if stride and stride > 1:
        ds = ds[ds["ts"].dt.minute % stride == 0].reset_index(drop=True)

    cutoff = ds["ts"].max() - pd.Timedelta(days=days)
    tr = ds[ds["ts"] >= cutoff]
    if len(tr) < 2000:
        raise RuntimeError(f"训练样本不足：{len(tr)}")

    model = make_model(kind)
    model.fit(tr[FEATURES].to_numpy(), tr["y"].to_numpy().astype(int))

    MODEL_DIR.mkdir(exist_ok=True)
    path = MODEL_DIR / f"{symbol}_h{horizon}_{kind}.pkl"
    meta = dict(symbol=symbol, horizon=horizon, kind=kind,
                trained_until=str(ds["ts"].max()), n_train=len(tr),
                days=days, stride=stride, features=FEATURES)
    with open(path, "wb") as f:
        pickle.dump({"model": model, "meta": meta}, f)
    print(f" 模型已保存 {path.name}  训练 {len(tr):,} 条  截止 {ds['ts'].max():%Y-%m-%d %H:%M} UTC")
    return path, meta


def load(symbol: str, horizon: int = 1, kind: str = "lr"):
    path = MODEL_DIR / f"{symbol}_h{horizon}_{kind}.pkl"
    if not path.exists():
        raise FileNotFoundError(f"模型不存在，先跑 train()：{path}")
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["model"], d["meta"]


if __name__ == "__main__":
    import sys
    sym = sys.argv[1] if len(sys.argv) > 1 else "BTCUSDT"
    h = int(sys.argv[2]) if len(sys.argv) > 2 else 1
    kind = sys.argv[3] if len(sys.argv) > 3 else "gbm"   # 与回测保持一致
    stride = h if h >= 10 else 0     # 长周期按同样节奏取样，与实盘一致
    train(sym, h, kind=kind, stride=stride)
