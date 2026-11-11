"""胜率天花板实验：58–60% 到底能不能被"找到"，以及找到之后能不能活下来。

问题拆成两半，必须分开回答：
  Q1 能不能在历史上搜出一条 58–60% 的规则？  —— 几乎总能，且毫无意义
  Q2 这条规则在没见过的未来还成立吗？        —— 这才是"稳定"的定义

协议（先搜后验，冻结参数）：
  1. 用 walk-forward 产生整段样本外预测（训练/测试按自然日滚动，绝不重叠）
  2. 把时间切成 A（前半段）/ B（后半段）
  3. 只在 A 上搜索规则空间（条件组合 × 置信门槛 × 方向），按胜率取最优
  4. 参数冻结，直接套到 B 上，比较 A 与 B 的胜率
  5. 用置换检验给出"纯噪声下最优规则能到多少"的基线

第 5 步是关键：如果噪声下 1500 条规则的最优也能到 60%，那么"A 段搜出 60%"
这条信息量为零。搜索空间越大，这个基线抬得越高。
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from datahub.features import FEATURES as BASE_FEATURES, build_features, breakeven_winrate
from datahub.vision import load_klines
from backtest.walkforward import walk_forward, decile_table

BP = 1e4


# ------------------------------------------------------------------ 数据
def build_ext(bars: pd.DataFrame, horizon: int, stride: int) -> pd.DataFrame:
    """在基础特征上扩充，再按 stride 做不重叠降采样。

    新增特征都只用 <= t 的信息：
      - 更长周期的动量与波动（120/240/480 分钟）
      - 距区间高/低点的距离（突破/回归的先验位置）
      - 连续同向根数（短期趋势强度）
      - 星期效应
    """
    df = build_features(bars, horizon)
    logp = np.log(df["close"])

    for w in (120, 240, 480):
        df[f"ret_{w}"] = logp.diff(w) * BP

    df["rv_240"] = df["ret_1"].rolling(240).std()
    df["rv_ratio_long"] = df["rv_60"] / df["rv_240"].replace(0, np.nan)

    hi = df["high"].rolling(120).max()
    lo = df["low"].rolling(120).min()
    df["dist_hi"] = (df["close"] / hi - 1) * BP      # 距 120 根高点，负数
    df["dist_lo"] = (df["close"] / lo - 1) * BP      # 距 120 根低点，正数

    up = (df["ret_1"] > 0).astype(int)
    run = up.groupby((up != up.shift()).cumsum()).cumcount() + 1
    df["streak"] = run * np.where(up == 1, 1, -1)

    dow = df["ts"].dt.dayofweek
    df["dow_sin"] = np.sin(2 * np.pi * dow / 7)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7)

    feats = BASE_FEATURES + ["ret_120", "ret_240", "ret_480", "rv_240",
                             "rv_ratio_long", "dist_hi", "dist_lo", "streak",
                             "dow_sin", "dow_cos"]

    df = df.dropna(subset=feats + ["y", "fwd_bp"]).reset_index(drop=True)
    flat = float((df["fwd_bp"] == 0).mean())
    df = df[df["fwd_bp"] != 0].reset_index(drop=True)
    df.attrs["flat_share"] = flat

    if stride > 1:
        df = df[df["ts"].dt.minute % stride == 0].reset_index(drop=True)

    df.attrs["features"] = feats
    df.attrs["flat_share"] = flat
    return df


def _z(s: pd.Series, win: int) -> pd.Series:
    """滚动标准化的 z 分数。用滚动窗口而非全样本，避免用到未来分布。"""
    mu = s.rolling(win, min_periods=max(win // 4, 20)).mean()
    sd = s.rolling(win, min_periods=max(win // 4, 20)).std()
    return (s - mu) / sd.replace(0, np.nan)


def build_conditions(df: pd.DataFrame, horizon: int) -> dict[str, np.ndarray]:
    """规则空间的基本单元：一组含义明确、只用当期可观测信息的布尔条件。

    全部基于滚动 z 分数，阈值固定，不随样本变化，因此不存在前视。
    """
    win = max(int(30 * 24 * 60 / max(horizon, 1) / 24), 240)  # 约 30 天
    win = int(30 * 24 * 60 / horizon) if horizon >= 1 else win
    win = max(win, 200)

    z = lambda col: _z(df[col], win)

    hour = df["ts"].dt.hour
    conds = {
        "波动高": (z("rv_60") > 0.7),
        "波动低": (z("rv_60") < -0.7),
        "长趋势上": (z("ret_60") > 0.5),
        "长趋势下": (z("ret_60") < -0.5),
        "短动量上": (z("ret_5") > 0.5),
        "短动量下": (z("ret_5") < -0.5),
        "主动买占优": (z("imb_ma15") > 0.5),
        "主动卖占优": (z("imb_ma15") < -0.5),
        "放量": (z("vol_z60") > 1.0),
        "缩量": (z("vol_z60") < -0.5),
        "逼近前高": (z("dist_hi") > 0.5),
        "逼近前低": (z("dist_lo") < -0.5),
        "波动收敛": (z("rv_ratio") < -0.7),
        "波动扩张": (z("rv_ratio") > 0.7),
        "大单活跃": (z("ticket_z60") > 0.7),
        "冲击偏高": (z("amihud_z60") > 0.7),
        "连涨": (df["streak"] >= 3),
        "连跌": (df["streak"] <= -3),
        "亚盘": (hour.between(0, 7)),
        "欧盘": (hour.between(8, 15)),
        "美盘": (hour.between(16, 23)),
        "周末": (df["ts"].dt.dayofweek >= 5),
        "大幅已动": (z("ret_5").abs() > 1.0),
    }
    return {k: np.asarray(v.fillna(False), dtype=bool) for k, v in conds.items()}


# ------------------------------------------------------------------ 规则搜索
MARGINS = (0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12)


def _win_array(oos: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按模型给的方向下注时的输赢（平局样本已剔除，所以只有 0/1）。"""
    p = oos["p"].to_numpy()
    y = oos["y"].to_numpy().astype(int)
    up = p >= 0.5
    conf = np.abs(p - 0.5)
    win = np.where(up, y == 1, y == 0)
    return win, conf, up


def search(oos: pd.DataFrame, conds: dict[str, np.ndarray],
           margins=MARGINS, min_n: int = 200, max_depth: int = 2) -> pd.DataFrame:
    """枚举 条件组合 × 置信门槛，返回每条规则的样本内表现。"""
    win, conf, up = _win_array(oos)
    names = list(conds)
    combos = [(n,) for n in names]
    if max_depth >= 2:
        combos += list(itertools.combinations(names, 2))

    rows = []
    for combo in combos:
        mask = conds[combo[0]]
        for c in combo[1:]:
            mask = mask & conds[c]
        for m in margins:
            sel = mask & (conf >= m)
            n = int(sel.sum())
            if n < min_n:
                continue
            w = int(win[sel].sum())
            rows.append({
                "rule": " + ".join(combo),
                "margin": m,
                "n": n,
                "win": w / n,
                "wins": w,
            })
    return pd.DataFrame(rows)


def wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    ph = w / n
    d = 1 + z * z / n
    c = (ph + z * z / (2 * n)) / d
    h = z * np.sqrt(ph * (1 - ph) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def apply_rule(oos: pd.DataFrame, conds: dict[str, np.ndarray],
               rule: str, margin: float) -> dict:
    win, conf, _ = _win_array(oos)
    mask = np.ones(len(oos), dtype=bool)
    for c in rule.split(" + "):
        mask = mask & conds[c]
    sel = mask & (conf >= margin)
    n = int(sel.sum())
    if n == 0:
        return dict(n=0, win=float("nan"), lo=float("nan"), hi=float("nan"))
    w = int(win[sel].sum())
    lo, hi = wilson(w, n)
    return dict(n=n, win=w / n, lo=lo, hi=hi, wins=w)


def prepare(symbol: str, horizon: int, model_kind: str,
            start: str = "2023-11", end: str = "2026-10"):
    """跑一次 walk-forward，返回带特征的样本外预测 + 条件掩码。"""
    bars = load_klines(symbol, start, end, verbose=False)
    ds = build_ext(bars, horizon, stride=horizon if horizon >= 10 else 0)
    feats = ds.attrs["features"]
    train_days = 180 if horizon >= 10 else 45
    test_days = 30 if horizon >= 10 else 7
    pred = walk_forward(ds, feats, lambda: make_model(model_kind),
                        train_days=train_days, test_days=test_days, verbose=False)
    oos = pd.DataFrame({"ts": pd.to_datetime(pred.ts.values, utc=True),
                        "p": pred.p, "y": pred.y.astype(int)})
    feat_frame = ds[["ts"] + feats].copy()
    feat_frame["ts"] = pd.to_datetime(feat_frame["ts"], utc=True)
    oos = oos.merge(feat_frame, on="ts", how="left")
    conds = build_conditions(oos, horizon)
    from backtest.walkforward import _auc
    auc = _auc(oos["y"].to_numpy().astype(int), oos["p"].to_numpy())
    return oos, conds, auc, ds.attrs.get("flat_share", 0.0)


# ------------------------------------------------------------------ 主实验
def run(symbol: str, horizon: int, model_kind: str, split: str,
        start: str = "2023-11", end: str = "2026-10",
        trials: int = 40, min_n: int = 200, seed: int = 2026):

    payout = 0.80
    be = breakeven_winrate(payout)

    print(f"\n{'='*78}")
    print(f" {symbol}  {horizon} 分钟  模型 {model_kind.upper()}  赔付 {payout}"
          f"  保本胜率 {be*100:.2f}%")
    print(f"{'='*78}")

    bars = load_klines(symbol, start, end, verbose=False)
    ds = build_ext(bars, horizon, stride=horizon if horizon >= 10 else 0)
    feats = ds.attrs["features"]
    print(f" 样本 {len(ds):,} 条  {ds['ts'].min():%Y-%m-%d} → {ds['ts'].max():%Y-%m-%d}"
          f"   特征 {len(feats)} 个  剔除平局 {ds.attrs['flat_share']*100:.2f}%")

    train_days = 180 if horizon >= 10 else 45
    test_days = 30 if horizon >= 10 else 7
    pred = walk_forward(ds, feats, lambda: make_model(model_kind),
                        train_days=train_days, test_days=test_days, verbose=False)

    oos = pd.DataFrame({"ts": pd.to_datetime(pred.ts.values, utc=True),
                        "p": pred.p, "y": pred.y, "fwd_bp": pred.fwd_bp})
    feat_frame = ds[["ts"] + feats].copy()
    feat_frame["ts"] = pd.to_datetime(feat_frame["ts"], utc=True)
    oos = oos.merge(feat_frame, on="ts", how="left")

    from backtest.walkforward import _auc
    auc = _auc(oos["y"].to_numpy().astype(int), oos["p"].to_numpy())
    print(f" 样本外 {len(oos):,} 条   AUC {auc:.4f}   基线胜率 {oos['y'].mean()*100:.2f}%")

    print(f"\n[1] 分位单调性（信号强弱，不代表能覆盖抽水）")
    dec = decile_table(pred, 10)
    for _, r in dec.iterrows():
        bar = "█" * max(int((r["win"] - 0.44) * 300), 0)
        print(f"  桶{int(r['bucket'])+1:<2} n={int(r['n']):>6,}  预测 {r['p_mean']:.3f}"
              f"  实际 {r['win']*100:>6.2f}%  {bar}")

    conds_all = build_conditions(oos, horizon)
    a = oos[oos["ts"] < pd.Timestamp(split, tz="UTC")].reset_index(drop=True)
    b = oos[oos["ts"] >= pd.Timestamp(split, tz="UTC")].reset_index(drop=True)
    ca = {k: v[:len(a)] for k, v in conds_all.items()}
    cb = {k: v[len(a):] for k, v in conds_all.items()}
    print(f"\n A 段 {a['ts'].min():%Y-%m-%d} → {a['ts'].max():%Y-%m-%d}  {len(a):,} 条")
    print(f" B 段 {b['ts'].min():%Y-%m-%d} → {b['ts'].max():%Y-%m-%d}  {len(b):,} 条"
          f"  （完全没参与搜索）")

    # ---- 3. 只在 A 段搜索
    res_a = search(a, ca, min_n=min_n)
    print(f"\n[2] A 段搜索：{len(res_a):,} 条规则达到最小样本 {min_n} 笔")
    if res_a.empty:
        print("  没有规则满足最小样本，放宽 min_n")
        return

    top = res_a.sort_values("win", ascending=False).head(12)
    print("\n[3] A 段胜率最高的 12 条（这就是「能搜到 58–60%」的来源）")
    print(f"   {'规则':<34}{'门槛':>6}{'笔数':>8}{'A胜率':>8}{'B胜率':>8}{'B笔数':>8}{'判定':>8}")
    frozen = []
    for _, r in top.iterrows():
        rb = apply_rule(b, cb, r["rule"], r["margin"])
        verdict = "存活" if rb["win"] >= be else "失效"
        frozen.append((r["rule"], r["margin"], r["n"], r["win"], rb))
        print(f"   {r['rule']:<34}{r['margin']:>6.2f}{int(r['n']):>8,}"
              f"{r['win']*100:>7.2f}%{rb['win']*100:>7.2f}%{rb['n']:>8,}{verdict:>8}")

    # ---- 4. 反向：只在 B 搜，套到 A（对称性检验）
    res_b = search(b, cb, min_n=min_n)
    top_b = res_b.sort_values("win", ascending=False).head(5)
    print(f"\n[4] 反向检验：在 B 段搜出的最优规则，套回 A 段")
    print(f"   {'规则':<34}{'门槛':>6}{'B胜率':>8}{'A胜率':>8}")
    for _, r in top_b.iterrows():
        ra = apply_rule(a, ca, r["rule"], r["margin"])
        print(f"   {r['rule']:<34}{r['margin']:>6.2f}{r['win']*100:>7.2f}%"
              f"{ra['win']*100:>7.2f}%")

    # ---- 5. 置换检验：纯噪声下"最优规则"能到多少
    rng = np.random.default_rng(seed)
    best_null = []
    win_a, conf_a, _ = _win_array(a)
    keys = [(c, m) for c in list(ca) for m in MARGINS]
    combos = [(n,) for n in ca] + list(itertools.combinations(list(ca), 2))
    masks = []
    for combo in combos:
        mk = ca[combo[0]].copy()
        for c in combo[1:]:
            mk = mk & ca[c]
        for m in MARGINS:
            masks.append((mk & (conf_a >= m)))
    for _ in range(trials):
        sh = rng.permutation(win_a)
        best = 0.0
        for sel in masks:
            n = int(sel.sum())
            if n < min_n:
                continue
            wr = sh[sel].mean()
            if wr > best:
                best = wr
        best_null.append(best)
    best_null = np.array(best_null)
    print(f"\n[5] 置换检验（{trials} 次打乱标签，搜索同一 {len(masks):,} 条规则）")
    print(f"   噪声下最优规则胜率：中位数 {np.median(best_null)*100:.2f}%"
          f"   90分位 {np.percentile(best_null,90)*100:.2f}%"
          f"   最高 {best_null.max()*100:.2f}%")

    # ---- 6. 直接统计：A 命中 58–60 的规则里，有多少在 B 还 >=58
    band = res_a[(res_a["win"] >= 0.58) & (res_a["win"] <= 0.60)]
    print(f"\n[6] A 段落入 58–60% 区间的规则：{len(band):,} 条")
    if len(band):
        surv = []
        for _, r in band.iterrows():
            rb = apply_rule(b, cb, r["rule"], r["margin"])
            surv.append(rb["win"])
        surv = np.array(surv)
        ok = np.isfinite(surv)
        print(f"   其中在 B 段仍有 >=58% 的：{int((surv[ok] >= 0.58).sum())} 条"
              f"（{((surv[ok] >= 0.58).mean())*100:.1f}%）")
        print(f"   B 段胜率中位数 {np.nanmedian(surv)*100:.2f}%"
              f"   平均 {np.nanmean(surv)*100:.2f}%")

    print(f"\n{'='*78}")
    print(f" 结论：A 段最优 {res_a['win'].max()*100:.2f}%，"
          f"噪声基线中位数 {np.median(best_null)*100:.2f}%，保本线 {be*100:.2f}%")
    print(f"{'='*78}\n")


def make_model(kind: str):
    if kind == "gbm":
        from sklearn.ensemble import HistGradientBoostingClassifier
        return HistGradientBoostingClassifier(
            max_iter=200, learning_rate=0.06, max_depth=4,
            min_samples_leaf=80, l2_regularization=1.0, random_state=7)
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    return make_pipeline(StandardScaler(),
                         LogisticRegression(C=0.05, max_iter=2000))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--model", default="gbm", choices=["lr", "gbm"])
    ap.add_argument("--split", default="2025-05-01")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--min-n", type=int, default=200)
    a = ap.parse_args()
    run(a.symbol, a.horizon, a.model, a.split, trials=a.trials, min_n=a.min_n)


if __name__ == "__main__":
    main()
