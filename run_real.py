"""真实数据回测入口。

跑法：
    python run_real.py                      # BTCUSDT, 1 分钟
    python run_real.py --symbol ETHUSDT --horizon 3
    python run_real.py --model gbm --horizon 5
    python run_real.py --compare            # 1/3/5 分钟全跑一遍

产出：
    out/oos_<symbol>_h<k>.csv   样本外预测（可直接喂给 friction_lab 做摩擦压力测试）
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import pandas as pd

from backtest.stats import binom_p_value
from backtest.walkforward import decile_table, summarize, walk_forward
from datahub.features import FEATURES, breakeven_winrate, make_dataset
from datahub.vision import load_klines

PAYOUT = 0.80
START, END = "2023-11", "2026-10"


def make_model(kind: str):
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
    raise ValueError(f"未知模型 {kind}")


def fmt_pct(x, nd=2):
    return "  n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x*100:.{nd}f}%"


def run(symbol: str, horizon: int, model_kind: str, quiet: bool = False,
        stride: int = 0, train_days: int = 45, test_days: int = 7) -> dict:
    print(f"\n{'='*76}")
    print(f" {symbol}  1m K线  →  未来 {horizon} 分钟方向")
    print(f" 赔付 {PAYOUT}   保本胜率 {breakeven_winrate(PAYOUT)*100:.2f}%"
          f"   模型 {model_kind.upper()}")
    print(f"{'='*76}")

    bars = load_klines(symbol, START, END)
    ds = make_dataset(bars, horizon=horizon)

    # 长周期必须降采样：30 分钟标签如果每分钟取一个样本，相邻样本会共享
    # 29/30 的价格路径，等于同一件事数了 30 遍，置信区间会被严重高估。
    # 按整点半点对齐，保证样本互不重叠。
    if stride and stride > 1:
        n_before = len(ds)
        ds = ds[ds["ts"].dt.minute % stride == 0].reset_index(drop=True)
        print(f" 降采样 stride={stride}min（不重叠取样）{n_before:,} → {len(ds):,} 条")

    fs = ds.attrs.get("flat_share", 0.0)
    print(f" 样本 {len(ds):,} 条  {ds['ts'].min():%Y-%m-%d} → {ds['ts'].max():%Y-%m-%d}"
          f"   特征 {len(FEATURES)} 个")
    print(f" 已剔除平局 {fs*100:.2f}%（期末价格与期初完全相同，按平台规则通常退款，"
          f"不能算进胜负）")
    print(f" 全样本上涨占比（基线胜率）{ds['y'].mean()*100:.2f}%")

    print(f"\n[1] 滚动样本外验证（训练 {train_days} 天 / 测试 {test_days} 天）")
    pred = walk_forward(
        ds, FEATURES, lambda: make_model(model_kind),
        train_days=train_days, test_days=test_days, verbose=not quiet,
    )

    auc = (pred.p, pred.y)
    from backtest.walkforward import _auc
    oos_auc = _auc(pred.y.astype(int), pred.p)
    fold_aucs = np.array([f.auc for f in pred.folds])
    print(f"\n 合并样本外 AUC = {oos_auc:.4f}   "
          f"（各窗口 {np.nanmin(fold_aucs):.3f} ~ {np.nanmax(fold_aucs):.3f}，"
          f"均值 {np.nanmean(fold_aucs):.4f}）")
    print(f" AUC=0.5 表示完全没有预测力；上界参考：AUC 0.55 已属很强的短周期信号")

    print(f"\n[2] 按预测概率分十桶（单调性检验：模型是否真在排序）")
    dec = decile_table(pred, 10)
    print(f" {'桶':>3} {'样本':>9} {'预测p均值':>10} {'实际胜率':>9} {'未来涨跌均值bp':>14}")
    for _, r in dec.iterrows():
        bar = "█" * int(max(0, (r['win'] - 0.45)) * 200)
        print(f" {int(r['bucket'])+1:>3} {int(r['n']):>9,} {r['p_mean']:>10.4f} "
              f"{r['win']*100:>8.2f}% {r['fwd_bp_mean']:>13.3f}  {bar}")

    print(f"\n[3] 阈值策略（只在 p ≥ 阈值时下注，本金 1 单位）")
    tab = summarize(pred, PAYOUT)
    print(f" {'阈值':>4} {'笔数':>8} {'占比':>6} {'胜率':>7} {'95%CI':>15} "
          f"{'EV/笔':>8} {'总盈亏':>9} {'t值':>7} {'日均笔':>7}")
    total_n = len(pred.y)
    for _, r in tab.iterrows():
        if r['n'] == 0:
            print(f" {r['threshold']:.2f} {0:>8} {'—':>6}")
            continue
        ci = f"[{r['ci_lo']*100:.1f}, {r['ci_hi']*100:.1f}]"
        flag = "★" if r['ci_lo'] > breakeven_winrate(PAYOUT) else " "
        print(f" {r['threshold']:.2f} {int(r['n']):>8,} {r['n']/total_n*100:>5.1f}% "
              f"{r['win']*100:>6.2f}% {ci:>15} {r['ev_per_bet']*100:>7.2f}% "
              f"{r['total_pnl']:>9.1f} {r['tstat']:>7.2f} {r['per_day']:>7.1f} {flag}")
    print(f"  ★ = 95% 置信下界已高于保本线 {breakeven_winrate(PAYOUT)*100:.2f}%")

    # 最优阈值单独做二项检验
    best = tab.dropna(subset=["win"]).sort_values("win", ascending=False).head(1)
    if len(best):
        b = best.iloc[0]
        pv = binom_p_value(int(b['n'] * b['win']), int(b['n']), breakeven_winrate(PAYOUT))
        print(f"\n 最高胜率档（p≥{b['threshold']:.2f}）：{b['win']*100:.2f}%  "
              f"对保本线的单侧检验 p = {pv:.4f}")
        if pv > 0.05:
            print(" → 无法否定『只是运气』这一解释。注意：这是 6 个阈值里挑最好的，"
                  "没做多重比较校正，真实 p 值还要更大。")
        else:
            print(" → 该档位胜率显著高于保本线。仍需扣除摩擦后的净收益验证。")

    out = pd.DataFrame({"ts": pred.ts.values, "p": pred.p, "y": pred.y,
                        "fwd_bp": pred.fwd_bp})
    path = f"out/oos_{symbol}_h{horizon}_{model_kind}.csv"
    import os
    os.makedirs("out", exist_ok=True)
    out.to_csv(path, index=False)
    print(f"\n 样本外预测已存 {path}（{len(out):,} 行）")

    return dict(symbol=symbol, horizon=horizon, model=model_kind,
                auc=oos_auc, n=len(out), base_win=float(pred.y.mean()),
                best_win=float(best.iloc[0]['win']) if len(best) else float('nan'),
                best_thr=float(best.iloc[0]['threshold']) if len(best) else float('nan'),
                best_n=int(best.iloc[0]['n']) if len(best) else 0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--model", default="lr", choices=["lr", "gbm"])
    ap.add_argument("--compare", action="store_true", help="1/3/5 分钟全跑")
    ap.add_argument("--stride", type=int, default=0,
                    help="按整点对齐降采样到每 N 分钟一个样本（长周期必用，0=不降采样）")
    ap.add_argument("--train-days", type=int, default=45)
    ap.add_argument("--test-days", type=int, default=7)
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()

    if a.compare:
        rows = []
        for h in (1, 3, 5):
            rows.append(run(a.symbol, h, a.model, quiet=True))
        print(f"\n{'='*76}\n 汇总\n{'='*76}")
        print(f" {'周期':>4} {'样本外AUC':>10} {'基线胜率':>9} {'最优档胜率':>10} "
              f"{'阈值':>5} {'该档笔数':>9}")
        for r in rows:
            print(f" {r['horizon']:>4}min {r['auc']:>10.4f} {r['base_win']*100:>8.2f}% "
                  f"{r['best_win']*100:>9.2f}% {r['best_thr']:>5.2f} {r['best_n']:>9,}")
        print(f" 保本线 {breakeven_winrate(PAYOUT)*100:.2f}%（赔付 {PAYOUT}）")
    else:
        stride = a.stride if a.stride else (a.horizon if a.horizon >= 10 else 0)
        run(a.symbol, a.horizon, a.model, quiet=a.quiet, stride=stride,
            train_days=a.train_days, test_days=a.test_days)


if __name__ == "__main__":
    main()
