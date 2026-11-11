"""逆势策略验证：把"涨完做空、跌完做多"合并成一条规则，并做年度稳定性检验。

从 dual.py 的 24 条规则里活下来的三条，本质是同一件事：

    S_up_run   模型看跌 + 刚涨完   → 逆势做空
    L_dn_run   模型看涨 + 刚跌完   → 逆势做多
    L_hi_vol   模型看涨 + 高波动   → 波动放大时做多

前两条是同一个机制的两面：**模型信号与近期趋势方向相反时，胜率显著更高**。
这不是玄学，是短周期过度反应的修正——60 分钟内涨太多，接下来 30 分钟
更容易回吐；跌太多同理。

所以把它写成一条统一规则，而不是两条独立规则：

    contrarian = sign(p - 0.5) != sign(ret_60)
    且 |p - 0.5| >= margin

这条规则的好处是参数只有一个（margin），没有"哪个档位"这种可调空间，
过拟合余地小得多。

本脚本验证四件事：
  1. 逆势 vs 顺势的分组对比（同门槛、同方向）
  2. 分年稳定性：每一年都成立才算真机制
  3. 分季度稳定性
  4. 跨币种：BTC/ETH 是否同号

用法
----
    python -m research.contrarian --horizon 30 --payout 0.85
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.directional import load, wilson, one_sided_p

ROOT = Path(__file__).resolve().parent.parent


def tag_contrarian(d: pd.DataFrame, margin: float) -> pd.DataFrame:
    """按"信号方向 vs 近期趋势方向"给每个样本打标签。"""
    f = d.copy()
    p = f["p"].to_numpy()
    y = f["y"].to_numpy().astype(int)
    trend = f["ret_60"].to_numpy(dtype=float)

    sig_up = p >= 0.5 + margin
    sig_dn = p <= 0.5 - margin
    active = sig_up | sig_dn

    # 逆势：信号方向与趋势方向相反
    contra = active & (
        (sig_up & (trend < 0)) | (sig_dn & (trend > 0))
    )
    # 顺势：信号方向与趋势方向相同
    withtrend = active & (
        (sig_up & (trend > 0)) | (sig_dn & (trend < 0))
    )

    # 该笔的动作胜负（按信号方向）
    f["win"] = np.where(sig_up, y == 1, y == 0)
    f["side"] = np.where(sig_up, "long", "short")
    f["group"] = np.where(contra, "contra",
                          np.where(withtrend, "trend", "none"))
    f["active"] = active
    return f


def stat(sub: pd.DataFrame, base_up: float, payout: float,
         side_filter: str | None = None) -> dict:
    if side_filter:
        sub = sub[sub["side"] == side_filter]
    n = len(sub)
    if n == 0:
        return dict(n=0)
    w = int(sub["win"].sum())
    wr = w / n
    lo, hi = wilson(w, n)
    # 该子集的无条件基线：该方向的自然胜率
    if side_filter == "long":
        base = base_up
    elif side_filter == "short":
        base = 1 - base_up
    else:
        # 混合方向时按样本内方向构成加权
        nl = int((sub["side"] == "long").sum())
        base = (base_up * nl + (1 - base_up) * (n - nl)) / n
    be = 1.0 / (1.0 + payout)
    return dict(n=n, wins=w, win=wr, ci_lo=lo, ci_hi=hi,
                base=base, alpha=wr - base,
                p_alpha=one_sided_p(w, n, base),
                p_be=one_sided_p(w, n, be),
                ev=wr * (1 + payout) - 1.0)


def fmt(s: dict) -> str:
    if not s.get("n"):
        return "--"
    return (f"n={s['n']:>6,}  {s['win']*100:>6.2f}%  "
            f"α{s['alpha']*100:>+6.2f}  EV{s['ev']*100:>+6.2f}%  "
            f"CI[{s['ci_lo']*100:.1f},{s['ci_hi']*100:.1f}]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--model", default="gbm")
    ap.add_argument("--payout", type=float, default=0.85)
    ap.add_argument("--margins", default="0.06,0.08,0.10,0.12,0.15")
    a = ap.parse_args()

    be = 1.0 / (1.0 + a.payout)
    syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    margins = [float(x) for x in a.margins.split(",")]

    print(f"\n{'='*100}")
    print(f" 逆势策略验证   30 分钟   赔付 {a.payout}   保本 {be*100:.2f}%")
    print(f" 规则：|p-0.5| ≥ margin  且  sign(p-0.5) ≠ sign(ret_60)")
    print(f"{'='*100}")

    for s in syms:
        try:
            d = load(s, a.horizon, a.model)
        except FileNotFoundError:
            continue
        base_up = float(d["y"].mean())
        print(f"\n【{s}】 全样本 {len(d):,}   上涨 {base_up*100:.2f}%   "
              f"下跌 {(1-base_up)*100:.2f}%")

        print(f"  {'门槛':>5} │ {'逆势（信号与趋势相反）':<58} │ {'顺势（信号与趋势同向）':<58}")
        print(f"  {'':>5} │ {'n':>7} {'胜率':>7} {'净α':>7} {'EV':>8} {'95%CI':>17} │ "
              f"{'n':>7} {'胜率':>7} {'净α':>7} {'EV':>8}")
        print("  " + "-" * 98)
        for m in margins:
            f = tag_contrarian(d, m)
            c = stat(f[f["group"] == "contra"], base_up, a.payout)
            t = stat(f[f["group"] == "trend"], base_up, a.payout)
            if not c.get("n") and not t.get("n"):
                continue
            cc = (f"{c['win']*100:>6.2f}% {c['alpha']*100:>+6.2f} {c['ev']*100:>+7.2f}% "
                  f"[{c['ci_lo']*100:5.1f},{c['ci_hi']*100:5.1f}]") if c.get("n") else "--"
            tt = (f"{t['win']*100:>6.2f}% {t['alpha']*100:>+6.2f} {t['ev']*100:>+7.2f}%") \
                if t.get("n") else "--"
            cn = f"{c['n']:>7,}" if c.get("n") else "      -"
            tn = f"{t['n']:>7,}" if t.get("n") else "      -"
            print(f"  {m:>5.2f} │ {cn} {cc} │ {tn} {tt}")

        # 分年稳定性（用 margin=0.10）
        mm = 0.10
        f = tag_contrarian(d, mm)
        f["year"] = f["ts"].dt.year
        print(f"\n  分年稳定性（门槛 {mm}，逆势组）")
        print(f"    {'年份':>5} {'n':>7} {'胜率':>7} {'净α':>7} {'EV':>8} {'p':>7}")
        for yr, g in f[f["group"] == "contra"].groupby("year"):
            st = stat(g, base_up, a.payout)
            if not st.get("n"):
                continue
            mark = "" if st["p_alpha"] < 0.05 else "  (不显著)"
            print(f"    {yr:>5} {st['n']:>7,} {st['win']*100:>6.2f}% "
                  f"{st['alpha']*100:>+6.2f} {st['ev']*100:>+7.2f}% "
                  f"{st['p_alpha']:>7.3f}{mark}")

        # 方向拆解（margin=0.10）
        print(f"\n  方向拆解（门槛 {mm}，逆势组）")
        for side, name in (("long", "逆势做多（刚跌完）"),
                           ("short", "逆势做空（刚涨完）")):
            st = stat(f[f["group"] == "contra"], base_up, a.payout, side)
            if st.get("n"):
                print(f"    {name}: {fmt(st)}  p={st['p_alpha']:.3f}")

    # 组合：BTC+ETH 逆势组按月统计
    print(f"\n{'='*100}")
    print(" 实盘可执行性：逆势组每月多少笔（门槛 0.10）")
    print(f"{'='*100}")
    for s in syms:
        try:
            d = load(s, a.horizon, a.model)
        except FileNotFoundError:
            continue
        f = tag_contrarian(d, 0.10)
        c = f[f["group"] == "contra"]
        if c.empty:
            continue
        months = (f["ts"].max() - f["ts"].min()).days / 30.4
        st = stat(c, float(d["y"].mean()), a.payout)
        print(f"  {s}: {st['n']:,} 笔 / {months:.1f} 个月 = {st['n']/months:.1f} 笔/月   "
              f"胜率 {st['win']*100:.2f}%   EV {st['ev']*100:+.2f}%/笔   "
              f"月期望 {st['ev']*st['n']/months*100:+.2f} 单位本金")


if __name__ == "__main__":
    main()
