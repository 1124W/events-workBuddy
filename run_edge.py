"""方向性分析：在样本外预测上检验"做涨"与"做跌"是否对称。

背景：十桶表显示两端并不对称——低概率桶（预测跌）的偏离幅度远大于
高概率桶（预测涨）。这可能意味着下跌方向的可预测性更强，也可能只是
波动率聚集造成的假象。本脚本做四件事来分辨：

  1. 双向阈值扫描，各自报 95% 置信区间
  2. 按自然年 / 按季度看稳定性（跨期不稳定 = 不可用）
  3. 按天取最极端的 k 个信号，模拟真实执行时的选择性下注
  4. 施加摩擦（拒单、延迟翻转），看还剩多少

用法：
    python run_edge.py out/oos_BTCUSDT_h1_lr.csv
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd

from backtest.stats import binom_p_value, wilson_ci

PAYOUT = 0.80
BREAKEVEN = 1 / (1 + PAYOUT)


def load(path: str) -> pd.DataFrame:
    f = pd.read_csv(path)
    f["ts"] = pd.to_datetime(f["ts"], utc=True)

    # 剔除平局。不剔除的话，`1 - y` 会把"价格没动"算成做跌胜利，
    # 在低波动时段凭空多出几个百分点胜率（实测可虚增 7.79pp）。
    n0 = len(f)
    f = f[f["fwd_bp"] != 0].reset_index(drop=True)
    dropped = n0 - len(f)

    f["side"] = np.where(f["p"] >= 0.5, "up", "down")
    # 平局已剔除，此时 1-y 恰好是严格"跌"的概率
    f["win"] = np.where(f["side"] == "up", f["y"], 1 - f["y"])
    f["conf"] = (f["p"] - 0.5).abs()          # 置信度
    f["day"] = f["ts"].dt.floor("D")
    f["year"] = f["ts"].dt.year
    f["quarter"] = f["ts"].dt.to_period("Q").astype(str)
    f.attrs["dropped_flat"] = dropped
    return f


def ev(win_rate: float) -> float:
    return win_rate * (1 + PAYOUT) - 1


def scan(f: pd.DataFrame, margins=(0.00, 0.02, 0.04, 0.06, 0.08, 0.10)) -> pd.DataFrame:
    rows = []
    for m in margins:
        sub = f[f["conf"] >= m]
        for side in ("up", "down", "both"):
            s = sub if side == "both" else sub[sub["side"] == side]
            n = len(s)
            if n < 100:
                continue
            w = int(s["win"].sum())
            wr = w / n
            lo, hi = wilson_ci(w, n)
            pv = binom_p_value(w, n, BREAKEVEN)
            sd = s["win"].std(ddof=1)
            t = (wr - BREAKEVEN) / (sd / np.sqrt(n)) if sd > 0 else float("nan")
            rows.append(dict(margin=m, side=side, n=n, win=wr, ci_lo=lo, ci_hi=hi,
                             ev=ev(wr), p=pv, t=t, per_day=n / f["day"].nunique()))
    return pd.DataFrame(rows)


def topk(f: pd.DataFrame, ks=(3, 5, 10, 20, 50)) -> pd.DataFrame:
    """每天只取置信度最高的 k 个信号，模拟真实执行的选择性。"""
    rows = []
    for k in ks:
        g = f.sort_values("conf", ascending=False).groupby("day").head(k)
        n = len(g)
        w = int(g["win"].sum())
        wr = w / n
        lo, hi = wilson_ci(w, n)
        rows.append(dict(k=k, n=n, days=g["day"].nunique(), win=wr,
                         ci_lo=lo, ci_hi=hi, ev=ev(wr),
                         p=binom_p_value(w, n, BREAKEVEN)))
    return pd.DataFrame(rows)


def stability(f: pd.DataFrame, margin: float) -> pd.DataFrame:
    sub = f[f["conf"] >= margin]
    g = sub.groupby("quarter").agg(n=("win", "size"), win=("win", "mean")).reset_index()
    g["ev"] = g["win"].apply(ev)
    lo = []
    for _, r in g.iterrows():
        w = int(round(r["win"] * r["n"]))
        lo.append(wilson_ci(w, int(r["n"]))[0])
    g["ci_lo"] = lo
    return g


def apply_friction(wr: float, no_fill: float, flip_rate: float) -> float:
    """摩擦后的有效胜率。

    no_fill  : 未成交比例（未成交 = 0 收益，不参与输赢，等价于摊薄）
    flip_rate: 结算价与下注时看到的价不同导致结果翻转的比例
    翻转对做涨和做跌各一半，净效果是向 0.5 回归。
    """
    effective = wr * (1 - flip_rate) + (1 - wr) * flip_rate
    return effective * (1 - no_fill)


def main(path: str):
    f = load(path)
    print(f"样本外 {len(f):,} 条   区间 {f['ts'].min():%Y-%m-%d} → {f['ts'].max():%Y-%m-%d}"
          f"   共 {f['day'].nunique()} 天")
    print(f"已剔除平局 {f.attrs.get('dropped_flat', 0):,} 条"
          f"（否则『价格没动』会被算成做跌胜利）")
    print(f"赔付 {PAYOUT}   保本胜率 {BREAKEVEN*100:.2f}%\n")

    print("=" * 84)
    print("[1] 双向阈值扫描（conf = |p-0.5|）")
    print("=" * 84)
    tab = scan(f, margins=(0.00, 0.02, 0.04, 0.05, 0.06, 0.07, 0.08, 0.10, 0.12))
    print(f" {'阈值':>5} {'方向':>5} {'笔数':>8} {'胜率':>7} {'95%CI':>16} "
          f"{'EV/笔':>8} {'对保本p值':>9} {'t值':>7} {'日均':>6}")
    for _, r in tab.iterrows():
        ci = f"[{r['ci_lo']*100:.1f}, {r['ci_hi']*100:.1f}]"
        mark = " ◀" if r["ci_lo"] > BREAKEVEN else ""
        print(f" {r['margin']:>5.2f} {r['side']:>5} {int(r['n']):>8,} "
              f"{r['win']*100:>6.2f}% {ci:>16} {r['ev']*100:>7.2f}% "
              f"{r['p']:>9.4f} {r['t']:>7.2f} {r['per_day']:>6.1f}{mark}")
    print(" ◀ = 95% 置信下界高于保本线")

    print("\n" + "=" * 84)
    print("[2] 每天只取最极端的 k 个信号（模拟真实执行的选择性）")
    print("=" * 84)
    tk = topk(f, ks=(3, 5, 10, 20, 50, 100))
    print(f" {'每日k':>5} {'笔数':>8} {'覆盖天数':>8} {'胜率':>7} {'95%CI':>16} "
          f"{'EV/笔':>8} {'对保本p值':>9}")
    for _, r in tk.iterrows():
        ci = f"[{r['ci_lo']*100:.1f}, {r['ci_hi']*100:.1f}]"
        mark = " ◀" if r["ci_lo"] > BREAKEVEN else ""
        print(f" {int(r['k']):>5} {int(r['n']):>8,} {r['days']:>8,} "
              f"{r['win']*100:>6.2f}% {ci:>16} {r['ev']*100:>7.2f}% "
              f"{r['p']:>9.4f}{mark}")

    # 取最有希望的那一档做稳定性检验
    cand = tab[(tab["side"] != "both") & (tab["n"] >= 500)].sort_values("win", ascending=False)
    if len(cand) == 0:
        print("\n无足够样本的候选档位")
        return
    best = cand.iloc[0]
    margin = best["margin"]
    print("\n" + "=" * 84)
    print(f"[3] 稳定性：取胜率最高档（conf≥{margin:.2f}, {best['side']}），按季度拆开")
    print("=" * 84)
    st = stability(f[f["side"] == best["side"]], margin)
    print(f" {'季度':>8} {'笔数':>8} {'胜率':>7} {'EV/笔':>8} {'CI下界':>7} {'过保本':>6}")
    for _, r in st.iterrows():
        ok = "是" if r["ci_lo"] > BREAKEVEN else "否"
        print(f" {r['quarter']:>8} {int(r['n']):>8,} {r['win']*100:>6.2f}% "
              f"{r['ev']*100:>7.2f}% {r['ci_lo']*100:>6.2f}% {ok:>6}")
    pos = (st["ci_lo"] > BREAKEVEN).sum()
    print(f" → {pos}/{len(st)} 个季度置信下界高于保本线")

    print("\n" + "=" * 84)
    print("[4] 施加摩擦后的有效胜率")
    print("=" * 84)
    base = best["win"]
    print(f" {'情形':>28} {'有效胜率':>9} {'EV/笔':>8} {'是否仍有正期望':>12}")
    for label, nf, fl in [
        ("无摩擦", 0.0, 0.0),
        ("拒单 5%", 0.05, 0.0),
        ("结算价翻转 1%", 0.0, 0.01),
        ("拒单 5% + 翻转 1%", 0.05, 0.01),
        ("拒单 10% + 翻转 2%", 0.10, 0.02),
        ("拒单 20% + 翻转 3%", 0.20, 0.03),
    ]:
        eff = apply_friction(base, nf, fl)
        e = ev(eff)
        print(f" {label:>28} {eff*100:>8.2f}% {e*100:>7.2f}% {'是' if e > 0 else '否':>12}")

    print("\n 注意多重比较：本次共检验了约 "
          f"{len(tab)} 个阈值档位。若要求族错误率 5%，单个检验的 p 需 < "
          f"{0.05/len(tab):.4f} 才算显著。")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "out/oos_BTCUSDT_h1_lr.csv")
