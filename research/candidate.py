"""候选规则的严格验证：把"搜出来的幸存者"当成假设，去没参与过搜索的数据上检验。

上一轮（research/ceiling.py）在 BTC 30 分钟上做了 1,932 条规则的搜索，结果是：
  - A 段最优 63.56% → B 段 50.98%（失效）
  - 47 条落入 58–60%，只有 1 条在 B 段还 >=58%
  - 但有一簇规则在两段都稳定在 56–60%，共同特征是：
      「主动卖占优 + 波动扩张 / 放量 / 大幅已动」，且方向为做跌

本模块把这簇规则**预先固定**下来（不再搜索），然后：
  1. 在 BTC 上按半年、按月看稳定性，而不是只看一个总数
  2. 在 ETH / SOL 上复现 —— 这两个币完全没参与过规则搜索，是最干净的样本外
  3. 做镜像检验（做涨方向），如果只有做跌有效，需要解释为什么
  4. 给出 Wilson 置信区间与对保本线的单侧检验

关键纪律：这里不允许再调参。规则的名字和门槛都是上一轮输出的原样复制。
"""
from __future__ import annotations

import argparse
import itertools

import numpy as np
import pandas as pd

from datahub.features import breakeven_winrate
from datahub.vision import load_klines
from backtest.walkforward import walk_forward, _auc
from research.ceiling import build_ext, build_conditions, make_model, wilson

PAYOUT = 0.80
BE = breakeven_winrate(PAYOUT)

# 预先固定的候选规则（来自 ceiling.py 的 [3][4] 输出，原样复制，不再调整）
CANDIDATES = [
    ("S1 卖压+波动扩张", "主动卖占优 + 波动扩张", 0.12),
    ("S2 卖压+放量", "主动卖占优 + 放量", 0.10),
    ("S3 卖压+大幅已动", "主动卖占优 + 大幅已动", 0.12),
    ("S4 短动量下+放量", "短动量下 + 放量", 0.10),
    ("S5 卖压+欧盘", "主动卖占优 + 欧盘", 0.10),
]

# 镜像对照：把"卖"换成"买"，看做涨方向是否同样有效
MIRRORS = [
    ("M1 买压+波动扩张", "主动买占优 + 波动扩张", 0.12),
    ("M2 买压+放量", "主动买占优 + 放量", 0.10),
    ("M3 买压+大幅已动", "主动买占优 + 大幅已动", 0.12),
    ("M4 短动量上+放量", "短动量上 + 放量", 0.10),
]


def prep(symbol: str, horizon: int, model_kind: str):
    from research.ceiling import prepare
    oos, conds, auc, _ = prepare(symbol, horizon, model_kind)
    return oos, conds, auc


def evaluate(oos: pd.DataFrame, conds: dict, rule: str, margin: float):
    p = oos["p"].to_numpy()
    up = p >= 0.5
    conf = np.abs(p - 0.5)
    win = np.where(up, oos["y"].to_numpy() == 1, oos["y"].to_numpy() == 0)

    mask = np.ones(len(oos), dtype=bool)
    for c in rule.split(" + "):
        mask = mask & conds[c]
    sel = mask & (conf >= margin)
    n = int(sel.sum())
    if n == 0:
        return None
    w = int(win[sel].sum())
    wr = w / n
    lo, hi = wilson(w, n)
    # 对保本线的单侧二项检验（正态近似足够，n 有几百）
    se = np.sqrt(BE * (1 - BE) / n)
    z = (wr - BE) / se if se > 0 else 0.0
    from math import erfc, sqrt
    pval = 0.5 * erfc(z / sqrt(2)) if z > 0 else 1 - 0.5 * erfc(z / sqrt(2))
    pnl = np.where(win[sel], PAYOUT, -1.0)
    return dict(
        n=n, win=wr, lo=lo, hi=hi, ev=wr * (1 + PAYOUT) - 1,
        pval=pval, total=float(pnl.sum()),
        per_month=n / max((oos["ts"].max() - oos["ts"].min()).days / 30.4, 1),
        sel=sel, win_arr=win,
        up_share=float(up[sel].mean()),
    )


def monthly(oos: pd.DataFrame, sel: np.ndarray, win: np.ndarray) -> pd.DataFrame:
    f = pd.DataFrame({"m": oos["ts"].dt.to_period("M").astype(str),
                      "sel": sel, "win": win})
    g = f[f["sel"]].groupby("m").agg(n=("win", "size"), win=("win", "mean"))
    return g.reset_index()


def report_symbol(symbol: str, horizon: int, model_kind: str):
    oos, conds, auc = prep(symbol, horizon, model_kind)
    print(f"\n{'='*82}")
    print(f" {symbol}  {horizon}分钟   AUC {auc:.4f}   样本外 {len(oos):,} 条"
          f"   基线(涨) {oos['y'].mean()*100:.2f}%   保本线 {BE*100:.2f}%")
    print(f"{'='*82}")
    print(f" {'规则':<20}{'笔数':>6}{'胜率':>8}{'95%CI':>16}{'EV/笔':>8}"
          f"{'p值':>8}{'月均笔':>7}")
    rows = []
    for name, rule, margin in CANDIDATES + MIRRORS:
        r = evaluate(oos, conds, rule, margin)
        if r is None:
            print(f" {name:<20}{'—':>6}   无样本")
            continue
        ci = f"[{r['lo']*100:.1f},{r['hi']*100:.1f}]"
        print(f" {name:<20}{r['n']:>6,}{r['win']*100:>7.2f}%{ci:>16}"
              f"{r['ev']*100:>+7.1f}%{r['pval']:>8.3f}{r['per_month']:>7.1f}")
        rows.append((name, rule, margin, r, monthly(oos, r["sel"], r["win_arr"])))
    return oos, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--model", default="gbm", choices=["lr", "gbm"])
    ap.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT")
    a = ap.parse_args()

    pool = {}
    for sym in a.symbols.split(","):
        oos, rows = report_symbol(sym.strip(), a.horizon, a.model)
        pool[sym.strip()] = (oos, rows)

    # ---- 跨币种汇总：同一规则在三个币上的表现
    print(f"\n{'='*82}")
    print(" 跨币种一致性（同一规则、不同资产，ETH/SOL 未参与规则搜索）")
    print(f"{'='*82}")
    names = [c[0] for c in CANDIDATES + MIRRORS]
    for nm in names:
        cells = []
        for sym, (oos, rows) in pool.items():
            hit = [r for r in rows if r[0] == nm]
            if hit:
                r = hit[0][3]
                cells.append(f"{sym[:3]} {r['win']*100:5.2f}%/{r['n']:>5,}")
            else:
                cells.append(f"{sym[:3]}   --      ")
        print(f" {nm:<20} " + "   ".join(cells))
    print(f"\n 保本线 {BE*100:.2f}%　（格式：胜率/笔数）")


if __name__ == "__main__":
    main()
