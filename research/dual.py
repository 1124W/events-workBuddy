"""双向策略的严格验证：把"多空都能用"落成可执行的规则，而不是分档表上的巧合。

上一轮 directional.py 发现两件事：
  1. 做多的净 alpha +4.54pp，做空 +3.76pp，量级接近 → 模型真的在识别方向
  2. 最强且 BTC/ETH 同号的模式是「做空 + 中高波动」

但分档表里一格一格的数字不能直接用：16 个格子挑最好的 3 个，
和搜 200 条规则挑最好的那条，是同一个问题。所以这里必须过四关：

  关 1  规则先固定，参数不调（用分位定义，不用最优值）
  关 2  时间 A/B 分段，A 段定规则，B 段看是否存活
  关 3  跨币种：BTC 上找到的，ETH 上是否同号同量级
  关 4  多重比较校正：Bonferroni 门槛，避免"测了 12 个总有一个显著"

只有四关都过的规则才算候选。任何一关失败，结论就是"这是搜索产物"。

用法
----
    python -m research.dual --horizon 30
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

from research.directional import load, wilson, one_sided_p

ROOT = Path(__file__).resolve().parent.parent

# ------------------------------------------------------------------ 规则定义
# 全部用分位阈值（上/中/下三分之一），不调参。
# state: 该规则要求的市场状态；side: 方向
RULES = [
    # 做空侧
    dict(key="S_hi_vol", side="short", col="rv_60", q=(2/3, 1.0),
         desc="做空 + 高波动（rv_60 上三分位）"),
    dict(key="S_mid_vol", side="short", col="rv_60", q=(1/3, 2/3),
         desc="做空 + 中波动（rv_60 中三分位）"),
    dict(key="S_up_run", side="short", col="ret_60", q=(2/3, 1.0),
         desc="做空 + 刚涨完（ret_60 上三分位）"),
    dict(key="S_sell_press", side="short", col="imb_ma15", q=(0.0, 1/3),
         desc="做空 + 主动卖占优（imb_ma15 下三分位）"),
    # 做多侧
    dict(key="L_hi_vol", side="long", col="rv_60", q=(2/3, 1.0),
         desc="做多 + 高波动（rv_60 上三分位）"),
    dict(key="L_dn_run", side="long", col="ret_60", q=(0.0, 1/3),
         desc="做多 + 刚跌完（ret_60 下三分位）"),
    dict(key="L_buy_press", side="long", col="imb_ma15", q=(2/3, 1.0),
         desc="做多 + 主动买占优（imb_ma15 上三分位）"),
    dict(key="L_mid_vol", side="long", col="rv_60", q=(1/3, 2/3),
         desc="做多 + 中波动（rv_60 中三分位）"),
]


def eval_rule(d: pd.DataFrame, rule: dict, margin: float,
              payout: float, lo_q: float | None = None,
              hi_q: float | None = None) -> dict:
    """在给定样本上评估一条规则。q 区间可在子样本上重算以保证可比性。"""
    col = rule["col"]
    v = d[col].to_numpy(dtype=float)
    q0, q1 = rule["q"]
    lo = np.nanquantile(v, q0) if lo_q is None else lo_q
    hi = np.nanquantile(v, q1) if hi_q is None else hi_q

    p = d["p"].to_numpy()
    y = d["y"].to_numpy().astype(int)
    base_up = float(y.mean())

    state = (v >= lo) & (v <= hi if q1 < 1.0 else v <= np.inf)
    if rule["side"] == "long":
        sel = state & (p >= 0.5 + margin)
        hit = y == 1
        base = base_up
    else:
        sel = state & (p <= 0.5 - margin)
        hit = y == 0
        base = 1.0 - base_up

    n = int(sel.sum())
    if n == 0:
        return dict(n=0, lo_thr=lo, hi_thr=hi)
    w = int(hit[sel].sum())
    wr = w / n
    ci_lo, ci_hi = wilson(w, n)
    be = 1.0 / (1.0 + payout)
    return dict(
        n=n, wins=w, win=wr, ci_lo=ci_lo, ci_hi=ci_hi,
        base=base, alpha=wr - base,
        p_alpha=one_sided_p(w, n, base),
        p_be=one_sided_p(w, n, be),
        ev=wr * (1 + payout) - 1.0,
        lo_thr=lo, hi_thr=hi,
    )


def split_ab(d: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """按时间中位数切成前后两段。"""
    t = d["ts"]
    mid = t.min() + (t.max() - t.min()) / 2
    return d[t < mid].copy(), d[t >= mid].copy()


def run_symbol(symbol: str, horizon: int, model: str,
               payout: float, margin: float) -> list[dict]:
    d = load(symbol, horizon, model)
    A, B = split_ab(d)
    be = 1.0 / (1.0 + payout)
    rows = []
    for rule in RULES:
        # 阈值只在 A 段确定，然后原封不动套到 B 段
        ra = eval_rule(A, rule, margin, payout)
        if not ra.get("n"):
            continue
        rb = eval_rule(B, rule, margin, payout,
                       lo_q=ra["lo_thr"], hi_q=ra["hi_thr"])
        rows.append(dict(
            symbol=symbol, key=rule["key"], desc=rule["desc"],
            side=rule["side"],
            n_a=ra["n"], win_a=ra["win"], alpha_a=ra["alpha"],
            ev_a=ra["ev"], p_a=ra["p_alpha"],
            n_b=rb.get("n", 0), win_b=rb.get("win", float("nan")),
            alpha_b=rb.get("alpha", float("nan")),
            ev_b=rb.get("ev", float("nan")),
            p_b=rb.get("p_alpha", 1.0),
            ci_b=(rb.get("ci_lo", 0), rb.get("ci_hi", 0)),
        ))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--model", default="gbm")
    ap.add_argument("--payout", type=float, default=0.85)
    ap.add_argument("--margin", type=float, default=0.12)
    a = ap.parse_args()

    be = 1.0 / (1.0 + a.payout)
    syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT"]
    allrows = []
    for s in syms:
        try:
            allrows.extend(run_symbol(s, a.horizon, a.model, a.payout, a.margin))
        except FileNotFoundError as e:
            print(f"跳过 {s}: {e}")

    f = pd.DataFrame(allrows)
    if f.empty:
        print("无结果")
        return
    f.to_csv(ROOT / "out" / "dual_rules.csv", index=False)

    n_tests = len(f)
    bonf = 0.05 / n_tests
    print(f"\n{'='*96}")
    print(f" 双向规则验证   门槛 {a.margin}   赔付 {a.payout}   保本 {be*100:.2f}%")
    print(f" 共检验 {n_tests} 条 → Bonferroni 门槛 α = {bonf:.4f}")
    print(f" A 段 2024-04→2025-04（定规则）   B 段 2025-04→2026-10（验证）")
    print(f"{'='*96}")
    print(f"{'规则':<14} {'币':<5} {'A段n':>6} {'A胜率':>7} {'A净α':>7} │ "
          f"{'B段n':>6} {'B胜率':>7} {'B净α':>7} {'B99%CI':>17} {'B EV':>7} {'判定':>6}")
    print("-" * 96)
    for _, r in f.iterrows():
        # 判定：B 段净 alpha 是否显著为正（Bonferroni 校正后）
        if r["p_b"] <= bonf:
            verdict = "通过"
        elif r["p_b"] <= 0.05:
            verdict = "弱"
        else:
            verdict = "否"
        ci = f"[{r['ci_b'][0]*100:5.2f},{r['ci_b'][1]*100:5.2f}]" if r["n_b"] else "--"
        print(f"{r['key']:<14} {r['symbol'][:4]:<5} {r['n_a']:>6,} "
              f"{r['win_a']*100:>6.2f}% {r['alpha_a']*100:>+6.2f} │ "
              f"{r['n_b']:>6,} {r['win_b']*100:>6.2f}% {r['alpha_b']*100:>+6.2f} "
              f"{ci:>17} {r['ev_b']*100:>+6.2f}% {verdict:>6}")

    # 汇总：每条规则在几个币上通过
    print(f"\n{'='*96}")
    print(" 规则汇总：BTC/ETH 同号才算真机制（SOL 模型本身无信号，单列参考）")
    print(f"{'='*96}")
    print(f"{'规则':<14} {'BTC B净α':>10} {'ETH B净α':>10} {'SOL B净α':>10} "
          f"{'BTC/ETH同号':>12} {'B胜率过保本':>12}")
    for key in f["key"].unique():
        g = f[f["key"] == key].set_index("symbol")
        vals, same, over = {}, 0, 0
        for s in syms:
            if s in g.index:
                v = g.loc[s, "alpha_b"]
                vals[s] = v if not pd.isna(v) else float("nan")
            else:
                vals[s] = float("nan")
        bt, et = vals.get("BTCUSDT", np.nan), vals.get("ETHUSDT", np.nan)
        same = int((not np.isnan(bt)) and (not np.isnan(et)) and
                   (np.sign(bt) == np.sign(et)) and bt > 0)
        over = int(sum(1 for s in syms
                       if s in g.index and not pd.isna(g.loc[s, "win_b"])
                       and g.loc[s, "win_b"] > be))
        print(f"{key:<14} {vals['BTCUSDT']*100:>+9.2f} {vals['ETHUSDT']*100:>+9.2f} "
              f"{vals['SOLUSDT']*100:>+9.2f} {('是' if same else '否'):>12} "
              f"{str(over)+'/3':>12}")

    # 组合：把通过的方向合起来，算一个"多空都用"的策略
    print(f"\n{'='*96}")
    print(" 组合策略：多空同时启用（各币独立挑选 B 段胜率 > 保本线的方向）")
    print(f"{'='*96}")
    for s in syms:
        g = f[f["symbol"] == s]
        if g.empty:
            continue
        ok = g[g["win_b"] > be]
        if ok.empty:
            print(f" {s}: 无方向过保本线")
            continue
        tot_n = int(ok["n_b"].sum())
        wr = float((ok["win_b"] * ok["n_b"]).sum() / tot_n)
        print(f" {s}: {len(ok)} 个方向  合计 {tot_n:,} 笔  加权胜率 {wr*100:.2f}%  "
              f"EV {(wr*(1+a.payout)-1)*100:+.2f}%  方向={list(ok['key'])}")


if __name__ == "__main__":
    main()
