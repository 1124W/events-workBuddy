"""生成一个可离线打开的回测报告页（单文件 HTML，数据内嵌）。

流程：
  1. 每个币跑一次 30 分钟 walk-forward，得到三年样本外预测
  2. 预计算：分位单调性、双向/单向阈值扫描、资金曲线（周频）、最大回撤
  3. 先搜后验：A 段搜规则 → B 段验证，存全部规则的 (A胜率, B胜率) 散点
  4. 置换检验：打乱标签后最优规则能到多少
  5. 跨币种：固定候选规则在三个币上的表现
  6. 渲染 web/backtest.html

设计取舍：样本外预测缓存成 parquet，重复生成报告时不再重训（约 90 秒/币）。
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from math import erfc, sqrt
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from datahub.features import breakeven_winrate
from research.ceiling import (build_conditions, prepare, search, apply_rule,
                              MARGINS, wilson)
from research.candidate import CANDIDATES

OUT = ROOT / "out"
CACHE = OUT / "cache"
MARGINS_UI = (0.00, 0.02, 0.04, 0.06, 0.08, 0.10, 0.12)

COND_COLS = ["rv_60", "ret_60", "ret_5", "imb_ma15", "vol_z60", "dist_hi",
             "dist_lo", "rv_ratio", "ticket_z60", "amihud_z60", "streak"]


def oos_for(symbol: str, horizon: int, model: str) -> tuple[pd.DataFrame, float]:
    CACHE.mkdir(parents=True, exist_ok=True)
    path = CACHE / f"{symbol}_h{horizon}_{model}.parquet"
    if path.exists():
        oos = pd.read_parquet(path)
        from backtest.walkforward import _auc
        return oos, _auc(oos["y"].to_numpy(), oos["p"].to_numpy())

    oos, _conds, auc, _flat = prepare(symbol, horizon, model)
    keep = ["ts", "p", "y"] + [c for c in COND_COLS if c in oos.columns]
    oos[keep].to_parquet(path, index=False)
    return oos[keep], auc


def conds_of(oos: pd.DataFrame, horizon: int) -> dict[str, np.ndarray]:
    return build_conditions(oos, horizon)


# ------------------------------------------------------------------ 统计
def scan(oos: pd.DataFrame, payout: float, mode: str, margin: float) -> dict:
    p = oos["p"].to_numpy()
    y = oos["y"].to_numpy().astype(int)
    conf = np.abs(p - 0.5)
    if mode == "long":
        sel = p >= 0.5 + margin
        win = y == 1
    else:
        sel = conf >= margin
        win = np.where(p >= 0.5, y == 1, y == 0)
    n = int(sel.sum())
    if n == 0:
        return dict(n=0)
    w = int(win[sel].sum())
    wr = w / n
    lo, hi = wilson(w, n)
    pnl = np.where(win[sel], payout, -1.0)
    cum = np.cumsum(pnl)
    dd = float(np.max(np.maximum.accumulate(cum) - cum)) if n else 0.0

    ts = pd.to_datetime(oos["ts"]).to_numpy()[sel]
    s = pd.Series(cum, index=pd.to_datetime(ts)).resample("W").last().dropna()
    s = pd.concat([pd.Series([0.0], index=[pd.to_datetime(oos["ts"]).min()]), s])
    span_days = max((pd.to_datetime(oos["ts"]).max() -
                     pd.to_datetime(oos["ts"]).min()).days, 1)

    se = sqrt(breakeven_winrate(payout) * (1 - breakeven_winrate(payout)) / n)
    z = (wr - breakeven_winrate(payout)) / se if se else 0
    pval = 0.5 * erfc(z / sqrt(2))

    return dict(
        n=n, wins=w, win=wr, lo=lo, hi=hi,
        ev=wr * (1 + payout) - 1.0,
        pnl=float(cum[-1]), dd=dd,
        per_month=n / (span_days / 30.4),
        pval=float(pval),
        equity=[[d.strftime("%Y-%m-%d"), round(float(v), 2)] for d, v in s.items()],
    )


def deciles(oos: pd.DataFrame, bins: int = 10) -> list[dict]:
    f = pd.DataFrame({"p": oos["p"].to_numpy(), "y": oos["y"].to_numpy().astype(int)})
    f["b"] = pd.qcut(f["p"], bins, labels=False, duplicates="drop")
    g = f.groupby("b").agg(n=("y", "size"), p=("p", "mean"), win=("y", "mean"))
    return [dict(b=int(i) + 1, n=int(r.n), p=float(r.p), win=float(r.win))
            for i, r in g.iterrows()]


def ab_experiment(oos: pd.DataFrame, conds: dict, split: str,
                  payout: float, min_n: int = 200, trials: int = 30,
                  seed: int = 2026) -> dict:
    """A 段搜索 → B 段验证，并给出置换检验的噪声基线。"""
    t = pd.to_datetime(oos["ts"])
    is_a = (t < pd.Timestamp(split, tz="UTC")).to_numpy()
    a = oos[is_a].reset_index(drop=True)
    b = oos[~is_a].reset_index(drop=True)
    ca = {k: v[is_a] for k, v in conds.items()}
    cb = {k: v[~is_a] for k, v in conds.items()}

    ra = search(a, ca, min_n=min_n)
    rb = search(b, cb, min_n=min_n)
    if ra.empty or rb.empty:
        return {}

    # 每条规则在 B 段的结果（只取前 900 条按 A 胜率排序，控制文件体积）
    ra_sorted = ra.sort_values("win", ascending=False)
    pts = []
    for _, r in ra_sorted.head(900).iterrows():
        rr = apply_rule(b, cb, r["rule"], r["margin"])
        if rr["n"] < 30 or not np.isfinite(rr["win"]):
            continue
        pts.append([round(float(r["win"]) * 100, 2), round(float(rr["win"]) * 100, 2),
                    int(r["n"]), f"{r['rule']} @{r['margin']:.2f}"])

    band = ra[(ra["win"] >= 0.58) & (ra["win"] <= 0.60)]
    band_b = []
    for _, r in band.iterrows():
        rr = apply_rule(b, cb, r["rule"], r["margin"])
        if np.isfinite(rr["win"]):
            band_b.append(rr["win"])

    # 置换检验：打乱 A 段标签，重搜同一空间
    pa = a["p"].to_numpy()
    ya = a["y"].to_numpy().astype(int)
    win_a = np.where(pa >= 0.5, ya == 1, ya == 0)
    conf_a = np.abs(pa - 0.5)
    masks = []
    for combo in [(k,) for k in ca] + list(itertools.combinations(list(ca), 2)):
        mk = ca[combo[0]].copy()
        for c in combo[1:]:
            mk = mk & ca[c]
        for m in MARGINS:
            masks.append(mk & (conf_a >= m))
    rng = np.random.default_rng(seed)
    null = []
    for _ in range(trials):
        sh = rng.permutation(win_a)
        best = 0.0
        for sel in masks:
            n = int(sel.sum())
            if n < min_n:
                continue
            v = float(sh[sel].mean())
            if v > best:
                best = v
        null.append(best)

    best_a = ra_sorted.iloc[0]
    best_a_b = apply_rule(b, cb, best_a["rule"], best_a["margin"])
    best_b = rb.sort_values("win", ascending=False).iloc[0]
    best_b_a = apply_rule(a, ca, best_b["rule"], best_b["margin"])

    return dict(
        split=split,
        a_range=[str(a["ts"].min())[:10], str(a["ts"].max())[:10]],
        b_range=[str(b["ts"].min())[:10], str(b["ts"].max())[:10]],
        n_rules=int(len(ra)),
        best_a=dict(rule=str(best_a["rule"]), margin=float(best_a["margin"]),
                    n=int(best_a["n"]), win=float(best_a["win"]),
                    b_win=float(best_a_b["win"]), b_n=int(best_a_b["n"])),
        best_b=dict(rule=str(best_b["rule"]), margin=float(best_b["margin"]),
                    n=int(best_b["n"]), win=float(best_b["win"]),
                    a_win=float(best_b_a["win"])),
        band_n=int(len(band)),
        band_survive=int(sum(1 for v in band_b if v >= 0.58)),
        band_median=float(np.median(band_b)) if band_b else None,
        band_mean=float(np.mean(band_b)) if band_b else None,
        null=dict(trials=trials, median=float(np.median(null)),
                  p90=float(np.percentile(null, 90)), max=float(np.max(null))),
        points=pts,
    )


def cross_asset(data: dict, payout: float) -> list[dict]:
    rows = []
    for name, rule, margin in CANDIDATES:
        row = dict(name=name, rule=rule, margin=margin, by={})
        for sym, blk in data.items():
            hit = [c for c in blk["candidates"] if c["name"] == name]
            if hit:
                row["by"][sym] = dict(win=hit[0]["win"], n=hit[0]["n"])
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--model", default="gbm", choices=["lr", "gbm"])
    ap.add_argument("--payout", type=float, default=0.80)
    ap.add_argument("--split", default="2025-05-01")
    args = ap.parse_args()

    be = breakeven_winrate(args.payout)
    data: dict[str, dict] = {}

    for sym in [s.strip() for s in args.symbols.split(",")]:
        print(f"[{sym}] 载入/训练中…", flush=True)
        oos, auc = oos_for(sym, args.horizon, args.model)
        conds = conds_of(oos, args.horizon)
        print(f"[{sym}] 样本外 {len(oos):,} 条  AUC {auc:.4f}  计算中…", flush=True)

        both = {f"{m:.2f}": scan(oos, args.payout, "both", m) for m in MARGINS_UI}
        long = {f"{m:.2f}": scan(oos, args.payout, "long", m) for m in MARGINS_UI}

        cands = []
        for name, rule, margin in CANDIDATES:
            r = apply_rule(oos, conds, rule, margin)
            if r["n"] < 10:
                continue
            pnl = None
            cands.append(dict(name=name, rule=rule, margin=margin, n=r["n"],
                              win=r["win"], lo=r["lo"], hi=r["hi"],
                              ev=r["win"] * (1 + args.payout) - 1))

        data[sym] = dict(
            auc=auc, n=len(oos),
            start=str(oos["ts"].min())[:10], end=str(oos["ts"].max())[:10],
            base=float(oos["y"].mean()),
            deciles=deciles(oos),
            both=both, long=long,
            candidates=cands,
            ab=ab_experiment(oos, conds, args.split, args.payout),
        )
        b = data[sym]["both"]["0.06"]
        print(f"[{sym}] 完成：双向0.06 → {b['n']:,}笔 {b['win']*100:.2f}%"
              f" 盈亏 {b['pnl']:+.1f}", flush=True)

    payload = dict(
        meta=dict(horizon=args.horizon, model=args.model, payout=args.payout,
                  breakeven=be, generated=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")),
        symbols=list(data),
        data=data,
        cross=cross_asset(data, args.payout),
    )

    tpl = (Path(__file__).parent / "report_template.html").read_text(encoding="utf-8")
    html = tpl.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False))

    # 把图表库内联进 HTML，保证断网也能打开
    vendor = Path(__file__).parent / "vendor"
    libs = []
    for name in ("chart.umd.js", "date-adapter.js"):
        f = vendor / name
        if f.exists():
            code = f.read_text(encoding="utf-8").replace("</script", "<\\/script")
            libs.append(f"<script>{code}</script>")
    if not libs:
        libs = ['<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>',
                '<script src="https://cdnjs.cloudflare.com/ajax/libs/chartjs-adapter-date-fns/3.0.0/'
                'chartjs-adapter-date-fns.bundle.min.js"></script>']
    html = html.replace("<!--__LIBS__-->", "\n".join(libs))

    out = Path(__file__).parent / "backtest.html"
    out.write_text(html, encoding="utf-8")
    print(f"\n报告已生成：{out}  ({out.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
