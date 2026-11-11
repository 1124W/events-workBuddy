"""生成「多空双向策略验证」报告页（单文件 HTML，数据内嵌）。

数据来源全部是 out/cache 里的样本外预测（与 backtest.html 同一份），
不重训模型，秒级生成。

页面回答三个问题：
  1. 做空和做多的能力是否对称（净 alpha）——决定"能不能双向做"
  2. 逆势（信号与近 60 分钟趋势相反）是不是真机制——决定"怎么做"
  3. 把规则固定下来后，三年里到底赚不赚、能扛多大回撤——决定"敢不敢上"

用法
----
    python web/build_dual.py --payout 0.85
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from backtest.walkforward import _auc
from research.directional import load, wilson, one_sided_p
from research.dual import RULES, eval_rule, split_ab
from research.ceiling import build_conditions

MARGINS = (0.04, 0.06, 0.08, 0.10, 0.12, 0.15)
FINAL_MARGIN = 0.12

SHORT = {
    "S_hi_vol": "空·高波动", "S_mid_vol": "空·中波动",
    "S_up_run": "空·刚涨完", "S_sell_press": "空·卖压占优",
    "L_hi_vol": "多·高波动", "L_dn_run": "多·刚跌完",
    "L_buy_press": "多·买压占优", "L_mid_vol": "多·中波动",
}


def pack(sel: np.ndarray, hit: np.ndarray, base: float, payout: float) -> dict:
    n = int(sel.sum())
    if n == 0:
        return dict(n=0)
    w = int(hit[sel].sum())
    wr = w / n
    lo, hi = wilson(w, n)
    return dict(n=n, win=wr, lo=lo, hi=hi, base=base, alpha=wr - base,
                ev=wr * (1 + payout) - 1.0, p=one_sided_p(w, n, base))


def max_streak(loss: np.ndarray) -> int:
    best = cur = 0
    for v in loss:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def analyze(sym: str, horizon: int, model: str, payout: float) -> dict:
    d = load(sym, horizon, model)
    p = d["p"].to_numpy()
    y = d["y"].to_numpy().astype(int)
    ret = d["ret_60"].to_numpy(dtype=float)
    base_up = float(y.mean())

    sig_up = p >= 0.5 + FINAL_MARGIN
    sig_dn = p <= 0.5 - FINAL_MARGIN
    hit_long, hit_short = y == 1, y == 0

    # ---- 1. 多空净 alpha（按门槛） -------------------------------------
    dirs = []
    for m in MARGINS:
        su, sd = p >= 0.5 + m, p <= 0.5 - m
        lo = pack(su, hit_long, base_up, payout)
        sh = pack(sd, hit_short, 1 - base_up, payout)
        dirs.append(dict(m=m, long=lo, short=sh))

    # ---- 2. 逆势 vs 顺势（按门槛） -------------------------------------
    contra_rows = []
    for m in MARGINS:
        su, sd = p >= 0.5 + m, p <= 0.5 - m
        active = su | sd
        win = np.where(su, hit_long, hit_short)
        contra = active & ((su & (ret < 0)) | (sd & (ret > 0)))
        trend = active & ((su & (ret > 0)) | (sd & (ret < 0)))
        # 混合方向：基线按该子集的方向构成加权
        def mix_base(sel):
            n = int(sel.sum())
            if n == 0:
                return base_up
            nl = int((sel & su).sum())
            return (base_up * nl + (1 - base_up) * (n - nl)) / n
        contra_rows.append(dict(
            m=m,
            contra=pack(contra, np.where(win, True, False), mix_base(contra), payout),
            trend=pack(trend, np.where(win, True, False), mix_base(trend), payout),
        ))

    # ---- 3. 对照实验：加「波动够大」过滤后是否还成立 -------------------
    thr = float(np.median(np.abs(ret)))
    big = np.abs(ret) >= thr
    active = sig_up | sig_dn
    win_all = np.where(sig_up, hit_long, hit_short)
    contra_sel = active & ((sig_up & (ret < 0)) | (sig_dn & (ret > 0)))
    trend_sel = active & ((sig_up & (ret > 0)) | (sig_dn & (ret < 0)))

    def mix_base(sel):
        n = int(sel.sum())
        if n == 0:
            return base_up
        nl = int((sel & sig_up).sum())
        return (base_up * nl + (1 - base_up) * (n - nl)) / n

    control = dict(
        thr_bp=round(thr, 1),
        contra=pack(contra_sel, win_all.astype(bool), mix_base(contra_sel), payout),
        trend=pack(trend_sel, win_all.astype(bool), mix_base(trend_sel), payout),
        contra_f=pack(contra_sel & big, win_all.astype(bool),
                      mix_base(contra_sel & big), payout),
        trend_f=pack(trend_sel & big, win_all.astype(bool),
                     mix_base(trend_sel & big), payout),
    )

    # ---- 4. 八条规则：A 段定、B 段验 -----------------------------------
    A, B = split_ab(d)
    rules = []
    for r in RULES:
        ra = eval_rule(A, r, FINAL_MARGIN, payout)
        if not ra.get("n"):
            continue
        rb = eval_rule(B, r, FINAL_MARGIN, payout,
                       lo_q=ra["lo_thr"], hi_q=ra["hi_thr"])
        rules.append(dict(
            key=r["key"], desc=r["desc"], short=SHORT[r["key"]], side=r["side"],
            n_a=ra["n"], win_a=ra["win"], alpha_a=ra["alpha"],
            n_b=rb.get("n", 0), win_b=rb.get("win", float("nan")),
            alpha_b=rb.get("alpha", float("nan")),
            ci_b=[rb.get("ci_lo", 0), rb.get("ci_hi", 0)],
            ev_b=rb.get("ev", float("nan")), p_b=rb.get("p_alpha", 1.0),
        ))

    # ---- 5. 最终配置：margin + 波动过滤 + 逆势 --------------------------
    final_sel = contra_sel & big
    f = pack(final_sel, win_all.astype(bool), mix_base(final_sel), payout)
    fl = pack(final_sel & sig_up, win_all.astype(bool), base_up, payout)
    fs = pack(final_sel & sig_dn, win_all.astype(bool), 1 - base_up, payout)

    ts = pd.to_datetime(d["ts"])
    sub = d[final_sel].copy()
    sub["win"] = win_all[final_sel]
    sub["pnl"] = np.where(sub["win"], payout, -1.0)
    cum = np.cumsum(sub["pnl"].to_numpy())
    dd = float(np.max(np.maximum.accumulate(cum) - cum)) if len(cum) else 0.0
    streak = max_streak((~sub["win"].to_numpy().astype(bool)))

    years = []
    for yr, g in sub.groupby(sub["ts"].dt.year):
        wr = float(g["win"].mean())
        years.append(dict(y=int(yr), n=int(len(g)), win=wr,
                          ev=wr * (1 + payout) - 1,
                          pnl=float(g["pnl"].sum())))

    q = sub.set_index("ts")["pnl"].resample("QE").sum()
    q = q[q.index < pd.Timestamp("2026-10-01", tz="UTC")]  # 最后不完整季度剔除
    months = max((ts.max() - ts.min()).days / 30.4, 1)

    weekly = pd.Series(cum, index=pd.to_datetime(sub["ts"])).resample("W").last().dropna()
    weekly = pd.concat([pd.Series([0.0], index=[ts.min()]), weekly])

    return dict(
        n=len(d), start=str(ts.min())[:10], end=str(ts.max())[:10],
        auc=float(_auc(y, p)), base=base_up,
        base_long=base_up, base_short=1 - base_up,
        dirs=dirs, contra=contra_rows, control=control, rules=rules,
        final=dict(
            **f, thr_bp=control["thr_bp"], per_month=f["n"] / months,
            long=fl, short=fs, dd=dd, streak=streak,
            years=years,
            q_n=int(len(q)), q_lose=int((q < 0).sum()),
            q_lose_share=float((q < 0).mean()) if len(q) else 0.0,
            q_median=float(q.median()) if len(q) else 0.0,
            equity=[[d_.strftime("%Y-%m-%d"), round(float(v), 1)] for d_, v in weekly.items()],
        ),
    )



CLOUD_MARGINS = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12)


def rule_cloud(d: pd.DataFrame, horizon: int, payout: float,
               min_n: int = 50, cap: int = 1400) -> dict:
    """把整个规则空间摊开：条件（单/双）× 门槛 × 多空 → (A 胜率, B 胜率)。

    和上面八条规则用的是同一套 A/B 切分，只是不再只挑 8 条，
    而是把 2,000 多条全画出来，看"搜出来的高胜率"整体能不能活到 B 段。
    """
    conds = build_conditions(d, horizon)
    t = pd.to_datetime(d["ts"])
    mid = t.min() + (t.max() - t.min()) / 2
    is_a = (t < mid).to_numpy()
    p = d["p"].to_numpy()
    y = d["y"].to_numpy().astype(int)
    conf = np.abs(p - 0.5)
    be = 1.0 / (1.0 + payout)

    names = list(conds)
    combos = [(n,) for n in names] + list(itertools.combinations(names, 2))

    pts, tested = [], 0
    for combo in combos:
        mask = conds[combo[0]].copy()
        for c in combo[1:]:
            mask = mask & conds[c]
        for m in CLOUD_MARGINS:
            sel = mask & (conf >= m)
            for side, dsel, hit in (("long", p >= 0.5, y == 1),
                                    ("short", p < 0.5, y == 0)):
                s = sel & dsel
                na, nb = int((s & is_a).sum()), int((s & ~is_a).sum())
                if na == 0 or nb == 0:
                    continue
                tested += 1
                if na < min_n or nb < min_n:
                    continue
                wa = float(hit[s & is_a].mean())
                wb = float(hit[s & ~is_a].mean())
                pts.append(dict(a=round(wa * 100, 2), b=round(wb * 100, 2),
                                n=na, side=side, rule=" + ".join(combo), m=m))

    if not pts:
        return dict(points=[], n_rules=tested)

    # 统计口径用全空间，不因画图裁剪而改变
    A = np.array([x["a"] for x in pts])
    B = np.array([x["b"] for x in pts])
    hi = A >= 58.0
    band = (A >= 58.0) & (A <= 60.0)
    best = max(pts, key=lambda x: x["a"])

    # 画图抽样：先按固定种子打散再取，保证各档门槛/条件都有点（不是只留高笔数的）
    rng = np.random.default_rng(42)
    if len(pts) > cap:
        idx = rng.permutation(len(pts))[:cap]
        shown = [pts[i] for i in idx]
    else:
        shown = pts
    shown.sort(key=lambda x: x["b"])

    return dict(
        points=shown, n_rules=tested, n_shown=len(shown),
        share_over=float((B >= be * 100).mean()),
        share_repro=float((B >= A).mean()),
        median_drop=float(np.median(A - B)),
        hi_n=int(hi.sum()),
        hi_survive=int((hi & (B >= 58.0)).sum()),
        hi_median_b=float(np.median(B[hi])) if hi.any() else None,
        hi_median_a=float(np.median(A[hi])) if hi.any() else None,
        band_n=int(band.sum()),
        band_survive=int((band & (B >= 58.0)).sum()),
        best_a=dict(rule=best["rule"], m=best["m"], side=best["side"],
                    a=best["a"], b=best["b"], n=best["n"]),
        a_range=[float(A.min()), float(A.max())],
        b_range=[float(B.min()), float(B.max())],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--model", default="gbm")
    ap.add_argument("--payout", type=float, default=0.85)
    ap.add_argument("--symbols", default="BTCUSDT,ETHUSDT,SOLUSDT")
    a = ap.parse_args()

    be = 1.0 / (1.0 + a.payout)
    syms = [s.strip() for s in a.symbols.split(",")]
    data = {}
    for s in syms:
        print(f"[{s}] 计算中…", flush=True)
        data[s] = analyze(s, a.horizon, a.model, a.payout)
        data[s]["cloud"] = rule_cloud(load(s, a.horizon, a.model), a.horizon, a.payout)
        f = data[s]["final"]
        print(f"[{s}] 最终配置 {f['n']:,} 笔 {f['win']*100:.2f}% "
              f"EV{f['ev']*100:+.2f}% 回撤{f['dd']:.0f}", flush=True)

    # Bonferroni：全部规则的检验次数
    n_tests = sum(len(v["rules"]) for v in data.values())
    bonf = 0.05 / max(n_tests, 1)
    for v in data.values():
        for r in v["rules"]:
            r["verdict"] = ("通过" if r["p_b"] <= bonf
                            else "弱" if r["p_b"] <= 0.05 else "否")

    payload = dict(
        meta=dict(horizon=a.horizon, model=a.model, payout=a.payout,
                  breakeven=be, generated=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M"),
                  n_tests=n_tests, bonf=bonf, margin=FINAL_MARGIN),
        symbols=syms,
        data=data,
    )

    tpl = (Path(__file__).parent / "dual_template.html").read_text(encoding="utf-8")
    html = tpl.replace("/*__DATA__*/null", json.dumps(payload, ensure_ascii=False))

    vendor = Path(__file__).parent / "vendor"
    libs = []
    for name in ("chart.umd.js", "date-adapter.js"):
        f = vendor / name
        if f.exists():
            code = f.read_text(encoding="utf-8").replace("</script", "<\\/script")
            libs.append(f"<script>{code}</script>")
    if not libs:
        libs = ['<script src="https://cdnjs.cloudflare.com/ajax/libs/Chart.js/4.4.1/chart.umd.js"></script>']
    html = html.replace("<!--__LIBS__-->", "\n".join(libs))

    out = Path(__file__).parent / "dual.html"
    out.write_text(html, encoding="utf-8")
    print(f"\n报告已生成：{out}  ({out.stat().st_size/1024:.0f} KB)")


if __name__ == "__main__":
    main()
