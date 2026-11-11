"""多空双向拆解：做多与做空的 alpha 是否真的存在，各在什么状态下存在。

为什么必须拆开算
----------------
30 分钟口径下，BTC 上涨窗口占 51.6%，下跌占 48.4%。这个不对称意味着：

    无脑做多 = 51.6%         无脑做空 = 48.4%

所以"做多 55%"和"做空 53%"不是一回事。做多 55% 只比瞎猜多 3.4pp，
做空 53% 比瞎猜多 4.6pp。混在一起算双向胜率，会把两种完全不同的能力
平均成一个没有意义的数字。

正确的度量是**净 alpha**：

    alpha_long  = P(涨 | 模型看涨) - P(涨)         基线之上的增量
    alpha_short = P(跌 | 模型看跌) - P(跌)         基线之上的增量

两者同号、同量级、且都显著，才说明模型真的在识别方向。
只有一边显著、另一边为零，通常是漂移（牛市偏多）或数据泄漏。

分档的意义
----------
真实的方向性优势往往有状态依赖：趋势行情里动量有效，震荡行情里均值回归
有效。把样本按"已实现趋势"和"波动状态"切开，看多空各自在哪一档最强，
才知道这个 alpha 是可交易的机制，还是全样本平均出来的假象。

用法
----
    python -m research.directional --symbol BTCUSDT
    python -m research.directional --all
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
CACHE = ROOT / "out" / "cache"

MARGINS = (0.02, 0.04, 0.06, 0.08, 0.10, 0.12, 0.15)


# ------------------------------------------------------------------ 统计
def wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return 0.0, 0.0
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def one_sided_p(w: int, n: int, p0: float) -> float:
    """H0: 真实胜率 <= p0，单侧 p 值。"""
    if n == 0:
        return 1.0
    se = math.sqrt(p0 * (1 - p0) / n)
    if se == 0:
        return 1.0
    z = (w / n - p0) / se
    return 0.5 * math.erfc(z / math.sqrt(2))


def load(symbol: str, horizon: int, model: str) -> pd.DataFrame:
    f = CACHE / f"{symbol}_h{horizon}_{model}.parquet"
    if not f.exists():
        raise FileNotFoundError(f"缺少 {f.name}，先跑 python web/build_report.py")
    d = pd.read_parquet(f)
    d["ts"] = pd.to_datetime(d["ts"], utc=True)
    return d.sort_values("ts").reset_index(drop=True)


# ------------------------------------------------------------------ 拆解
def split_directions(d: pd.DataFrame, margin: float) -> dict:
    """在给定置信门槛下，把做多组和做空组分开统计净 alpha。"""
    p = d["p"].to_numpy()
    y = d["y"].to_numpy().astype(int)
    base_up = float(y.mean())          # 全样本上涨占比 = 无脑做多基线
    base_dn = 1.0 - base_up

    up_sel = p >= 0.5 + margin
    dn_sel = p <= 0.5 - margin

    out = {}
    for tag, sel, hit, base in (("long", up_sel, y == 1, base_up),
                                ("short", dn_sel, y == 0, base_dn)):
        n = int(sel.sum())
        if n == 0:
            out[tag] = dict(n=0)
            continue
        w = int(hit[sel].sum())
        wr = w / n
        lo, hi = wilson(w, n)
        out[tag] = dict(
            n=n, wins=w, win=wr, lo=lo, hi=hi, base=base,
            alpha=wr - base,
            # alpha 的显著性：胜率是否显著高于自己的基线
            p_alpha=one_sided_p(w, n, base),
            # 是否显著高于保本线
            p_breakeven=None,
        )
    out["base_up"] = base_up
    out["base_dn"] = base_dn
    return out


def add_breakeven(res: dict, payout: float) -> dict:
    be = 1.0 / (1.0 + payout)
    for tag in ("long", "short"):
        r = res.get(tag) or {}
        if not r.get("n"):
            continue
        r["p_breakeven"] = one_sided_p(r["wins"], r["n"], be)
        r["ev"] = r["win"] * (1 + payout) - 1.0
        r["be"] = be
    return res


# ------------------------------------------------------------------ 状态分档
def regime_bins(d: pd.DataFrame, col: str, q: int = 4) -> pd.Series:
    """按条件列分位切档，返回 0..q-1 的档位标签。"""
    v = d[col].to_numpy(dtype=float)
    edges = np.nanquantile(v, np.linspace(0, 1, q + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    return pd.Series(np.digitize(v, edges[1:-1]), index=d.index)


REGIMES = [
    ("ret_60", "已实现趋势（过去 60 分钟收益）", 4),
    ("rv_60", "波动状态（60 分钟已实现波动）", 4),
    ("dist_hi", "距 120 根高点位置", 4),
    ("imb_ma15", "主动买占比（15 分钟均值）", 4),
]


def by_regime(d: pd.DataFrame, margin: float, payout: float) -> list[dict]:
    """在每个状态档位内部，分别看多空两组的净 alpha。"""
    be = 1.0 / (1.0 + payout)
    p = d["p"].to_numpy()
    y = d["y"].to_numpy().astype(int)
    rows = []
    for col, label, q in REGIMES:
        if col not in d.columns:
            continue
        bins = regime_bins(d, col, q)
        for b in range(q):
            m = (bins == b).to_numpy()
            if m.sum() < 300:
                continue
            sub_y = y[m]
            sub_p = p[m]
            base_up = float(sub_y.mean())
            for tag, sel, hit, base in (
                ("long", sub_p >= 0.5 + margin, sub_y == 1, base_up),
                ("short", sub_p <= 0.5 - margin, sub_y == 0, 1 - base_up),
            ):
                n = int(sel.sum())
                if n < 120:
                    continue
                w = int(hit[sel].sum())
                wr = w / n
                lo, hi = wilson(w, n)
                rows.append(dict(
                    col=col, label=label, bin=b + 1, side=tag,
                    n=n, win=wr, lo=lo, hi=hi, base=base,
                    alpha=wr - base, p_alpha=one_sided_p(w, n, base),
                    ev=wr * (1 + payout) - 1, p_be=one_sided_p(w, n, be),
                    bin_lo=float(np.nanquantile(d[col], b / q)),
                    bin_hi=float(np.nanquantile(d[col], (b + 1) / q)),
                ))
    return rows


# ------------------------------------------------------------------ 输出
def fmt_pct(x: float | None) -> str:
    return "  --  " if x is None else f"{x*100:6.2f}%"


def show_split(symbol: str, d: pd.DataFrame, payout: float) -> pd.DataFrame:
    be = 1.0 / (1.0 + payout)
    print(f"\n{'='*82}")
    print(f" {symbol}   30 分钟   赔付 {payout}   保本线 {be*100:.2f}%")
    print(f"{'='*82}")
    n_all = len(d)
    base_up = float(d["y"].mean())
    print(f" 全样本 {n_all:,} 个窗口   上涨 {base_up*100:.2f}%   下跌 {(1-base_up)*100:.2f}%")
    print(f" → 无脑做多基线 {base_up*100:.2f}%   无脑做空基线 {(1-base_up)*100:.2f}%"
          f"   （两者都不够保本 {be*100:.2f}%，必须靠择时）")

    rows = []
    for m in MARGINS:
        r = add_breakeven(split_directions(d, m), payout)
        lo_, sh_ = r.get("long") or {}, r.get("short") or {}
        if not lo_.get("n") and not sh_.get("n"):
            continue
        rows.append(dict(
            margin=m,
            ln=lo_.get("n", 0), lwin=lo_.get("win"),
            lalpha=lo_.get("alpha"), lp=lo_.get("p_alpha"),
            sn=sh_.get("n", 0), swin=sh_.get("win"),
            salpha=sh_.get("alpha"), sp=sh_.get("p_alpha"),
        ))

    print(f"\n{'门槛':>6} │ {'做多 n':>7} {'胜率':>7} {'净α':>7} {'p':>7} │ "
          f"{'做空 n':>7} {'胜率':>7} {'净α':>7} {'p':>7} │ {'多空α差':>8}")
    print("-" * 82)
    for r in rows:
        d_alpha = (r["lalpha"] or 0) - (r["salpha"] or 0)
        print(f"{r['margin']:>6.2f} │ {r['ln']:>7,} {fmt_pct(r['lwin'])} "
              f"{r['lalpha']*100:>+6.2f} {r['lp']:>7.3f} │ "
              f"{r['sn']:>7,} {fmt_pct(r['swin'])} "
              f"{r['salpha']*100:>+6.2f} {r['sp']:>7.3f} │ {d_alpha*100:>+7.2f}")
    return pd.DataFrame(rows)


def show_regimes(rows: list[dict]) -> pd.DataFrame:
    if not rows:
        print("\n（分档样本不足，跳过）")
        return pd.DataFrame()
    f = pd.DataFrame(rows)
    print(f"\n{'='*82}")
    print(" 按市场状态分档：多空各自的净 alpha（相对该档内部基线）")
    print(f"{'='*82}")
    for col, label, _ in REGIMES:
        sub = f[f["col"] == col]
        if sub.empty:
            continue
        print(f"\n [{label}]")
        print(f"   {'档':>3} {'区间':>22} {'方向':>5} {'n':>6} {'胜率':>7} "
              f"{'档内基线':>8} {'净α':>7} {'p':>7} {'EV':>7}")
        for b in sorted(sub["bin"].unique()):
            g = sub[sub["bin"] == b]
            rng = f"{g['bin_lo'].iloc[0]:>9.1f} ~ {g['bin_hi'].iloc[0]:>9.1f}"
            for _, r in g.sort_values("side", ascending=False).iterrows():
                mark = "  " if r["p_alpha"] > 0.05 else " *"
                print(f"   {b:>3} {rng:>22} {('做多' if r['side']=='long' else '做空'):>5} "
                      f"{r['n']:>6,} {r['win']*100:>6.2f}% {r['base']*100:>7.2f}% "
                      f"{r['alpha']*100:>+6.2f} {r['p_alpha']:>7.3f} {r['ev']*100:>+6.2f}%{mark}")
    print("\n * 表示净 alpha 在 5% 水平上显著")
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--all", action="store_true", help="三个币都跑")
    ap.add_argument("--horizon", type=int, default=30)
    ap.add_argument("--model", default="gbm")
    ap.add_argument("--payout", type=float, default=0.85)
    ap.add_argument("--margin", type=float, default=0.12,
                    help="分档分析使用的门槛")
    a = ap.parse_args()

    syms = ["BTCUSDT", "ETHUSDT", "SOLUSDT"] if a.all else [a.symbol]
    all_reg = []
    for s in syms:
        try:
            d = load(s, a.horizon, a.model)
        except FileNotFoundError as e:
            print(f"跳过 {s}: {e}")
            continue
        show_split(s, d, a.payout)
        rows = by_regime(d, a.margin, a.payout)
        for r in rows:
            r["symbol"] = s
        all_reg.extend(rows)
        if not a.all:
            show_regimes(rows)

    if a.all and all_reg:
        f = pd.DataFrame(all_reg)
        print(f"\n{'='*82}")
        print(" 跨币种：同一状态档、同一方向，净 alpha 是否同号")
        print(f"{'='*82}")
        for col, label, _ in REGIMES:
            sub = f[f["col"] == col]
            if sub.empty:
                continue
            print(f"\n [{label}]  门槛 {a.margin}")
            print(f"   {'档':>3} {'方向':>5} " + "".join(f"{s[:3]:>14}" for s in syms))
            for b in sorted(sub["bin"].unique()):
                for side in ("long", "short"):
                    g = sub[(sub["bin"] == b) & (sub["side"] == side)]
                    if g.empty:
                        continue
                    cells = []
                    for s in syms:
                        r = g[g["symbol"] == s]
                        if r.empty:
                            cells.append(f"{'--':>14}")
                        else:
                            r = r.iloc[0]
                            cells.append(f"{r['alpha']*100:>+8.2f}({r['n']:>4})")
                    print(f"   {b:>3} {('做多' if side=='long' else '做空'):>5} "
                          + "".join(cells))


if __name__ == "__main__":
    main()
