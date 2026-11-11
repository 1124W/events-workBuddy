"""逆势策略：可执行的信号层。多空双向，只看模型信号与近期趋势是否相反。

规则（三个条件同时满足才下注）
------------------------------
  1. 置信度      |p - 0.5| >= 0.12
  2. 波动幅度    |ret_60| >= 该币历史中位数（BTC 20bp / ETH 28bp）
  3. 方向相反    sign(p - 0.5) != sign(ret_60)

第三条是本策略的全部价值。为什么：

模型的特征里已经包含 ret_60，所以它"知道"近期涨跌。当模型给出的方向
与已实现趋势相反时，说明有独立于价格移动的信号在起作用——通常是订单流
失衡、买卖压力这类微观结构信息，对抗着已经发生的价格。这种时候判断更准。

而当模型顺势时，它可能只是在陈述"刚才涨了"，这句话对下一个 30 分钟没有
预测价值。回测里顺势组在所有阈值下都比逆势组差 1.8–5.0pp，且阈值提高后
顺势组反而更差（BTC 51.5%），逆势组继续变好——这排除了"有效的是大幅波动"
这个解释。

它不是什么
------------
不是新信息源，是对模型输出的二阶利用。所以模型重训后规律可能变，需要
重新验证。也不是"预测顶部/底部"——它只是在模型与趋势冲突时下注，冲突
本身不保证反转，胜率 56% 而非 70%。

回测表现（三年样本外，赔付 0.85，保本 54.05%）
----------------------------------------------
  BTC  2,616 笔  56.31%  EV +4.17%/笔  CI[54.40, 58.20]  87 笔/月
       做多 56.15%  做空 56.52%  分年 55.9/54.9/58.4
  ETH  3,055 笔  55.91%  EV +3.43%/笔  CI[54.14, 57.66]  102 笔/月
       做多 56.53%  做空 55.03%  分年 58.7/53.8/55.2

用法
----
    python -m live.strategy --symbol BTCUSDT --once      # 看当前一个信号
    python -m live.strategy --symbol ETHUSDT             # 循环，每 30 分钟判断
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from datahub.features import FEATURES, build_features
from live import notify
from live.feed import fetch_bars
from live.train import load as load_model

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "strategy_log.csv"

# 阈值取该币 |ret_60| 的历史中位数，不是最优值
PARAMS = {
    "BTCUSDT": dict(margin=0.12, min_abs_ret=20.0),
    "ETHUSDT": dict(margin=0.12, min_abs_ret=28.0),
    "SOLUSDT": dict(margin=0.12, min_abs_ret=25.0),   # 模型对 SOL 无效，仅作对照
}


def decide(p: float, ret_60: float, margin: float, min_abs_ret: float) -> dict:
    """三条件判断。返回 action ∈ {long, short, skip} 及原因。"""
    conf = abs(p - 0.5)
    sig_up = p >= 0.5
    trend_up = ret_60 > 0

    if conf < margin:
        return dict(action="skip", side=None, conf=conf,
                    reason=f"置信不足 {conf:.3f} < {margin}")
    if abs(ret_60) < min_abs_ret:
        return dict(action="skip", side=None, conf=conf,
                    reason=f"波动不足 {abs(ret_60):.1f}bp < {min_abs_ret}bp")
    if sig_up == trend_up:
        return dict(action="skip", side=None, conf=conf,
                    reason=f"顺势（模型看{'涨' if sig_up else '跌'}，"
                           f"刚{'涨' if trend_up else '跌'}），跳过")
    return dict(action="long" if sig_up else "short",
                side="up" if sig_up else "down", conf=conf,
                reason="逆势：模型与 60 分钟趋势相反")


def evaluate(symbol: str, model, params: dict) -> dict:
    bars = fetch_bars(symbol, limit=1000)
    closed = bars.iloc[:-1]
    feat = build_features(closed, horizon=30)
    row = feat.iloc[[-1]]
    if row[FEATURES].isna().any(axis=1).iloc[0]:
        raise ValueError("特征不足，历史 bar 不够")

    p = float(model.predict_proba(row[FEATURES].to_numpy())[0, 1])
    ret_60 = float(row["ret_60"].iloc[0])
    price = float(closed["close"].iloc[-1])
    ts = pd.Timestamp(closed["ts"].iloc[-1])

    d = decide(p, ret_60, params["margin"], params["min_abs_ret"])
    payout = 0.85
    if d["action"] in ("long", "short"):
        win_p = p if d["action"] == "long" else 1 - p
        d["ev"] = win_p * (1 + payout) - 1
        d["edge_vs_breakeven"] = win_p - 1 / (1 + payout)
    return dict(ts=ts, price=price, p=p, ret_60=ret_60, payout=payout, **d)


def log(r: dict) -> None:
    if r["action"] == "skip":
        return
    row = dict(
        ts=r["ts"].isoformat(), symbol=r["symbol"], side=r["side"],
        action=r["action"], p=round(r["p"], 4),
        ret_60=round(r["ret_60"], 2), strike=r["price"],
        payout=r["payout"], ev=round(r.get("ev", 0), 4),
        settle=None, win=None,
    )
    exists = LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def show(r: dict) -> None:
    print(f"\n{'─'*66}")
    print(f" {r['symbol']}   {r['ts']:%Y-%m-%d %H:%M} UTC   价格 {r['price']:,.2f}")
    print(f"{'─'*66}")
    print(f" 模型 p(涨) = {r['p']:.4f}      60 分钟收益 = {r['ret_60']:+.1f} bp")
    arrow = "→ 看涨" if r["p"] >= 0.5 else "→ 看跌"
    print(f" 模型方向 {arrow}")
    if r["action"] == "skip":
        print(f" 结论：观望 —— {r['reason']}")
    else:
        name = "做涨" if r["action"] == "long" else "做跌"
        wr = r["p"] if r["action"] == "long" else 1 - r["p"]
        print(f" 结论：★ {name}   {r['reason']}")
        print(f" 模型隐含胜率 {wr:.4f}   EV {r['ev']*100:+.2f}%/笔   "
              f"超出保本 {r['edge_vs_breakeven']*100:+.2f}pp")
        print(f" 注意：这是历史胜率（约 56%），不是这一笔的把握。单注建议 ≤1% 本金。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--once", action="store_true", help="只判断一次")
    ap.add_argument("--interval", type=int, default=1800, help="循环间隔秒数")
    ap.add_argument("--no-log", action="store_true")
    ap.add_argument("--no-push", action="store_true", help="不推送到企业微信")
    a = ap.parse_args()

    if a.symbol not in PARAMS:
        raise SystemExit(f"没有 {a.symbol} 的参数，可选 {list(PARAMS)}")
    params = PARAMS[a.symbol]
    model, meta = load_model(a.symbol, 30, "gbm")
    print(f"模型 {a.symbol} h=30  训练 {meta['n_train']:,} 条  截止 {meta['trained_until']}")
    print(f"规则：|p-0.5| ≥ {params['margin']}  且 |ret_60| ≥ {params['min_abs_ret']}bp  "
          f"且方向与趋势相反")
    if notify.enabled() and not a.no_push:
        print("推送：已配置企业微信群机器人，只在开单时推送")
    else:
        print("推送：未配置（设 WECOM_WEBHOOK 后自动开启，见 live/notify.py）")

    while True:
        try:
            r = evaluate(a.symbol, model, params)
            r["symbol"] = a.symbol
            show(r)
            if not a.no_log:
                log(r)
            if r["action"] in ("long", "short") and not a.no_push:
                # 窗口从下一根 K 线开始算
                w0 = (r["ts"] + timedelta(minutes=1)).to_pydatetime()
                notify.push_signal(
                    a.symbol, r["action"], r["p"], r["ret_60"], r["price"], w0,
                    win_rate=0.5631 if a.symbol == "BTCUSDT" else 0.5591,
                    ev=0.0417 if a.symbol == "BTCUSDT" else 0.0343,
                )
        except Exception as e:
            print(f"  [错误] {e}")
        if a.once:
            break
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
