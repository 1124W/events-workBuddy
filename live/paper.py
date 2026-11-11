"""纸面跟踪：用实时行情跑信号，不下单，只记录"如果下了会怎样"。

这是从回测走向实盘中间那一步，也是唯一不需要平台权限、不触发风控的验证方式。

它解决三个回测解决不了的问题：
  1. 你的特征和模型在**未来数据**上是否还行（回测再干净也是过去的）
  2. 真实成交价与你看到的价差多少（用实时收盘价 vs 下一根开盘价对比）
  3. 平台赔付变动时，你的 EV 还剩多少（payout 可随时改）

跑法：
    python -m live.paper --symbol BTCUSDT --horizon 1 --payout 0.80
    python -m live.paper --once      # 只跑一轮，适合手动观察

记录写入 paper_log.csv，每行一笔虚拟注：
    ts, symbol, side, p, conf, strike, settle_price, win, payout, ev
"""
from __future__ import annotations

import argparse
import csv
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from datahub.features import FEATURES, build_features

ROOT = Path(__file__).resolve().parents[1]
LOG = ROOT / "paper_log.csv"


def score(model, bars: pd.DataFrame) -> tuple[float, float, pd.Timestamp]:
    """对最后一根已收盘 K 线打分。返回 (p, 收盘价, 该 bar 时间)。"""
    closed = bars.iloc[:-1]           # 最后一根尚未收盘，不能用
    feat = build_features(closed, horizon=1)
    row = feat.iloc[[-1]]
    missing = row[FEATURES].isna().any(axis=1).iloc[0]
    if missing:
        raise ValueError("特征不足（历史 K 线不够），多拉一些数据")
    p = float(model.predict_proba(row[FEATURES].to_numpy())[0, 1])
    return p, float(closed["close"].iloc[-1]), closed["ts"].iloc[-1]


def log_row(row: dict) -> None:
    exists = LOG.exists()
    with open(LOG, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            w.writeheader()
        w.writerow(row)


def fmt(x: float, nd: int = 2) -> str:
    return "  n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="BTCUSDT")
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--payout", type=float, default=0.80)
    ap.add_argument("--margin", type=float, default=0.06,
                    help="低于该置信度不下注（|p-0.5|）")
    ap.add_argument("--poll", type=int, default=20)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--rounds", type=int, default=0, help="跑多少轮后退出，0=不限")
    a = ap.parse_args()

    from live.feed import fetch_bars, fetch_price
    from live.train import load

    model, meta = load(a.symbol, a.horizon)
    print(f"模型 {a.symbol} h={a.horizon}  训练至 {meta['trained_until'][:16]}  "
          f"{meta['n_train']:,} 条")
    print(f"赔付 {a.payout}  保本胜率 {1/(1+a.payout)*100:.2f}%  "
          f"置信门槛 |p-0.5| ≥ {a.margin}")
    print(f"记录文件 {LOG}\n")
    print(f"{'时间(UTC)':>17} {'价格':>10} {'p(涨)':>7} {'置信':>6} {'动作':>8}")
    print("-" * 55)

    pending: list[dict] = []
    rounds = 0
    last_bar = None

    while True:
        try:
            bars = fetch_bars(a.symbol, limit=600)
        except Exception as e:                       # 网络抖动不应让进程退出
            print(f"  拉取失败，重试：{e}")
            time.sleep(a.poll)
            continue

        cur_bar = bars["ts"].iloc[-1]
        if cur_bar == last_bar:
            if a.once:
                print("  同一根 K 线，等待下一分钟…")
            time.sleep(a.poll)
            continue
        last_bar = cur_bar

        p, strike, bar_ts = score(model, bars)
        conf = abs(p - 0.5)
        side = "涨" if p >= 0.5 else "跌"

        # 结算到期的虚拟注
        for bet in list(pending):
            if bars["ts"].iloc[-1] >= bet["settle_at"]:
                px = fetch_price(a.symbol)
                won = (px > bet["strike"]) if bet["side"] == "涨" else (px < bet["strike"])
                flat = px == bet["strike"]
                row = dict(ts=bet["ts"], symbol=a.symbol, side=bet["side"],
                           p=round(bet["p"], 6), conf=round(bet["conf"], 6),
                           strike=bet["strike"], settle_price=px,
                           win="" if flat else int(won), payout=a.payout,
                           ev="" if flat else round(won * a.payout - (1 - won), 6))
                log_row(row)
                tag = "退款" if flat else ("赢" if won else "输")
                print(f"   └ 结算 {bet['side']} @ {bet['strike']:.2f} → {px:.2f}  {tag}")
                pending.remove(bet)

        if conf >= a.margin:
            print(f"{bar_ts:%Y-%m-%d %H:%M} {strike:>10.2f} {p:>7.4f} {conf:>6.3f} "
                  f"{side:>8}  ← 下注")
            pending.append(dict(ts=str(bar_ts), side=side, p=p, conf=conf,
                                strike=strike,
                                settle_at=bar_ts + pd.Timedelta(minutes=a.horizon)))
        else:
            print(f"{bar_ts:%Y-%m-%d %H:%M} {strike:>10.2f} {p:>7.4f} {conf:>6.3f} "
                  f"{'—':>8}")

        rounds += 1
        if a.once or (a.rounds and rounds >= a.rounds):
            print(f"\n结束。待结算 {len(pending)} 笔，记录见 {LOG}")
            return
        time.sleep(a.poll)


if __name__ == "__main__":
    main()
