"""摩擦压力测试台入口。

用法:
    python run_demo.py                      # 用演示数据跑一遍
    python run_demo.py path/to/trades.csv   # 用你自己的回测输出
"""

import os
import sys

from friction_lab import (Friction, bootstrapped_pnl, breakeven_winrate,
                          required_n, scan_latency, scan_payout, scan_sigma,
                          summarize, verdict)
from friction_lab.demo import load_csv, make_trades
from friction_lab.report import decay_table, section, table, write_csv

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def main():
    if len(sys.argv) > 1:
        trades, has_ret = load_csv(sys.argv[1])
        src = sys.argv[1]
    else:
        trades, has_ret = make_trades(), True
        src = "内置演示数据（448 笔 / 55.58% / 0.78 赔付）"

    payout = trades[0].payout_b
    n = len(trades)

    print(section("0  输入"))
    print(f"数据来源 : {src}")
    print(f"样本笔数 : {n}")
    print(f"名义赔付 : {payout:.3f}   保本胜率 : {breakeven_winrate(payout)*100:.2f}%")
    if not has_ret:
        print("警告     : 缺 ret_bp 列，只能做赔率与容量分析，无法模拟 strike 翻转")

    print(section("1  统计判定：这份结果能下结论吗"))
    clean = summarize(trades, Friction(), label="无摩擦")
    v = verdict(clean.wins, clean.filled, payout)
    print(f"胜率 {v['win_rate']*100:.2f}%   95%CI [{v['ci_low']*100:.2f}%, {v['ci_high']*100:.2f}%]")
    print(f"保本线 {v['breakeven']*100:.2f}%   标准误 {v['se']*100:.2f}pp")
    print(f"结论   : {v['call']}")
    print(f"证明「比保本高 1pp」需约 {required_n(v['breakeven'], v['breakeven']+0.01):,} 笔")
    print(f"证明「比保本高 2pp」需约 {required_n(v['breakeven'], v['breakeven']+0.02):,} 笔")

    print(section("2  逐层加噪：钱被哪一层吃掉"))
    layers = [
        Friction(),
        Friction(strike_noise_bp=0.5, vol_bp_per_s=8.0),
        Friction(strike_noise_bp=0.5, latency_ms=300.0, vol_bp_per_s=8.0),
        Friction(strike_noise_bp=0.5, latency_ms=300.0, vol_bp_per_s=8.0, payout_delta=-0.02),
        Friction(strike_noise_bp=0.5, latency_ms=300.0, vol_bp_per_s=8.0,
                 payout_delta=-0.02, no_fill_prob=0.08),
    ]
    names = ["L0 理想回测", "L1 +strike噪声0.5bp", "L2 +延迟300ms",
             "L3 +赔付降0.02", "L4 +拒单8%"]
    rows = [summarize(trades, fr, label=n_, seed=11) for fr, n_ in zip(layers, names)]
    print(decay_table(rows))

    print(section("3  strike 噪声敏感度（固定赔付名义值）"))
    rows = scan_sigma(trades, [0.0, 0.25, 0.5, 1.0, 1.5, 2.0], seed=23)
    print(table(rows, [("label", "sigma", 12), ("win_pct", "胜率%", 8),
                       ("ev_per_trade", "每笔EV", 9), ("total_pnl", "总盈亏", 9),
                       ("flip_rate", "翻转率", 8)]))

    print(section("4  延迟敏感度（strike 噪声固定 0.5bp，波动 8bp/s）"))
    rows = scan_latency(trades, [0, 100, 300, 500, 1000, 2000], seed=31)
    print(table(rows, [("label", "延迟", 12), ("win_pct", "胜率%", 8),
                       ("ev_per_trade", "每笔EV", 9), ("total_pnl", "总盈亏", 9),
                       ("flip_rate", "翻转率", 8)]))

    print(section("5  赔付敏感度（对应平台降赔或手续费）"))
    rows = scan_payout(trades, [0.80, 0.78, 0.76, 0.74, 0.72, 0.70], seed=41)
    print(table(rows, [("label", "赔付", 12), ("win_pct", "胜率%", 8),
                       ("ev_per_trade", "每笔EV", 9), ("total_pnl", "总盈亏", 9)]))

    print(section("6  路径重采样：总盈亏的分布而非单点"))
    fr = Friction(strike_noise_bp=0.5, latency_ms=300.0, vol_bp_per_s=8.0,
                  payout_delta=-0.02, no_fill_prob=0.08)
    bs = bootstrapped_pnl(trades, fr, rounds=400, seed=5)
    print(f"p05 {bs['p05']:+.2f}   p50 {bs['p50']:+.2f}   p95 {bs['p95']:+.2f}   均值 {bs['mean']:+.2f}")
    print("若 p05 与 p95 跨过 0，说明这份结果的方向本身还不确定。")

    os.makedirs(OUT, exist_ok=True)
    write_csv(rows, os.path.join(OUT, "payout_scan.csv"))
    print(section("7  已写出"))
    print(os.path.join(OUT, "payout_scan.csv"))


if __name__ == "__main__":
    main()
