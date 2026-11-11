"""自检用例：python -m unittest discover -s tests -v"""

import math
import random
import unittest

from friction_lab import Friction, Trade, settle, summarize
from friction_lab.power import (breakeven_winrate, expected_value,
                                required_n, verdict, wilson_ci)
from friction_lab.settle import settle_path


class TestPower(unittest.TestCase):
    def test_breakeven_matches_definition(self):
        self.assertAlmostEqual(breakeven_winrate(0.8), 1 / 1.8, places=9)
        self.assertAlmostEqual(breakeven_winrate(0.0), 1.0, places=9)

    def test_ev_zero_at_breakeven(self):
        b = 0.78
        self.assertAlmostEqual(expected_value(breakeven_winrate(b), b), 0.0, places=12)

    def test_ev_negative_below_breakeven(self):
        b = 0.8
        self.assertLess(expected_value(0.50, b), 0.0)

    def test_wilson_contains_point_estimate(self):
        lo, hi = wilson_ci(249, 448)
        self.assertLess(lo, 249 / 448)
        self.assertGreater(hi, 249 / 448)

    def test_wilson_interval_narrows_with_n(self):
        w_small = wilson_ci(556, 1000)[1] - wilson_ci(556, 1000)[0]
        w_big = wilson_ci(5560, 10000)[1] - wilson_ci(5560, 10000)[0]
        self.assertLess(w_big, w_small)

    def test_required_n_shrinks_with_bigger_effect(self):
        small = required_n(0.5618, 0.5718)
        big = required_n(0.5618, 0.6018)
        self.assertLess(big, small)

    def test_verdict_calls_insufficient_sample(self):
        # 工作总结里的真实数字：448 笔 249 胜，赔付 0.78
        v = verdict(249, 448, 0.78)
        self.assertEqual(v["call"], "样本不足，无法判断")


class TestSettle(unittest.TestCase):
    def _trade(self, ret_bp, side="up", b=0.8, stake=1.0):
        return Trade("t", side, ret_bp, 100000.0, stake, b)

    def test_no_friction_reproduces_outcome(self):
        rng = random.Random(0)
        out = settle(self._trade(5.0), Friction(), rng)
        self.assertTrue(out.win)
        self.assertAlmostEqual(out.pnl, 0.8)
        self.assertFalse(out.flipped)

    def test_down_bet_wins_on_fall(self):
        rng = random.Random(0)
        out = settle(self._trade(-5.0, side="down"), Friction(), rng)
        self.assertTrue(out.win)

    def test_large_noise_flips_zero_edge_trades_half_the_time(self):
        # edge 恰为 0 时，噪声应把结果打散到约 50%
        trades = [self._trade(0.0) for _ in range(4000)]
        outs = settle_path(trades, Friction(strike_noise_bp=1.0), seed=1)
        wins = sum(o.win for o in outs)
        self.assertAlmostEqual(wins / len(outs), 0.5, delta=0.03)

    def test_no_fill_excluded_from_pnl(self):
        fr = Friction(no_fill_prob=1.0)
        outs = settle_path([self._trade(5.0)], fr, seed=2)
        self.assertFalse(outs[0].filled)
        self.assertEqual(outs[0].pnl, 0.0)

    def test_payout_delta_reduces_pnl(self):
        a = summarize([self._trade(5.0)], Friction(), label="a")
        b = summarize([self._trade(5.0)], Friction(payout_delta=-0.05), label="b")
        self.assertLess(b.total_pnl, a.total_pnl)

    def test_capacity_ratio_scales_pnl(self):
        a = summarize([self._trade(5.0)], Friction(), label="a")
        b = summarize([self._trade(5.0)], Friction(capacity_ratio=0.5), label="b")
        self.assertAlmostEqual(b.total_pnl, a.total_pnl * 0.5)


if __name__ == "__main__":
    unittest.main()
