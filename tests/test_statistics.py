"""Unit tests for statistical confidence intervals, exact tests, and Exp 5 metrics."""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "analysis"))

import statistical_analysis as sa  # noqa: E402


class TestStatistics(unittest.TestCase):
    def test_wilson_ci_bounds_and_edges(self) -> None:
        lo0, hi0 = sa.wilson_ci(0, 22)
        self.assertEqual(lo0, 0.0)
        self.assertGreater(hi0, 0.10)
        self.assertLess(hi0, 0.20)

        lo1, hi1 = sa.wilson_ci(22, 22)
        self.assertGreater(lo1, 0.80)
        self.assertEqual(hi1, 1.0)

        lo, hi = sa.wilson_ci(14, 22)
        self.assertLess(lo, 14 / 22)
        self.assertGreater(hi, 14 / 22)

    def test_fisher_exact_and_mcnemar_known_values(self) -> None:
        # Exp 5 long stalls: V3 0/22 vs V0 6/23 -> p = 0.0216
        p_stall = sa.fisher_exact_two_sided(0, 22, 6, 17)
        self.assertAlmostEqual(p_stall, 0.0216, places=3)
        self.assertLess(p_stall, 0.05)

        # McNemar exact for b=5, c=1 -> 2 * (C(6,0)+C(6,1)) / 64 = 14/64 = 0.21875
        self.assertAlmostEqual(sa.mcnemar_exact_two_sided(5, 1), 0.21875, places=6)
        self.assertEqual(sa.mcnemar_exact_two_sided(0, 0), 1.0)

    def test_exp5_reproducible_summary_numbers(self) -> None:
        res = sa.build_all_benchmarks()
        m = res["metrics"]
        self.assertEqual(m["grasp_success"]["v3"]["k"], 17)
        self.assertEqual(m["grasp_success"]["v0"]["k"], 15)
        self.assertEqual(m["box_in_success"]["v3"]["k"], 14)
        self.assertEqual(m["box_in_success"]["v0"]["k"], 12)
        # Conditional placement: 14/17 (82.4%) vs 12/15 (80.0%)
        cp = m["conditional_placement"]
        self.assertEqual((cp["v3"]["k"], cp["v3"]["n"]), (14, 17))
        self.assertEqual((cp["v0"]["k"], cp["v0"]["n"]), (12, 15))
        self.assertAlmostEqual(cp["v3"]["rate"], 14 / 17, places=3)
        self.assertAlmostEqual(cp["v0"]["rate"], 12 / 15, places=3)
        # Unified median startup speedup: 20.0 / 8.0 = 2.5x
        st = res["startup_latency"]
        self.assertEqual(st["v0"]["median_steps"], 20.0)
        self.assertEqual(st["v3"]["median_steps"], 8.0)
        self.assertEqual(st["median_speedup_x"], 2.5)
        self.assertLess(st["mann_whitney_p"], 0.001)

    def test_exp8_9_three_model_reproducible_numbers(self) -> None:
        res = sa.build_exp8_9_benchmark()
        self.assertEqual(res["total_clean_trials"], 78)
        self.assertEqual(res["core_4case_trials"], 69)
        self.assertEqual(res["custom_lang_trials"], 9)
        ov = res["overall"]
        self.assertEqual((ov["temp12"]["box_ok"], ov["temp12"]["n"]), (15, 22))
        self.assertEqual((ov["v3"]["box_ok"], ov["v3"]["n"]), (10, 22))
        self.assertEqual((ov["frozen"]["box_ok"], ov["frozen"]["n"]), (4, 25))
        self.assertEqual(ov["temp12"]["cond_place_pct"], 100.0)
        self.assertLess(res["comparisons"]["temp12_vs_frozen"]["box_ok"]["fisher_p"], 0.001)
        self.assertAlmostEqual(res["frozen_object_asymmetry"]["target_fisher_p"], 0.01491, places=4)


if __name__ == "__main__":
    unittest.main()
