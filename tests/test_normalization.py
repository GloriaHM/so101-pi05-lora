"""Unit tests for train-only q02/q98 quantile normalization & manifest provenance."""
from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "training" / "configs" / "v3_ready_manifest.json"


def quantile_normalize(x: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
    """LeRobot-compatible QUANTILES mapping: [q_lo, q_hi] -> [-1, 1]."""
    denom = np.where((q_hi - q_lo) == 0, 1.0, q_hi - q_lo)
    return 2.0 * (x - q_lo) / denom - 1.0


def quantile_unnormalize(y: np.ndarray, q_lo: np.ndarray, q_hi: np.ndarray) -> np.ndarray:
    """Inverse QUANTILES mapping: [-1, 1] -> physical degrees."""
    return 0.5 * (y + 1.0) * (q_hi - q_lo) + q_lo


class TestQuantileNormalization(unittest.TestCase):
    def test_v3_manifest_q02_q98_metadata_and_bounds(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        self.assertEqual(manifest["quantile_percentiles_stored_in_q01_q99_keys"], [0.02, 0.98])
        self.assertIn("q01", manifest["quantile_stats_warning"])
        self.assertIn("q02/q98", manifest["quantile_stats_warning"])

        for lo_k, hi_k in [
            ("train_only_action_q02_stored_as_q01", "train_only_action_q98_stored_as_q99"),
            ("train_only_state_q02_stored_as_q01", "train_only_state_q98_stored_as_q99"),
        ]:
            lo = np.asarray(manifest[lo_k], dtype=float)
            hi = np.asarray(manifest[hi_k], dtype=float)
            self.assertEqual(lo.shape, (6,))
            self.assertEqual(hi.shape, (6,))
            self.assertTrue(np.all(hi > lo), f"Expected strict q98 > q02 for {lo_k}")

    def test_roundtrip_accuracy_on_real_v3_bounds(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        q_lo = np.asarray(manifest["train_only_action_q02_stored_as_q01"], dtype=float)
        q_hi = np.asarray(manifest["train_only_action_q98_stored_as_q99"], dtype=float)

        rng = np.random.default_rng(7)
        samples = rng.uniform(q_lo, q_hi, size=(200, 6))
        normed = quantile_normalize(samples, q_lo, q_hi)
        self.assertGreaterEqual(float(normed.min()), -1.0 - 1e-12)
        self.assertLessEqual(float(normed.max()), 1.0 + 1e-12)

        recovered = quantile_unnormalize(normed, q_lo, q_hi)
        self.assertLess(float(np.max(np.abs(recovered - samples))), 1e-10)

    def test_q02_q98_tighter_than_q01_q99_under_tail_outliers(self) -> None:
        rng = np.random.default_rng(123)
        core = rng.normal(loc=10.0, scale=15.0, size=(2000, 6))
        # Inject 1.5% rare extreme outliers (simulating rare edge grasps)
        core[:30] = 180.0
        q01, q02, q98, q99 = np.quantile(core, [0.01, 0.02, 0.98, 0.99], axis=0)
        span_01_99 = q99 - q01
        span_02_98 = q98 - q02
        self.assertTrue(np.all(span_02_98 < span_01_99))


if __name__ == "__main__":
    unittest.main()
