"""Unit tests verifying zero train/val data leakage and anonymized public logs."""
from __future__ import annotations

import json
import math
import re
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
MANIFEST_PATH = REPO_ROOT / "training" / "configs" / "v3_ready_manifest.json"
EVAL_JSONL = REPO_ROOT / "evaluation_data" / "anonymized_results.jsonl"


def deterministic_stratified_split(episodes_per_task: dict[str, list[int]], eval_split: float = 0.11) -> tuple[list[int], list[int]]:
    """Exact deterministic episode-level split used in V3 training."""
    train_eps: list[int] = []
    eval_eps: list[int] = []
    for eps in episodes_per_task.values():
        n_eval = min(math.ceil(len(eps) * eval_split), len(eps) - 1)
        step = len(eps) / n_eval
        eval_set = {int(k * step) for k in range(n_eval)}
        i = 0
        while len(eval_set) < n_eval and i < len(eps):
            eval_set.add(i)
            i += 1
        train_eps.extend([eps[j] for j in range(len(eps)) if j not in eval_set])
        eval_eps.extend([eps[j] for j in sorted(eval_set)])
    return train_eps, eval_eps


class TestDataLeakage(unittest.TestCase):
    def test_episode_split_is_strictly_disjoint_and_matches_v3_manifest(self) -> None:
        manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
        # 196 balanced episodes: 98 bear + 98 snail
        ep_map = {"bear": list(range(0, 98)), "snail": list(range(98, 196))}
        train_eps, eval_eps = deterministic_stratified_split(ep_map, eval_split=0.11)
        self.assertEqual(len(train_eps), manifest["train_episodes"])
        self.assertEqual(len(eval_eps), manifest["validation_episodes"])
        self.assertEqual(len(set(train_eps) & set(eval_eps)), 0)
        self.assertEqual(len(set(train_eps) | set(eval_eps)), manifest["episodes"])

    def test_train_only_stats_are_invariant_to_val_outliers(self) -> None:
        rng = np.random.default_rng(42)
        ep_data = {ep: rng.normal(0.0, 20.0, size=(50, 6)) for ep in range(40)}
        train_eps, eval_eps = deterministic_stratified_split({"a": list(range(20)), "b": list(range(20, 40))}, 0.11)

        train_clean = np.vstack([ep_data[e] for e in train_eps])
        q_clean = np.quantile(train_clean, [0.02, 0.98], axis=0)

        # Corrupt every validation episode with huge +9999 outliers
        for e in eval_eps:
            ep_data[e][:] = 9999.0

        train_after = np.vstack([ep_data[e] for e in train_eps])
        q_after = np.quantile(train_after, [0.02, 0.98], axis=0)
        np.testing.assert_array_equal(q_clean, q_after)

        # Whereas leaky full-dataset stats would be severely shifted
        all_leaky = np.vstack([ep_data[e] for e in range(40)])
        q_leaky = np.quantile(all_leaky, [0.02, 0.98], axis=0)
        self.assertGreater(float(np.min(q_leaky[1] - q_clean[1])), 1000.0)

    def test_anonymized_eval_data_integrity_and_privacy(self) -> None:
        text = EVAL_JSONL.read_text(encoding="utf-8")
        for forbidden in [r"/Users/", r"root@", r"hf_[A-Za-z0-9]{10,}", r"\b\d{1,3}(?:\.\d{1,3}){3}\b"]:
            self.assertIsNone(re.search(forbidden, text, re.IGNORECASE), f"Forbidden pattern found: {forbidden}")
        rows = [json.loads(l) for l in text.splitlines() if l.strip()]
        self.assertEqual(len(rows), 176)
        ids = [r["trial_id"] for r in rows]
        self.assertEqual(len(set(ids)), 176)
        for r in rows:
            self.assertIn(r["score"], (0, 1, 2, 3))
            self.assertIsNotNone(r["startup_steps"])


if __name__ == "__main__":
    unittest.main()
