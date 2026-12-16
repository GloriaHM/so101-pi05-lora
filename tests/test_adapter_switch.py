"""Unit tests for single-base multi-LoRA switching isolation and reversibility (Gates B/D/E)."""
from __future__ import annotations

import hashlib
import unittest
from dataclasses import dataclass

import numpy as np


@dataclass
class MockLoRASlot:
    name: str
    lora_A: np.ndarray
    lora_B: np.ndarray
    q_lo: np.ndarray
    q_hi: np.ndarray

    @property
    def sha256(self) -> str:
        h = hashlib.sha256()
        h.update(self.lora_A.tobytes())
        h.update(self.lora_B.tobytes())
        return h.hexdigest()[:16]


class MockMultiLoRAPolicy:
    """CPU-only structural mirror of serving/multi_lora_ab_server.py slot switching contract."""

    def __init__(self, base_weight: np.ndarray, slots: dict[str, MockLoRASlot]) -> None:
        self.base_weight = base_weight.copy()
        self.slots = slots
        self.active_slot = next(iter(slots))

    def switch(self, slot_name: str) -> str:
        if slot_name not in self.slots:
            raise KeyError(f"Unknown slot: {slot_name}")
        self.active_slot = slot_name
        return self.slots[slot_name].sha256

    def infer(self, state_deg: np.ndarray, seed: int = 42) -> tuple[np.ndarray, str]:
        slot = self.slots[self.active_slot]
        # Independent per-slot PRE normalizer
        norm_s = 2.0 * (state_deg - slot.q_lo) / (slot.q_hi - slot.q_lo) - 1.0
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, 0.05, size=norm_s.shape)
        w_eff = self.base_weight + slot.lora_B @ slot.lora_A
        pred_norm = np.tanh((norm_s + noise) @ w_eff.T)
        # Independent per-slot POST unnormalizer
        pred_deg = 0.5 * (pred_norm + 1.0) * (slot.q_hi - slot.q_lo) + slot.q_lo
        return pred_deg, slot.sha256


class TestAdapterSwitch(unittest.TestCase):
    def setUp(self) -> None:
        rng = np.random.default_rng(0)
        base = rng.normal(0.0, 0.4, size=(6, 6))
        self.slot_v0 = MockLoRASlot(
            name="v0",
            lora_A=rng.normal(0.0, 0.2, size=(4, 6)),
            lora_B=rng.normal(0.0, 0.2, size=(6, 4)),
            q_lo=np.array([-11.28, -99.65, -1.50, -16.16, -15.91, 0.01]),
            q_hi=np.array([22.42, 20.68, 99.93, 73.64, 48.54, 53.01]),
        )
        self.slot_v3 = MockLoRASlot(
            name="v3",
            lora_A=rng.normal(0.0, 0.25, size=(4, 6)),
            lora_B=rng.normal(0.0, 0.25, size=(6, 4)),
            q_lo=np.array([-12.18, -99.41, -11.96, -12.15, -26.60, 0.00]),
            q_hi=np.array([22.12, 24.31, 99.00, 79.38, 63.90, 54.04]),
        )
        self.policy = MockMultiLoRAPolicy(base, {"v0": self.slot_v0, "v3": self.slot_v3})
        self.folded_state = np.array([0.0, -98.6, 98.6, 52.0, 0.0, 0.8])

    def test_gate_b_distinct_adapter_hashes(self) -> None:
        self.assertNotEqual(self.slot_v0.sha256, self.slot_v3.sha256)

    def test_gate_d_independent_normalizers_preserved_after_switches(self) -> None:
        v0_lo_before = self.slot_v0.q_lo.copy()
        v3_hi_before = self.slot_v3.q_hi.copy()
        for slot in ("v0", "v3", "v0", "v3"):
            self.policy.switch(slot)
            _ = self.policy.infer(self.folded_state, seed=42)
        np.testing.assert_array_equal(self.slot_v0.q_lo, v0_lo_before)
        np.testing.assert_array_equal(self.slot_v3.q_hi, v3_hi_before)
        self.assertGreater(float(np.max(np.abs(self.slot_v3.q_hi - self.slot_v0.q_hi))), 5.0)

    def test_gate_e_reversibility_and_distinct_policy_output(self) -> None:
        self.policy.switch("v0")
        out_v0_1, sha_v0_1 = self.policy.infer(self.folded_state, seed=42)

        self.policy.switch("v3")
        out_v3_1, sha_v3_1 = self.policy.infer(self.folded_state, seed=42)

        self.policy.switch("v0")
        out_v0_2, sha_v0_2 = self.policy.infer(self.folded_state, seed=42)

        self.policy.switch("v3")
        out_v3_2, sha_v3_2 = self.policy.infer(self.folded_state, seed=42)

        self.assertEqual(sha_v0_1, sha_v0_2)
        self.assertEqual(sha_v3_1, sha_v3_2)
        self.assertNotEqual(sha_v0_1, sha_v3_1)
        self.assertLess(float(np.max(np.abs(out_v0_2 - out_v0_1))), 1e-10)
        self.assertLess(float(np.max(np.abs(out_v3_2 - out_v3_1))), 1e-10)
        self.assertGreater(float(np.max(np.abs(out_v3_1 - out_v0_1))), 0.5)


if __name__ == "__main__":
    unittest.main()
