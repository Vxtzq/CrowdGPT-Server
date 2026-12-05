"""Regression tests for critical training and aggregation bug fixes in CrowdGPT-Server.

Runs with stdlib + numpy (no torch required), so CI and lightweight local
environments always execute these checks.
"""
from __future__ import annotations

import ast
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import outer_step  # noqa: E402


class OuterStepMomentumRegressionTests(unittest.TestCase):
    """Pin down true DiLoCo Nesterov and Heavy-ball velocity recurrence."""

    def _run_streaming(self, deltas, *, lr: float, momentum: float, nesterov: bool):
        w = np.zeros_like(deltas[0], dtype=np.float64)
        v = np.zeros_like(deltas[0], dtype=np.float64)
        for d in deltas:
            s = outer_step.streaming_scales(lr=lr, momentum=momentum, nesterov=nesterov)
            w = w + s["carry"] * v
            v = v * s["decay"]
            w = w + s["weight"] * d
            v = v + s["buffer"] * d
        return w, v

    def _run_reference_sgd(self, deltas, *, lr: float, momentum: float, nesterov: bool):
        """Canonical PyTorch SGD(lr, momentum, nesterov) with grad = -delta."""
        w = np.zeros_like(deltas[0], dtype=np.float64)
        v = np.zeros_like(deltas[0], dtype=np.float64)
        for d in deltas:
            g = -d
            v = momentum * v + g
            step = (g + momentum * v) if nesterov else v
            w = w - lr * step
        return w, v

    def test_streaming_matches_reference_nesterov_over_many_steps(self):
        rng = np.random.default_rng(7)
        deltas = [rng.standard_normal(32) for _ in range(15)]
        w_got, v_got = self._run_streaming(deltas, lr=0.7, momentum=0.9, nesterov=True)
        w_ref, v_ref = self._run_reference_sgd(deltas, lr=0.7, momentum=0.9, nesterov=True)
        np.testing.assert_allclose(w_got, w_ref, atol=1e-10)
        np.testing.assert_allclose(v_got, v_ref, atol=1e-10)

    def test_streaming_matches_reference_heavy_ball_over_many_steps(self):
        rng = np.random.default_rng(8)
        deltas = [rng.standard_normal(32) for _ in range(15)]
        w_got, v_got = self._run_streaming(deltas, lr=0.5, momentum=0.9, nesterov=False)
        w_ref, v_ref = self._run_reference_sgd(deltas, lr=0.5, momentum=0.9, nesterov=False)
        np.testing.assert_allclose(w_got, w_ref, atol=1e-10)
        np.testing.assert_allclose(v_got, v_ref, atol=1e-10)

    def test_nesterov_step_matches_streaming(self):
        rng = np.random.default_rng(9)
        deltas = [rng.standard_normal(16) for _ in range(10)]
        w = np.zeros(16, dtype=np.float64)
        vel = None
        for d in deltas:
            w, vel = outer_step.nesterov_step(w, -d, vel, lr=0.7, momentum=0.9, nesterov=True)
        w_stream, v_stream = self._run_streaming(deltas, lr=0.7, momentum=0.9, nesterov=True)
        np.testing.assert_allclose(w, w_stream, atol=1e-10)
        np.testing.assert_allclose(vel, v_stream, atol=1e-10)

    def test_steady_gradient_accelerates_instead_of_telescoping_to_fedavg(self):
        deltas = [np.ones(4, dtype=np.float64) for _ in range(20)]
        w_mom, _ = self._run_streaming(deltas, lr=0.7, momentum=0.9, nesterov=True)
        w_plain, _ = self._run_streaming(deltas, lr=0.7, momentum=0.0, nesterov=True)
        # Plain FedAvg moves 20 * 0.7 = 14.0; true Nesterov with beta=0.9 compounds > 6x.
        self.assertAlmostEqual(float(w_plain[0]), 14.0, places=6)
        self.assertGreater(float(w_mom[0]), 6.0 * float(w_plain[0]))


class DenseToSparseTieBreakTests(unittest.TestCase):
    """Verify strictly larger magnitudes beat earlier-index bf16 threshold ties."""

    def test_tie_breaking_keeps_strictly_larger_late_indices(self):
        # Construct uint16 bf16 magnitudes: many entries equal to 0x3F80 (1.0) at low
        # indices (like wte), plus strictly larger 0x4000 (2.0) entries at high indices.
        mag = np.full(100, 0x3F80, dtype=np.uint16)
        mag[90:95] = 0x4000
        k = 10
        probe = mag.copy()
        probe.partition(probe.size - k)
        thr = probe[probe.size - k]
        gt = np.flatnonzero(mag > thr)
        if gt.size < k:
            eq = np.flatnonzero(mag == thr)[:k - gt.size]
            keep = np.union1d(gt, eq)
        else:
            keep = gt[:k]
        self.assertEqual(keep.size, k)
        # All five strictly larger entries (90..94) must be kept.
        for idx in range(90, 95):
            self.assertIn(idx, keep)
        self.assertTrue(bool(np.all(keep[1:] > keep[:-1])))


class ServerSourceContractTests(unittest.TestCase):
    """Verify critical fixes remain wired in server.py and tools/eval_local.py."""

    @classmethod
    def setUpClass(cls):
        cls.server_src = (REPO_ROOT / "server.py").read_text(encoding="utf-8")
        cls.eval_src = (REPO_ROOT / "tools" / "eval_local.py").read_text(encoding="utf-8")

    def test_server_py_parses_cleanly(self):
        ast.parse(self.server_src)
        ast.parse(self.eval_src)

    def test_outer_momentum_decays_velocity_instead_of_zeroing(self):
        self.assertIn('grad_buf.mul_(oscale["decay"])', self.server_src)
        self.assertNotIn("global_weights.add_(grad_buf, alpha=oscale[\"carry\"])\n            grad_buf.zero_()",
                         self.server_src)

    def test_clipped_deltas_update_delta_norm_metadata(self):
        self.assertGreaterEqual(
            self.server_src.count('delta_metadata["delta_norm"] = float(max_allowed)'),
            2,
            "Both sparse and dense upload clipping paths must update delta_norm",
        )

    def test_build_task_payload_includes_created_at(self):
        self.assertIn('"createdAt": _created_ms,', self.server_src)

    def test_pool_bf16_honors_env_var(self):
        self.assertNotIn("POOL_BF16 = False", self.server_src)
        self.assertIn('os.getenv("CROWDGPT_POOL_BF16"', self.server_src)

    def test_eval_local_loads_engram_weights(self):
        self.assertIn("engram_latest.bin", self.eval_src)
        self.assertIn("model.engram.table.weight.data.copy_", self.eval_src)


if __name__ == "__main__":
    unittest.main()
