"""Regression tests for fractional-step DiLoCo outer momentum in online mode
and fixed-token DiLoCo outer step units (ONLINE_STEP_TOKENS).

Runs with stdlib + numpy only (no torch/fastapi/pytest required).
"""
from __future__ import annotations

import ast
import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import outer_step  # noqa: E402


def _sim_round(grads_per_step, *, lr=0.7, beta=0.9, nesterov=True):
    w = 0.0
    v = 0.0
    ws = []
    for g_pools in grads_per_step:
        s = -float(np.mean(g_pools))
        sc = outer_step.streaming_scales(lr=lr, momentum=beta, nesterov=nesterov, step_fraction=1.0)
        w += sc["carry"] * v
        v *= sc["decay"]
        w += sc["weight"] * s
        v += sc["buffer"] * s
        ws.append(w)
    return np.asarray(ws, dtype=np.float64)


def _sim_online(grads_per_step, *, lr=0.7, beta=0.9, nesterov=True, use_dt=True):
    w = 0.0
    v = 0.0
    ws = []
    for g_pools in grads_per_step:
        dt = 1.0 / len(g_pools)
        for g_pool in g_pools:
            sc = outer_step.streaming_scales(
                lr=lr,
                momentum=beta,
                nesterov=nesterov,
                step_fraction=(dt if use_dt else 1.0),
            )
            s = -dt * float(g_pool)
            w += sc["carry"] * v
            v *= sc["decay"]
            w += sc["weight"] * s
            v += sc["buffer"] * s
        ws.append(w)
    return np.asarray(ws, dtype=np.float64)


class FractionalOuterMomentumTests(unittest.TestCase):
    def test_unit_step_fraction_is_bit_identical_to_default(self):
        for nesterov in (True, False):
            for beta in (0.0, 0.5, 0.9, 0.95):
                s_def = outer_step.streaming_scales(lr=0.7, momentum=beta, nesterov=nesterov)
                s_one = outer_step.streaming_scales(lr=0.7, momentum=beta, nesterov=nesterov, step_fraction=1.0)
                self.assertEqual(s_def, s_one)

    def test_compounded_decay_matches_beta_across_any_subdivision(self):
        for beta in (0.8, 0.9, 0.95):
            for n in (5, 10, 50, 100):
                sc = outer_step.streaming_scales(lr=0.7, momentum=beta, step_fraction=1.0 / n)
                self.assertAlmostEqual(sc["decay"] ** n, beta, places=12)

    def test_constant_signal_matches_batched_diloco_without_round1_overshoot(self):
        const = [np.ones(100) for _ in range(20)]
        r_ref = _sim_round(const, lr=0.7, beta=0.9, nesterov=True)
        o_bug = _sim_online(const, lr=0.7, beta=0.9, nesterov=True, use_dt=False)
        o_fix = _sim_online(const, lr=0.7, beta=0.9, nesterov=True, use_dt=True)

        # Unscaled online mode overshoots round 1 by nearly 5x (-6.43 vs -1.33).
        self.assertGreater(abs(o_bug[0]) / abs(r_ref[0]), 4.0)
        # Fixed fractional-step online mode stays aligned on round 1 and after 20 steps.
        self.assertAlmostEqual(o_fix[0], r_ref[0], delta=0.35)
        self.assertAlmostEqual(o_fix[-1] / r_ref[-1], 1.0, delta=0.05)

    def test_noise_variance_matches_batched_diloco_and_beats_unscaled_online(self):
        rng = np.random.default_rng(42)
        noise = [rng.normal(0.0, 1.0, size=100) for _ in range(200)]
        r_ref = _sim_round(noise, lr=0.7, beta=0.9, nesterov=True)
        o_bug = _sim_online(noise, lr=0.7, beta=0.9, nesterov=True, use_dt=False)
        o_fix = _sim_online(noise, lr=0.7, beta=0.9, nesterov=True, use_dt=True)

        std_ref = float(np.std(np.diff(r_ref)))
        std_bug = float(np.std(np.diff(o_bug)))
        std_fix = float(np.std(np.diff(o_fix)))

        # Unscaled online amplifies noise >3x; fixed fractional-step matches round mode.
        self.assertGreater(std_bug / std_ref, 3.0)
        self.assertLess(abs(std_fix - std_ref) / std_ref, 0.15)
        self.assertLess(std_fix, std_bug * 0.35)

    def test_impulse_memory_horizon_persists_across_steps(self):
        imp = [np.zeros(100) for _ in range(15)]
        imp[0][0] = 100.0
        r_ref = _sim_round(imp, lr=0.7, beta=0.9, nesterov=True)
        o_fix = _sim_online(imp, lr=0.7, beta=0.9, nesterov=True, use_dt=True)
        # Impulse continues accelerating across rounds 0 -> 5 -> 14, matching round mode.
        self.assertGreater(abs(o_fix[5]), 2.0 * abs(o_fix[0]))
        self.assertAlmostEqual(o_fix[-1] / r_ref[-1], 1.0, delta=0.08)

    def test_heavy_ball_fractional_matches_batched_heavy_ball(self):
        const = [np.ones(20) for _ in range(20)]
        r_ref = _sim_round(const, lr=0.7, beta=0.9, nesterov=False)
        o_fix = _sim_online(const, lr=0.7, beta=0.9, nesterov=False, use_dt=True)
        # Continuous-time limit ratio is (1 - beta) / (-ln beta) ~= 0.949 plus ramp lag.
        self.assertAlmostEqual(o_fix[-1] / r_ref[-1], 1.0, delta=0.10)

    def test_edge_cases_are_finite_and_safe(self):
        for bad_dt in (0.0, -0.5, float("nan"), float("inf")):
            for beta in (0.0, 0.9):
                for nesterov in (True, False):
                    sc = outer_step.streaming_scales(
                        lr=0.7, momentum=beta, nesterov=nesterov, step_fraction=bad_dt
                    )
                    for k, v in sc.items():
                        self.assertTrue(math.isfinite(v), f"{k}={v} for dt={bad_dt}, beta={beta}")
        # beta == 0 with dt == 0 must not compute 0.0 ** 0.0 == 1.0 for decay.
        sc0 = outer_step.streaming_scales(lr=0.7, momentum=0.0, step_fraction=0.0)
        self.assertEqual(sc0["carry"], 0.0)
        self.assertEqual(sc0["decay"], 0.0)
        self.assertEqual(sc0["weight"], 0.7)


class ServerOnlineDilocoContractTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = (REPO_ROOT / "server.py").read_text(encoding="utf-8")
        cls.tree = ast.parse(cls.src)

    def _load_fn(self, names, ns):
        body = []
        for node in self.tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                body.append(node)
        exec(compile(ast.Module(body=body, type_ignores=[]), "server.py", "exec"), ns)
        return ns

    def test_server_parses_cleanly(self):
        ast.parse(self.src)

    def test_online_step_tokens_defaults_to_50m(self):
        self.assertIn('ONLINE_STEP_TOKENS = int(os.getenv("CROWDGPT_ONLINE_STEP_TOKENS", "50000000") or 0)', self.src)

    def test_streaming_scales_receives_step_fraction_with_fallback(self):
        self.assertIn("_outer_scales(lr=lr, momentum=mom, step_fraction=step_fraction)", self.src)
        self.assertIn("stepFraction=round(step_fraction, 4)", self.src)
        self.assertIn('outerDecay=round(oscale.get("decay", 0.0), 5)', self.src)

    def test_pool_verified_tokens_clamps_inflated_client_reports_to_server_budget(self):
        ns = self._load_fn(("_pool_token_count", "_pool_verified_tokens"), {
            "CROSS_CHECK": {"TARGET_BATCH_SIZE": 2, "TARGET_LOCAL_STEPS": 500},
            "MODEL_CONFIG": {"maxSeqLen": 2048},
            "_delta_metadata": lambda _p: {},
        })
        fn = ns["_pool_verified_tokens"]
        # 2 peers assigned 500 steps * bs 2 * seq 2048 = 2,048,000 unique tokens.
        # Even if clients inflate tokensProcessed 50x (100M each = 200M summed), clamped to 2,048,000!
        inflated = {"tokens": 200_000_000, "target_steps": 500, "target_bs": 2, "deltas": [("a", 0.5), ("b", 0.5)]}
        self.assertEqual(fn(inflated), 2_048_000)
        # Honest 2-peer pool reporting 2,048,000 each (= 4,096,000 summed) -> exact 2,048,000 unique tokens.
        honest = {"tokens": 4_096_000, "target_steps": 500, "target_bs": 2, "deltas": [("a", 0.5), ("b", 0.5)]}
        self.assertEqual(fn(honest), 2_048_000)
        # Partial early finish (250 steps reported = 1,024,000 each) still proportionally down-weights.
        partial = {"tokens": 2_048_000, "target_steps": 500, "target_bs": 2, "deltas": [("a", 0.5), ("b", 0.5)]}
        self.assertEqual(fn(partial), 1_024_000)
        # Multi-GPU / larger bs=8 solo pool assigned 1000 steps -> 16,384,000 unique tokens.
        solo = {"tokens": 16_384_000, "target_steps": 1000, "target_bs": 8, "deltas": [("a", 1.0)]}
        self.assertEqual(fn(solo), 16_384_000)
        # Zero/missing token report must NEVER be credited with full assigned tokens!
        zero = {"tokens": 0, "target_steps": 500, "target_bs": 2, "deltas": [("a", 1.0)]}
        self.assertEqual(fn(zero), 0)

    def test_outer_grad_buffer_auto_zeros_on_schedule_change_and_keeps_same_schedule(self):
        import gc
        import json
        import logging
        import os
        import tempfile
        from types import SimpleNamespace

        with tempfile.TemporaryDirectory() as tmp:
            mom_file = Path(tmp) / "outer_momentum.f32"
            meta_file = mom_file.with_suffix(".meta.json")
            # Pre-populate a legacy non-zero momentum buffer (no meta.json, simulating pre-PR deploy).
            stale = np.full(16, 42.0, dtype=np.float32)
            stale.tofile(mom_file)

            ns = self._load_fn(("outer_momentum", "_outer_momentum_config_sig", "_outer_grad_buffer"), {
                "os": os,
                "json": json,
                "np": np,
                "torch": SimpleNamespace(from_numpy=lambda a: a),
                "log": logging.getLogger("test_outer_buf"),
                "MODEL_SIZE": 16,
                "LEGACY_CLIENT_LR": 1e-4,
                "ONLINE_STEP_TOKENS": 50_000_000,
                "CROWDGPT_OUTER_MOMENTUM": 0.7,
                "CROSS_CHECK": {"TARGET_LR": 1e-4},
                "HARDEN": {"MIN_FREE_DISK_UPLOAD_BYTES": 0},
                "OUTER_MOMENTUM_FILE": mom_file,
                "_OUTER": {"grad": None},
                "_mem_guard": lambda *_a, **_kw: True,
                "_free_disk_bytes": lambda: 10**12,
                "_resolve_outer_momentum": outer_step.resolve_momentum,
            })

            # 1) Missing meta.json -> stale 2e-4/beta=0.9 buffer is automatically zeroed.
            buf = ns["_outer_grad_buffer"]()
            self.assertIsNotNone(buf)
            self.assertTrue(np.allclose(buf, 0.0))
            self.assertTrue(meta_file.exists())
            saved_meta = json.loads(meta_file.read_text(encoding="utf-8"))
            self.assertEqual(saved_meta, {"momentum": 0.7, "target_lr": 1e-4, "online_step_tokens": 50_000_000})

            # 2) Write velocity and simulate restart under the SAME schedule -> preserved!
            buf[:] = 3.5
            buf.flush()
            ns["_OUTER"]["grad"] = None
            del buf
            gc.collect()
            buf2 = ns["_outer_grad_buffer"]()
            self.assertTrue(np.allclose(buf2, 3.5))

            # 3) Change TARGET_LR and simulate restart -> auto-zeroed so stale velocity cannot overshoot!
            ns["_OUTER"]["grad"] = None
            del buf2
            gc.collect()
            ns["CROSS_CHECK"]["TARGET_LR"] = 2e-4
            buf3 = ns["_outer_grad_buffer"]()
            self.assertTrue(np.allclose(buf3, 0.0))
            self.assertEqual(json.loads(meta_file.read_text(encoding="utf-8"))["target_lr"], 2e-4)
            ns["_OUTER"]["grad"] = None
            del buf3
            gc.collect()

    def test_reload_checkpoint_unlinks_outer_momentum_file(self):
        fn = next(n for n in self.tree.body if isinstance(n, ast.FunctionDef) and n.name == "reload_checkpoint")
        src = ast.unparse(fn)
        self.assertIn("_OUTER.update(grad=None, rounds=0)", src)
        self.assertIn("OUTER_MOMENTUM_FILE.unlink()", src)


if __name__ == "__main__":
    unittest.main()
