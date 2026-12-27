"""Tests for server-driven per-pool LR warmup (targetWarmupSteps) and 2e-4 safety gating."""

from __future__ import annotations

import ast
import importlib.util
import math
import sqlite3
import sys
import tempfile
import types
import unittest
from pathlib import Path

from server_source import SERVER_PY as SERVER_PATH


def _load_orchestrator_scheduling():
    from crowdgpt_server.orchestrator.scheduling import SchedulingService
    from crowdgpt_server.orchestrator.state import StateStore

    return StateStore, SchedulingService


def _load_pool_lr_and_warmup():
    src = SERVER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(SERVER_PATH))
    ns = {
        "math": math,
        "LEGACY_CLIENT_LR": 1e-4,
        "MAX_TARGET_LR": 1e-2,
        "DEFAULT_TARGET_WARMUP_STEPS": 10,
        "MAX_TARGET_WARMUP_STEPS": 32,
        "CROSS_CHECK": {"TARGET_LR": 1e-4, "TARGET_WARMUP_STEPS": 10},
        "client_hardware": {},
    }
    for name in ("_pool_target_warmup_steps", "_pool_target_lr"):
        fn_src = None
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name == name:
                fn_src = ast.get_source_segment(src, node)
                break
        assert fn_src is not None, f"{name} not found in server.py"
        exec(fn_src, ns)
    return ns["_pool_target_warmup_steps"], ns["_pool_target_lr"], ns


class PoolTargetWarmupTests(unittest.TestCase):
    def test_all_capable_members_receive_warmup_and_raised_lr(self):
        warmup_fn, lr_fn, ns = _load_pool_lr_and_warmup()
        ns["CROSS_CHECK"]["TARGET_LR"] = 2e-4
        ns["CROSS_CHECK"]["TARGET_WARMUP_STEPS"] = 10
        ns["client_hardware"]["c1"] = {"supports_target_lr": True, "supports_target_warmup": True}
        ns["client_hardware"]["c2"] = {"supports_target_lr": True, "supports_target_warmup": True}
        pool = {"clients": ["c1", "c2"]}
        self.assertEqual(warmup_fn(pool), 10)
        self.assertAlmostEqual(lr_fn(pool), 2e-4)

    def test_v422_client_without_warmup_held_at_legacy_lr_to_prevent_step1_spike(self):
        warmup_fn, lr_fn, ns = _load_pool_lr_and_warmup()
        ns["CROSS_CHECK"]["TARGET_LR"] = 2e-4
        ns["CROSS_CHECK"]["TARGET_WARMUP_STEPS"] = 10
        # 4.22 supports targetLr but NOT targetWarmupSteps
        ns["client_hardware"]["v422"] = {"supports_target_lr": True, "supports_target_warmup": False}
        ns["client_hardware"]["v423"] = {"supports_target_lr": True, "supports_target_warmup": True}
        self.assertEqual(warmup_fn({"clients": ["v422", "v423"]}), 0)
        self.assertAlmostEqual(lr_fn({"clients": ["v422", "v423"]}), 1e-4)
        self.assertEqual(warmup_fn({"clients": ["v422"]}), 0)
        self.assertAlmostEqual(lr_fn({"clients": ["v422"]}), 1e-4)

    def test_zero_warmup_unconditionally_blocks_raised_lr(self):
        warmup_fn, lr_fn, ns = _load_pool_lr_and_warmup()
        ns["CROSS_CHECK"]["TARGET_LR"] = 2e-4
        ns["CROSS_CHECK"]["TARGET_WARMUP_STEPS"] = 0
        ns["client_hardware"]["v423"] = {"supports_target_lr": True, "supports_target_warmup": True}
        self.assertEqual(warmup_fn({"clients": ["v423"]}), 0)
        # Unconditional guard: never allow >1e-4 without warmup
        self.assertAlmostEqual(lr_fn({"clients": ["v423"]}), 1e-4)

    def test_out_of_range_warmup_clamped_safely(self):
        warmup_fn, lr_fn, ns = _load_pool_lr_and_warmup()
        ns["CROSS_CHECK"]["TARGET_LR"] = 2e-4
        ns["client_hardware"]["c1"] = {"supports_target_lr": True, "supports_target_warmup": True}
        for bad in (-5, 0, 33, 9999):
            ns["CROSS_CHECK"]["TARGET_WARMUP_STEPS"] = bad
            self.assertEqual(warmup_fn({"clients": ["c1"]}), 0)
            self.assertAlmostEqual(lr_fn({"clients": ["c1"]}), 1e-4)

    def test_short_pools_scale_warmup_proportionally_with_floor_two(self):
        warmup_fn, lr_fn, ns = _load_pool_lr_and_warmup()
        ns["CROSS_CHECK"]["TARGET_LR"] = 4e-4
        ns["CROSS_CHECK"]["TARGET_WARMUP_STEPS"] = 10
        ns["CROSS_CHECK"]["TARGET_ACCUM_STEPS"] = 8
        ns["client_hardware"]["c1"] = {"supports_target_lr": True, "supports_target_warmup": True}
        ns["client_hardware"]["c2"] = {"supports_target_lr": True, "supports_target_warmup": True}
        # Micro-steps -> opt_steps = steps // 8 -> min(10, max(2, opt_steps // 4))
        expected = {
            16: 2,    # 2 opt steps -> floor 2 (step 0 damped 0.5x, step 1 full 1.0x)
            32: 2,    # 4 opt steps -> 2
            64: 2,    # 8 opt steps -> 2
            80: 2,    # 10 opt steps -> 2 (previously 100% warmup!)
            96: 3,    # 12 opt steps -> 3
            128: 4,   # 16 opt steps -> 4
            184: 5,   # 23 opt steps -> 5
            256: 8,   # 32 opt steps -> 8
            320: 10,  # 40 opt steps -> full configured 10
            500: 10,  # 62 opt steps -> full configured 10
        }
        for micro_steps, want in expected.items():
            pool = {"clients": ["c1", "c2"], "target_steps": micro_steps}
            self.assertEqual(warmup_fn(pool), want, f"micro_steps={micro_steps}")
            self.assertEqual(warmup_fn({"clients": ["c1", "c2"]}, target_steps=micro_steps), want)
            # Short pools still keep full target LR because warmup >= 2 > 0
            self.assertAlmostEqual(lr_fn(pool), 4e-4)

    def test_short_pool_cap_never_exceeds_configured_warmup(self):
        warmup_fn, _lr_fn, ns = _load_pool_lr_and_warmup()
        ns["CROSS_CHECK"]["TARGET_WARMUP_STEPS"] = 1
        ns["CROSS_CHECK"]["TARGET_ACCUM_STEPS"] = 8
        ns["client_hardware"]["c1"] = {"supports_target_lr": True, "supports_target_warmup": True}
        self.assertEqual(warmup_fn({"clients": ["c1"], "target_steps": 16}), 1)
        self.assertEqual(warmup_fn({"clients": ["c1"], "target_steps": 500}), 1)


class TargetWarmupPersistenceTests(unittest.TestCase):
    def test_activate_pool_persists_target_warmup_steps(self):
        StateStore, SchedulingService = _load_orchestrator_scheduling()
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "orch.db")
            try:
                sched = SchedulingService(store)
                sched.create_pool("p1", 50, "c1", ("CUDA", 2, "bf16", "adamw_fp32"))
                sched.activate_pool(
                    "p1",
                    chunk_idx=3,
                    task_id="round_50_p1",
                    target_seed=99,
                    target_autocast="bf16",
                    target_optimizer="adamw_fp32",
                    target_steps=500,
                    target_lr=2e-4,
                    target_warmup_steps=10,
                )
                pv = sched.get_pool("p1")
                self.assertEqual(pv.target_warmup_steps, 10)
                self.assertAlmostEqual(pv.target_lr, 2e-4)
            finally:
                store.close()

    def test_existing_db_without_target_warmup_steps_migrates_cleanly(self):
        StateStore, SchedulingService = _load_orchestrator_scheduling()
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "legacy.db"
            conn = sqlite3.connect(str(db_path))
            conn.executescript(
                """
                CREATE TABLE pools (
                    pool_id TEXT PRIMARY KEY,
                    round INTEGER NOT NULL,
                    status TEXT NOT NULL,
                    hardware_sig TEXT NOT NULL DEFAULT '[]',
                    created_at REAL NOT NULL,
                    last_activity REAL NOT NULL,
                    activated_at REAL,
                    chunk_idx INTEGER,
                    task_id TEXT,
                    target_seed INTEGER,
                    target_autocast TEXT,
                    target_optimizer TEXT,
                    target_steps INTEGER,
                    target_lr REAL,
                    power INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                );
                INSERT INTO pools(pool_id, round, status, created_at, last_activity, updated_at)
                VALUES ('old_pool', 1, 'training', 1.0, 1.0, 1.0);
                """
            )
            conn.commit()
            conn.close()

            store = StateStore(db_path)
            try:
                sched = SchedulingService(store)
                pv = sched.get_pool("old_pool")
                self.assertIsNotNone(pv)
                self.assertIsNone(pv.target_warmup_steps)
            finally:
                store.close()


class ServerWarmupContractTests(unittest.TestCase):
    def test_server_wires_warmup_and_drops_dead_fl_config_target_lr(self):
        src = SERVER_PATH.read_text(encoding="utf-8")
        ast.parse(src, filename=str(SERVER_PATH))
        self.assertIn("CROWDGPT_TARGET_WARMUP_STEPS", src)
        self.assertIn("X-Client-Target-Warmup", src)
        self.assertIn('"targetWarmupSteps":', src)
        self.assertIn("def _pool_target_warmup_steps(", src)
        # Configure the peak once from the active model and operator override.
        self.assertNotIn('"TARGET_LR":2e-4', src)
        self.assertIn('"TARGET_LR": _configured_target_lr(MODEL_VERSION)', src)
        self.assertRegex(src, r"CROWDGPT_OUTER_MOMENTUM\s*=\s*0\.[5-8]\d*")
        self.assertIn("LEGACY_CLIENT_LR = 1e-4", src)
        self.assertIn("MAX_TARGET_WARMUP_STEPS = 32", src)
        self.assertIn("X-Client-Compiled", src)

    def test_compiled_vs_eager_matchmaking_separates_strictly_and_allows_fallback(self):
        src = SERVER_PATH.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(SERVER_PATH))
        ns = {"POOL_BF16": "arch"}
        for name in ("_pools_compatible",):
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name == name:
                    exec(ast.get_source_segment(src, node), ns)
        compat = ns["_pools_compatible"]
        sig_comp = ("CUDA", 2, "bf16", "adamw_fp32", "ada", "4090", "8.9", True, True)
        sig_eager = ("CUDA", 2, "bf16", "adamw_fp32", "ada", "4090", "8.9", True, False)
        sig_legacy = ("CUDA", 2, "bf16", "adamw_fp32", "ada", "4090", "8.9", True)
        self.assertTrue(compat(sig_comp, sig_comp))
        self.assertTrue(compat(sig_eager, sig_eager))
        self.assertFalse(compat(sig_comp, sig_eager, allow_fallback=False))
        self.assertTrue(compat(sig_comp, sig_eager, allow_fallback=True))
        # Legacy 8-tuple signatures remain compatible with both
        self.assertTrue(compat(sig_legacy, sig_comp))
        self.assertTrue(compat(sig_comp, sig_legacy))


if __name__ == "__main__":
    unittest.main()
