"""Tests for server-driven crossCheck.targetLr negotiation and SQLite persistence."""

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

REPO_ROOT = Path(__file__).resolve().parent.parent
SERVER_PATH = REPO_ROOT / "server.py"


def _load_orchestrator_scheduling():
    """Import StateStore and SchedulingService without requiring cryptography."""
    try:
        from orchestrator.scheduling import SchedulingService
        from orchestrator.state import StateStore

        return StateStore, SchedulingService
    except ModuleNotFoundError:
        orch_dir = REPO_ROOT / "orchestrator"
        pkg_name = "_orch_stdlib_test"
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(orch_dir)]
            sys.modules[pkg_name] = pkg
        loaded = {}
        for mod in ("domain", "state", "scheduling"):
            full = f"{pkg_name}.{mod}"
            if full in sys.modules:
                loaded[mod] = sys.modules[full]
                continue
            spec = importlib.util.spec_from_file_location(full, orch_dir / f"{mod}.py")
            module = importlib.util.module_from_spec(spec)
            sys.modules[full] = module
            spec.loader.exec_module(module)
            loaded[mod] = module
        return loaded["state"].StateStore, loaded["scheduling"].SchedulingService


def _load_pool_target_lr():
    """Extract _pool_target_lr from server.py without booting FastAPI."""
    src = SERVER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(SERVER_PATH))
    fn_src = None
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "_pool_target_lr":
            fn_src = ast.get_source_segment(src, node)
            break
    assert fn_src is not None, "_pool_target_lr not found in server.py"
    ns = {
        "math": math,
        "LEGACY_CLIENT_LR": 1e-4,
        "MAX_TARGET_LR": 1e-2,
        "MAX_TARGET_WARMUP_STEPS": 32,
        "CROSS_CHECK": {"TARGET_LR": 1e-4, "TARGET_WARMUP_STEPS": 10},
        "client_hardware": {},
    }
    exec(fn_src, ns)
    return ns["_pool_target_lr"], ns


class PoolTargetLrTests(unittest.TestCase):
    def test_default_returns_legacy_lr_regardless_of_capability(self):
        fn, ns = _load_pool_target_lr()
        ns["CROSS_CHECK"]["TARGET_LR"] = 1e-4
        ns["client_hardware"]["c1"] = {"supports_target_lr": False}
        ns["client_hardware"]["c2"] = {"supports_target_lr": True}
        self.assertAlmostEqual(fn({"clients": ["c1", "c2"]}), 1e-4)

    def test_all_capable_members_receive_configured_target_lr(self):
        fn, ns = _load_pool_target_lr()
        ns["CROSS_CHECK"]["TARGET_LR"] = 2e-4
        ns["client_hardware"]["c1"] = {"supports_target_lr": True, "supports_target_warmup": True}
        ns["client_hardware"]["c2"] = {"supports_target_lr": True, "supports_target_warmup": True}
        self.assertAlmostEqual(fn({"clients": ["c1", "c2"]}), 2e-4)
        # Power-solo capable client also receives configured LR
        self.assertAlmostEqual(fn({"clients": ["c1"], "power": True}), 2e-4)

    def test_mixed_cohort_falls_back_to_legacy_lr(self):
        fn, ns = _load_pool_target_lr()
        ns["CROSS_CHECK"]["TARGET_LR"] = 2e-4
        ns["client_hardware"]["new_peer"] = {"supports_target_lr": True}
        ns["client_hardware"]["old_peer"] = {"supports_target_lr": False}
        self.assertAlmostEqual(fn({"clients": ["new_peer", "old_peer"]}), 1e-4)

    def test_unknown_or_empty_clients_fall_back_safely(self):
        fn, ns = _load_pool_target_lr()
        ns["CROSS_CHECK"]["TARGET_LR"] = 2e-4
        self.assertAlmostEqual(fn({"clients": ["missing_client"]}), 1e-4)
        self.assertAlmostEqual(fn({"clients": []}), 1e-4)

    def test_invalid_configured_lr_is_clamped_to_legacy(self):
        fn, ns = _load_pool_target_lr()
        ns["client_hardware"]["c1"] = {"supports_target_lr": True}
        for bad in (0.0, -1e-4, float("nan"), float("inf"), 0.5):
            ns["CROSS_CHECK"]["TARGET_LR"] = bad
            self.assertAlmostEqual(fn({"clients": ["c1"]}), 1e-4)


class TargetLrPersistenceTests(unittest.TestCase):
    def test_activate_pool_persists_and_restores_target_lr(self):
        StateStore, SchedulingService = _load_orchestrator_scheduling()
        with tempfile.TemporaryDirectory() as tmp:
            store = StateStore(Path(tmp) / "orch.db")
            try:
                sched = SchedulingService(store)
                sched.create_pool("p1", 42, "c1", ("CUDA", 2, "bf16", "adamw_fp32"))
                sched.activate_pool(
                    "p1",
                    chunk_idx=7,
                    task_id="round_42_p1",
                    target_seed=123,
                    target_autocast="bf16",
                    target_optimizer="adamw_fp32",
                    target_steps=500,
                    target_lr=2e-4,
                )
                pv = sched.get_pool("p1")
                self.assertIsNotNone(pv)
                self.assertAlmostEqual(pv.target_lr, 2e-4)
            finally:
                store.close()

    def test_existing_db_without_target_lr_column_migrates_cleanly(self):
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
                self.assertIsNone(pv.target_lr)
            finally:
                store.close()


class ServerTargetLrContractTests(unittest.TestCase):
    def test_server_parses_and_wires_target_lr(self):
        src = SERVER_PATH.read_text(encoding="utf-8")
        ast.parse(src, filename=str(SERVER_PATH))
        self.assertIn("CROWDGPT_TARGET_LR", src)
        self.assertIn("X-Client-Target-Lr", src)
        self.assertIn('"targetLr": pool.get("target_lr")', src)
        self.assertIn("def _pool_target_lr(", src)
        # Ensure recent RAM fix remains intact
        self.assertIn("CROWDGPT_MALLOC_TUNE", src)
        self.assertIn("def _save_flat_safetensors_torch(", src)


if __name__ == "__main__":
    unittest.main()
