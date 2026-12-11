"""Regression tests for:
1. Online/round aggregation in-flight delta protection against `_cleanup_tick` / `_sweep_orphans`
   (prevents 60s cleanup from unlinking >30-min-old Peer-1 deltas while queued behind `_apply_lock`).
2. Decoupled `wte` outer momentum (`CROWDGPT_WTE_OUTER_MOMENTUM=0.0`, trunk `CROWDGPT_OUTER_MOMENTUM=0.7`)
   and updated `CROWDGPT_SPARSE_FRAC` default (`0.0625`).
"""

import ast
import json
import logging
import math
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional
from unittest import mock

import numpy as np

SERVER_DIR = Path(__file__).resolve().parents[1]
SERVER_PY = SERVER_DIR / "server.py"
SOURCE = SERVER_PY.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=str(SERVER_PY))

if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

import outer_step  # noqa: E402

try:
    import torch
    import krum_stream
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


def _load_server_funcs(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            node.decorator_list = []
            body.append(node)
    found = {n.name for n in body}
    missing = set(names) - found
    if missing:
        raise AssertionError(f"Missing functions in server.py: {sorted(missing)}")
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


def _write_sparse_delta_file(path: Path, model_size: int, idx: list, vals: list) -> Path:
    meta = json.dumps({
        "delta_norm": float(math.sqrt(sum(v * v for v in vals))),
        "tokensProcessed": 1000,
        "baseCodec": "sparse",
        "baseBytes": 12 + len(idx) * 6,
        "baseCount": len(idx),
    }).encode("utf-8")
    idx_bytes = np.asarray(idx, dtype=np.uint32).tobytes()
    val_bytes = torch.tensor(vals, dtype=torch.bfloat16).view(torch.int16).numpy().astype(np.uint16).tobytes()
    block = b"SPK1" + struct.pack("<II", len(idx), model_size) + idx_bytes + val_bytes
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(meta)))
        f.write(meta)
        f.write(block)
        f.write(struct.pack("<I", 0))
    return path


def _write_dense_delta_file(path: Path, vals: list) -> Path:
    meta = json.dumps({
        "delta_norm": float(math.sqrt(sum(v * v for v in vals))),
        "tokensProcessed": 1000,
    }).encode("utf-8")
    val_bytes = torch.tensor(vals, dtype=torch.bfloat16).view(torch.int16).numpy().astype(np.uint16).tobytes()
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(meta)))
        f.write(meta)
        f.write(val_bytes)
        f.write(struct.pack("<I", 0))
    return path


class InflightDeltaCleanupProtectionTests(unittest.TestCase):
    def _make_cleanup_ns(self, tmpdir: Path):
        log = logging.getLogger("test_inflight_cleanup")
        log.addHandler(logging.NullHandler())
        delta_dir = tmpdir / "pending_deltas"
        delta_dir.mkdir(exist_ok=True)
        work_tmp = tmpdir / "work_tmp"
        work_tmp.mkdir(exist_ok=True)
        ns = {
            "os": os, "gc": SimpleNamespace(collect=lambda: 0), "time": time,
            "threading": threading, "Path": Path, "Dict": Dict, "Optional": Optional,
            "log": log,
            "DELTA_TEMP_DIR": delta_dir,
            "WORK_TMP": work_tmp,
            "pool_lock": threading.Lock(),
            "shard_lock": threading.RLock(),
            "pools": {},
            "ready_pools": [],
            "_inflight_agg_deltas": {},
            "round_state": {"is_aggregating": False},
            "_auth_rate_lock": threading.Lock(),
            "_register_attempts": {}, "_login_attempts": {},
            "_reset_requests": {}, "_reset_attempts": {},
            "active_clients": {}, "_WAITERS": {},
            "client_hardware": {}, "client_last_submit": {},
            "blacklisted_subnets": {}, "banned_client_keys": {}, "banned_users": {},
            "db": {"tasks": {}, "shardMeta": {}, "pendingSubmissions": {}},
            "FL_CONFIG": {"IP_TIMEOUT_S": 900, "SHARD_TIMEOUT_S": 1800},
            "HARDEN": {"MIN_FREE_DISK_TASK_BYTES": 1},
            "_last_disk_warn": {"t": 0.0},
            "_cleanup_expired_uploads": lambda: None,
            "_pool_cleanup_tick": lambda: None,
            "_free_disk_bytes": lambda: 10**12,
            "_disk_report": lambda: "ok",
            "_trim_heap": lambda: 0.0,
        }
        return _load_server_funcs(
            ("_protect_agg_deltas", "_release_agg_deltas", "_sweep_orphans", "_cleanup_tick"),
            ns,
        )

    def test_cleanup_tick_preserves_old_inflight_delta_and_deletes_orphan(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_cleanup_ns(Path(tmp))
            ddir = ns["DELTA_TEMP_DIR"]
            pinned = ddir / "delta_peer1_old.bin"
            orphan = ddir / "delta_orphan_old.bin"
            pinned.write_bytes(b"pinned")
            orphan.write_bytes(b"orphan")
            old_ts = time.time() - 2700  # 45 minutes old (> 1800s cutoff)
            os.utime(pinned, (old_ts, old_ts))
            os.utime(orphan, (old_ts, old_ts))

            entry = {"pool_id": "p1", "deltas": [(str(pinned), 0.5)]}
            with ns["pool_lock"]:
                ns["_protect_agg_deltas"]([entry])

            ns["_cleanup_tick"]()
            self.assertTrue(pinned.exists(), "in-flight delta must survive _cleanup_tick")
            self.assertFalse(orphan.exists(), "unreferenced >30m orphan must be cleaned up")

            with ns["pool_lock"]:
                ns["_release_agg_deltas"]([entry])
            self.assertEqual(ns["_inflight_agg_deltas"], {})

            ns["_cleanup_tick"]()
            self.assertFalse(pinned.exists(), "released >30m delta should be cleaned up")

    def test_protect_release_refcounts_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_cleanup_ns(Path(tmp))
            e = {"deltas": [("/tmp/delta_a.bin", 1.0)]}
            ns["_protect_agg_deltas"]([e])
            ns["_protect_agg_deltas"]([e])
            self.assertEqual(ns["_inflight_agg_deltas"]["/tmp/delta_a.bin"], 2)
            ns["_release_agg_deltas"]([e])
            self.assertEqual(ns["_inflight_agg_deltas"]["/tmp/delta_a.bin"], 1)
            ns["_release_agg_deltas"]([e])
            self.assertNotIn("/tmp/delta_a.bin", ns["_inflight_agg_deltas"])

    def test_sweep_orphans_preserves_inflight_merged_delta(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_cleanup_ns(Path(tmp))
            m = ns["DELTA_TEMP_DIR"] / "merged_pool1_123.bin"
            m.write_bytes(b"merged")
            old_ts = time.time() - 30 * 3600  # 30 hours old (> 24h cutoff)
            os.utime(m, (old_ts, old_ts))
            ns["_protect_agg_deltas"]([{"deltas": [(str(m), 1.0)]}])
            ns["_sweep_orphans"]()
            self.assertTrue(m.exists())
            ns["_release_agg_deltas"]([{"deltas": [(str(m), 1.0)]}])
            ns["_sweep_orphans"]()
            self.assertFalse(m.exists())

    def test_complete_pool_sync_pins_before_pop_and_releases_on_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_cleanup_ns(Path(tmp))
            ddir = ns["DELTA_TEMP_DIR"]
            p1 = ddir / "delta_peer1_old.bin"
            p2 = ddir / "delta_peer2_new.bin"
            p1.write_bytes(b"p1")
            p2.write_bytes(b"p2")
            old_ts = time.time() - 3600  # 60 minutes old
            os.utime(p1, (old_ts, old_ts))

            pool = {
                "pool_id": "pool_race",
                "clients": ["c1", "c2"],
                "chunk_idx": 1,
                "target_steps": 500,
                "hardware_sig": ("CUDA", 2),
                "deltas": {"c1": str(p1), "c2": str(p2)},
            }
            ns["pools"]["pool_race"] = pool
            ns["CROWDGPT_AGG_MODE"] = "online"
            ns["CROSS_CHECK"] = {"TARGET_BATCH_SIZE": 2}
            ns["POWER"] = {"SOLO_WEIGHT": 1.0}
            ns["POWER_POOL_ID"] = "power"
            ns["MODEL_SIZE"] = 16
            ns["_apply_lock"] = threading.Lock()
            ns["PUB"] = SimpleNamespace(event=lambda *a, **kw: None)
            ns["_persist_pool_status"] = lambda *a, **kw: None
            ns["_persist_pool_removed"] = lambda *a, **kw: None
            ns["_run_pool_cross_check"] = lambda _p: [(str(p1), 0.5), (str(p2), 0.5)]
            ns["_pub_pool_result"] = lambda *a, **kw: None
            ns["_pool_delta_stats"] = lambda _s: {"tokens": 2000, "optimizerSteps": 10}
            ns["_any_sparse"] = lambda _s: True
            ns["_wait_no_serving"] = lambda: ns["_cleanup_tick"]()  # simulate 60s sweep mid-wait!

            seen_p1_alive = []
            def _fake_apply(entries):
                # Pool has already been popped from `pools`, AND `_cleanup_tick` just ran!
                self.assertNotIn("pool_race", ns["pools"])
                seen_p1_alive.append(p1.exists())
                raise RuntimeError("simulated agg failure")

            ns["apply_round_aggregation"] = _fake_apply
            _load_server_funcs(("_complete_pool_sync",), ns)
            ns["_complete_pool_sync"](pool)

            self.assertEqual(seen_p1_alive, [True], "Peer 1 >30m delta must not be deleted while queued")
            self.assertEqual(ns["_inflight_agg_deltas"], {}, "in-flight pin must release even on exception")


@unittest.skipUnless(HAS_TORCH, "needs torch")
class DecoupledWteMomentumTests(unittest.TestCase):
    def _make_mom_ns(self, model_size=16, vocab=4, dim=2, mom_default=0.7, wte_default=0.0):
        return _load_server_funcs(
            ("outer_momentum", "wte_outer_momentum", "_wte_param_slice_end",
             "_outer_momentum_config_sig", "_scatter_base_delta_decoupled"),
            {
                "os": os, "np": np, "torch": torch,
                "MODEL_SIZE": model_size,
                "MODEL_CONFIG": {"vocabSize": vocab, "dim": dim},
                "CROWDGPT_OUTER_MOMENTUM": mom_default,
                "CROWDGPT_WTE_OUTER_MOMENTUM": wte_default,
                "CROSS_CHECK": {"TARGET_LR": 1e-4},
                "LEGACY_CLIENT_LR": 1e-4,
                "ONLINE_STEP_TOKENS": 50_000_000,
                "_resolve_outer_momentum": outer_step.resolve_momentum,
                "_parse_sparse_block": krum_stream._parse_sparse,
            },
        )

    def test_defaults_and_env_overrides(self):
        self.assertIn("CROWDGPT_OUTER_MOMENTUM = 0.7", SOURCE)
        self.assertIn("CROWDGPT_WTE_OUTER_MOMENTUM = 0.0", SOURCE)
        self.assertIn('os.getenv("CROWDGPT_SPARSE_FRAC", "0.0625")', SOURCE)

        ns = self._make_mom_ns()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CROWDGPT_OUTER_MOMENTUM", None)
            os.environ.pop("CROWDGPT_WTE_OUTER_MOMENTUM", None)
            self.assertAlmostEqual(ns["outer_momentum"](), 0.7)
            self.assertAlmostEqual(ns["wte_outer_momentum"](), 0.0)
        with mock.patch.dict(os.environ, {"CROWDGPT_WTE_OUTER_MOMENTUM": "0.3"}):
            self.assertAlmostEqual(ns["wte_outer_momentum"](), 0.3)
        with mock.patch.dict(os.environ, {"CROWDGPT_OUTER_MOMENTUM": "0.75", "CROWDGPT_WTE_OUTER_MOMENTUM": "inherit"}):
            self.assertAlmostEqual(ns["wte_outer_momentum"](), 0.75)

    def test_wte_param_slice_end_skips_synthetic_small_models(self):
        # Like test_aggregation_v2 (MODEL_SIZE=8 with real MODEL_CONFIG 151669*1536)
        ns_small = self._make_mom_ns(model_size=8, vocab=151669, dim=1536)
        self.assertEqual(ns_small["_wte_param_slice_end"](), 0)
        # Real layout where wte is a proper prefix
        ns_real = self._make_mom_ns(model_size=16, vocab=4, dim=2)
        self.assertEqual(ns_real["_wte_param_slice_end"](), 8)

    def test_decoupled_sparse_and_dense_match_analytical_reference(self):
        model_size, wte_end = 16, 8
        ns = self._make_mom_ns(model_size=model_size, vocab=4, dim=2)
        lr, dt, mom = 0.7, 0.25, 0.7

        for wte_mom in (0.0, 0.3):
            for mode in ("sparse_sorted", "sparse_unsorted", "dense"):
                w = torch.zeros(model_size, dtype=torch.float32)
                g = torch.zeros(model_size, dtype=torch.float32)
                # Put stale velocity in wte when wte_mom == 0.0 to ensure it gets wiped
                if wte_mom == 0.0:
                    g[:wte_end].fill_(99.0)
                w_ref = torch.zeros(model_size, dtype=torch.float32)
                g_ref = torch.zeros(model_size, dtype=torch.float32)

                with tempfile.TemporaryDirectory() as tmp:
                    for step in range(3):
                        vals_list = [0.05 * (step + 1) * ((i % 5) - 2) for i in range(model_size)]
                        # Quantize reference to bf16 to match wire precision
                        d_vec = torch.tensor(vals_list, dtype=torch.bfloat16).float()
                        p = Path(tmp) / f"d_{step}.bin"
                        if mode == "sparse_sorted":
                            _write_sparse_delta_file(p, model_size, list(range(model_size)), vals_list)
                        elif mode == "sparse_unsorted":
                            order = list(reversed(range(model_size)))
                            _write_sparse_delta_file(p, model_size, order, [vals_list[i] for i in order])
                        else:
                            _write_dense_delta_file(p, vals_list)
                        df = krum_stream.open_delta(str(p), model_size)

                        oscale = outer_step.streaming_scales(lr=lr, momentum=mom, step_fraction=dt)
                        wte_oscale = outer_step.streaming_scales(lr=lr, momentum=wte_mom, step_fraction=dt)

                        # Pre-scatter carry + decay (exact server.py decoupled branch)
                        w[wte_end:].add_(g[wte_end:], alpha=oscale["carry"])
                        g[wte_end:].mul_(oscale["decay"])
                        if wte_mom > 0.0:
                            w[:wte_end].add_(g[:wte_end], alpha=wte_oscale["carry"])
                            g[:wte_end].mul_(wte_oscale["decay"])
                        else:
                            g[:wte_end].zero_()

                        ns["_scatter_base_delta_decoupled"](w, g, df, dt, oscale, wte_oscale, wte_end, wte_mom)

                        # Analytical reference per slice
                        w_ref[wte_end:] += oscale["carry"] * g_ref[wte_end:]
                        g_ref[wte_end:] *= oscale["decay"]
                        w_ref[wte_end:] += oscale["weight"] * dt * d_vec[wte_end:]
                        g_ref[wte_end:] += oscale["buffer"] * dt * d_vec[wte_end:]

                        if wte_mom > 0.0:
                            w_ref[:wte_end] += wte_oscale["carry"] * g_ref[:wte_end]
                            g_ref[:wte_end] *= wte_oscale["decay"]
                            w_ref[:wte_end] += wte_oscale["weight"] * dt * d_vec[:wte_end]
                            g_ref[:wte_end] += wte_oscale["buffer"] * dt * d_vec[:wte_end]
                        else:
                            w_ref[:wte_end] += lr * dt * d_vec[:wte_end]
                            g_ref[:wte_end].zero_()

                self.assertTrue(torch.allclose(w, w_ref, atol=1e-5), f"weights mismatch ({mode}, wte_mom={wte_mom})")
                self.assertTrue(torch.allclose(g, g_ref, atol=1e-5), f"grad_buf mismatch ({mode}, wte_mom={wte_mom})")
                if wte_mom == 0.0:
                    self.assertEqual(float(g[:wte_end].abs().max()), 0.0)

    def test_outer_momentum_config_sig_includes_wte_only_when_decoupled(self):
        ns = self._make_mom_ns(model_size=16, vocab=4, dim=2, mom_default=0.7, wte_default=0.0)
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CROWDGPT_OUTER_MOMENTUM", None)
            os.environ.pop("CROWDGPT_WTE_OUTER_MOMENTUM", None)
            sig = ns["_outer_momentum_config_sig"]()
            self.assertEqual(sig["momentum"], 0.7)
            self.assertEqual(sig["wte_momentum"], 0.0)
        with mock.patch.dict(os.environ, {"CROWDGPT_WTE_OUTER_MOMENTUM": "inherit"}):
            sig_same = ns["_outer_momentum_config_sig"]()
            self.assertNotIn("wte_momentum", sig_same)


if __name__ == "__main__":
    unittest.main()
