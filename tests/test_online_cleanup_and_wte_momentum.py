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

from crowdgpt_server import outer_step
from server_source import SERVER_PY

SOURCE = SERVER_PY.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=str(SERVER_PY))

try:
    import torch
    from crowdgpt_server import krum_stream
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
            "_reset_requests": {}, "_reset_attempts": {}, "_proposal_create_attempts": {}, "_proposal_vote_attempts": {},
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

    def test_cleanup_tick_keeps_a_queued_delta_past_the_five_hour_limit(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_cleanup_ns(Path(tmp))
            queued = ns["DELTA_TEMP_DIR"] / "delta_queued.bin"
            orphan = ns["DELTA_TEMP_DIR"] / "delta_orphan.bin"
            six_hours_ago = time.time() - 6 * 3600
            for f in (queued, orphan):
                f.write_bytes(b"x")
                os.utime(f, (six_hours_ago, six_hours_ago))
            ns["_protect_agg_deltas"]([{"deltas": [(str(queued), 1.0)]}])
            ns["_cleanup_tick"]()
            self.assertTrue(queued.exists())
            self.assertFalse(orphan.exists())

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
            ns.update(List=List, ORCH=None, _online_agg_queue=[], ONLINE_AGG_MAX_BATCH=8)
            _load_server_funcs(("_persist_agg_queued", "_persist_agg_started", "_persist_agg_finished",
                                "_drain_online_agg_queue", "_complete_pool_sync"), ns)
            ns["_complete_pool_sync"](pool)

            self.assertEqual(seen_p1_alive, [True], "Peer 1 >30m delta must not be deleted while queued")
            self.assertEqual(ns["_inflight_agg_deltas"], {}, "in-flight pin must release even on exception")


@unittest.skipUnless(HAS_TORCH, "needs torch")
class DecoupledWteMomentumTests(unittest.TestCase):
    def _make_mom_ns(self, model_size=16, vocab=4, dim=2, mom_default=0.5, wte_default=0.0):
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
        self.assertIn("CROWDGPT_OUTER_MOMENTUM = 0.5", SOURCE)
        self.assertIn("CROWDGPT_WTE_OUTER_MOMENTUM = 0.0", SOURCE)
        self.assertIn('os.getenv("CROWDGPT_SPARSE_FRAC", "0.0625")', SOURCE)

        ns = self._make_mom_ns()
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("CROWDGPT_OUTER_MOMENTUM", None)
            os.environ.pop("CROWDGPT_WTE_OUTER_MOMENTUM", None)
            self.assertAlmostEqual(ns["outer_momentum"](), 0.5)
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


@unittest.skipUnless(HAS_TORCH, "needs torch")
class DiskBackedWeightEmaTests(unittest.TestCase):
    def _make_ema_ns(self, tmpdir: Path, model_size=24, eng_size=12, decay=0.95, min_dt=0.5,
                     agg_mode="online", mode="fixed", power_gamma=64.0, global_step=100):
        log = logging.getLogger("test_weight_ema")
        log.addHandler(logging.NullHandler())
        ns = {
            "os": os, "json": json, "math": math, "struct": struct, "np": np, "torch": torch,
            "Path": Path, "Optional": Optional, "log": log,
            "MODEL_SIZE": model_size,
            "CROWDGPT_AGG_MODE": agg_mode,
            "CROWDGPT_WEIGHT_EMA_MODE": mode,
            "CROWDGPT_WEIGHT_EMA_POWER_GAMMA": power_gamma,
            "CROWDGPT_WEIGHT_EMA_DECAY": decay,
            "CROWDGPT_WEIGHT_EMA_MIN_DT": min_dt,
            "EMA_WEIGHTS_FILE": tmpdir / "ema_weights.f32",
            "EMA_ENGRAM_FILE": tmpdir / "ema_engram.f32",
            "_EMA": {"ready": False, "has_engram": False, "updates": 0, "step": 0, "pending_dt": 0.0, "mode": None},
            "_ST_DTYPES": {"bf16": ("BF16", 2), "fp32": ("F32", 4), "fp16": ("F16", 2)},
            "global_step": global_step,
            "global_weights": torch.full((model_size,), 2.0, dtype=torch.float32),
            "global_engram_weights": torch.full((eng_size,), 5.0, dtype=torch.float32),
            "HARDEN": {"MIN_FREE_DISK_UPLOAD_BYTES": 0},
            "_mem_guard": lambda *_a, **_kw: True,
            "_free_disk_bytes": lambda: 10**12,
            "_drop_page_cache": lambda *_a, **_kw: None,
        }
        return _load_server_funcs(
            ("weight_ema_mode", "weight_ema_power_gamma", "weight_ema_decay", "weight_ema_enabled",
             "_weight_ema_step_decay", "weight_ema_min_dt", "_reset_weight_ema", "_seed_f32_file_from_tensor",
             "_stream_ema_file_update", "_ensure_weight_ema_files", "_update_weight_ema",
             "_write_flat_safetensors", "_save_flat_safetensors_from_f32_file"),
            ns,
        )

    def _read_f32(self, path: Path) -> torch.Tensor:
        return torch.from_numpy(np.fromfile(path, dtype="<f4").copy())

    def test_ema_streams_without_memmap_compounds_fractionally_persists_exports_and_resets(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            ns = self._make_ema_ns(tpath, model_size=24, eng_size=12, decay=0.8, min_dt=0.0)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("CROWDGPT_WEIGHT_EMA_DECAY", None)
                os.environ.pop("CROWDGPT_WEIGHT_EMA_MIN_DT", None)
                # First call seeds from initial weights (2.0 / 5.0) via pure chunked file I/O (no mmap!)
                self.assertTrue(ns["_ensure_weight_ema_files"]())
                self.assertNotIn("model", ns["_EMA"])
                self.assertTrue(torch.allclose(self._read_f32(tpath / "ema_weights.f32"), torch.full((24,), 2.0)))
                self.assertTrue(torch.allclose(self._read_f32(tpath / "ema_engram.f32"), torch.full((12,), 5.0)))

                # Apply 4 fractional steps of dt=0.25 with weights at 4.0 / 9.0:
                # 4 steps of decay**0.25 must compound to exact single-step decay=0.8!
                ns["global_weights"].fill_(4.0)
                ns["global_engram_weights"].fill_(9.0)
                for s in range(1, 5):
                    d_eff = ns["_update_weight_ema"](0.25, 100 + s, chunk=7)
                    self.assertAlmostEqual(d_eff, 0.8 ** 0.25, places=6)

                # After dt_total = 1.0: ema = 0.8 * 2.0 + 0.2 * 4.0 = 2.4; engram = 0.8 * 5 + 0.2 * 9 = 5.8
                self.assertTrue(torch.allclose(self._read_f32(tpath / "ema_weights.f32"), torch.full((24,), 2.4), atol=1e-5))
                self.assertTrue(torch.allclose(self._read_f32(tpath / "ema_engram.f32"), torch.full((12,), 5.8), atol=1e-5))
                self.assertEqual(ns["_EMA"]["updates"], 4)
                self.assertEqual(ns["_EMA"]["step"], 104)

                # Export directly from f32 disk file to bf16 safetensors without mmap
                st_out = tpath / "model_ema_bf16.safetensors"
                sz = ns["_save_flat_safetensors_from_f32_file"](st_out, tpath / "ema_weights.f32", 24, torch.bfloat16, piece=7)
                self.assertGreater(sz, 48)
                raw = st_out.read_bytes()
                hlen = struct.unpack("<Q", raw[:8])[0]
                hdr = json.loads(raw[8:8 + hlen].decode())
                self.assertEqual(hdr["weights"]["dtype"], "BF16")
                self.assertEqual(hdr["weights"]["shape"], [24])
                vals = torch.frombuffer(bytearray(raw[8 + hlen:]), dtype=torch.uint16).view(torch.bfloat16).float()
                self.assertTrue(torch.allclose(vals, torch.full((24,), 2.4), atol=0.02))

                # Simulate server restart: reopen metadata from disk without re-seeding
                ns["_EMA"]["ready"] = False
                ns["_EMA"]["updates"] = 0
                self.assertTrue(ns["_ensure_weight_ema_files"]())
                self.assertTrue(torch.allclose(self._read_f32(tpath / "ema_weights.f32"), torch.full((24,), 2.4), atol=1e-5))
                self.assertEqual(ns["_EMA"]["updates"], 4)

                # Reset clears metadata and unlinks disk files cleanly
                ns["_reset_weight_ema"]()
                self.assertFalse((tpath / "ema_weights.f32").exists())
                self.assertFalse((tpath / "ema_engram.f32").exists())
                self.assertEqual(ns["_EMA"]["updates"], 0)

    def test_ema_disabled_when_env_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_ema_ns(Path(tmp), mode="power")
            with mock.patch.dict(os.environ, {"CROWDGPT_WEIGHT_EMA_DECAY": "0"}):
                self.assertEqual(ns["weight_ema_decay"](), 0.0)
                self.assertFalse(ns["weight_ema_enabled"]())
                self.assertIsNone(ns["_update_weight_ema"](0.5, 101))
                self.assertFalse((Path(tmp) / "ema_weights.f32").exists())
            with mock.patch.dict(os.environ, {"CROWDGPT_WEIGHT_EMA_POWER_GAMMA": "0"}, clear=False):
                os.environ.pop("CROWDGPT_WEIGHT_EMA_DECAY", None)
                self.assertEqual(ns["weight_ema_power_gamma"](), 0.0)
                self.assertFalse(ns["weight_ema_enabled"]())
                self.assertIsNone(ns["_update_weight_ema"](0.5, 101))
                self.assertFalse((Path(tmp) / "ema_weights.f32").exists())

    def test_power_ema_telescopes_identically_under_batching_and_handles_step0_and_mode_upgrade(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Telescoping invariance: 10 steps at min_dt=0 vs 1 batched pass at min_dt=0.5
            #    must give identical (t_prev / t_now)**(gamma + 1) retention when weights are constant.
            d1, d2 = Path(tmp) / "stepwise", Path(tmp) / "batched"
            d1.mkdir(); d2.mkdir()
            ns1 = self._make_ema_ns(d1, mode="power", power_gamma=64.0, min_dt=0.0, global_step=4500)
            ns2 = self._make_ema_ns(d2, mode="power", power_gamma=64.0, min_dt=0.5, global_step=4500)
            with mock.patch.dict(os.environ, {}, clear=False):
                for k in ("CROWDGPT_WEIGHT_EMA_MODE", "CROWDGPT_WEIGHT_EMA_POWER_GAMMA",
                          "CROWDGPT_WEIGHT_EMA_DECAY", "CROWDGPT_WEIGHT_EMA_MIN_DT"):
                    os.environ.pop(k, None)
                self.assertTrue(ns1["_ensure_weight_ema_files"]())
                self.assertTrue(ns2["_ensure_weight_ema_files"]())
                ns1["global_weights"].fill_(6.0); ns1["global_engram_weights"].fill_(11.0)
                ns2["global_weights"].fill_(6.0); ns2["global_engram_weights"].fill_(11.0)
                for s in range(1, 11):
                    ns1["_update_weight_ema"](0.05, 4500 + s)
                    d_b = ns2["_update_weight_ema"](0.05, 4500 + s)
                expected_d = (4500.0 / 4510.0) ** 65.0
                self.assertAlmostEqual(d_b, expected_d, places=6)
                expected_w = expected_d * 2.0 + (1.0 - expected_d) * 6.0
                expected_e = expected_d * 5.0 + (1.0 - expected_d) * 11.0
                self.assertTrue(torch.allclose(self._read_f32(d1 / "ema_weights.f32"), torch.full((24,), expected_w), atol=1e-4))
                self.assertTrue(torch.allclose(self._read_f32(d2 / "ema_weights.f32"), torch.full((24,), expected_w), atol=1e-4))
                self.assertTrue(torch.allclose(self._read_f32(d2 / "ema_engram.f32"), torch.full((12,), expected_e), atol=1e-4))

                # 2. Step 0 -> 1 matches exact EDM2 beta_1 = 0 (replaces random init cleanly)
                d0 = Path(tmp) / "step0"; d0.mkdir()
                ns0 = self._make_ema_ns(d0, mode="power", power_gamma=64.0, min_dt=0.0, global_step=0)
                self.assertTrue(ns0["_ensure_weight_ema_files"]())
                ns0["global_weights"].fill_(7.5)
                d_step1 = ns0["_update_weight_ema"](0.5, 1)
                self.assertEqual(d_step1, 0.0)
                self.assertTrue(torch.allclose(self._read_f32(d0 / "ema_weights.f32"), torch.full((24,), 7.5), atol=1e-5))

                # 3. Mode upgrade (legacy fixed meta without 'mode' -> power) auto-reseeds to flush stale lag
                du = Path(tmp) / "upgrade"; du.mkdir()
                np.full(24, -99.0, dtype="<f4").tofile(du / "ema_weights.f32")
                np.full(12, -88.0, dtype="<f4").tofile(du / "ema_engram.f32")
                (du / "ema_weights.meta.json").write_text(
                    json.dumps({"decay": 0.95, "step": 4200, "updates": 400, "pending_dt": 0.2}),
                    encoding="utf-8",
                )
                nsu = self._make_ema_ns(du, mode="power", power_gamma=64.0, min_dt=0.5, global_step=4513)
                nsu["global_weights"].fill_(3.25)
                nsu["global_engram_weights"].fill_(6.75)
                self.assertTrue(nsu["_ensure_weight_ema_files"]())
                self.assertEqual(nsu["_EMA"]["mode"], "power")
                self.assertEqual(nsu["_EMA"]["step"], 4513)
                self.assertEqual(nsu["_EMA"]["updates"], 0)
                self.assertTrue(torch.allclose(self._read_f32(du / "ema_weights.f32"), torch.full((24,), 3.25), atol=1e-5))
                self.assertTrue(torch.allclose(self._read_f32(du / "ema_engram.f32"), torch.full((12,), 6.75), atol=1e-5))

                # 4. Force flush with dt=0.0 applies pending_dt cleanly without adding spurious step weight
                nsu["global_weights"].fill_(5.25)
                self.assertIsNone(nsu["_update_weight_ema"](0.2, 4517))
                self.assertAlmostEqual(nsu["_EMA"]["pending_dt"], 0.2, places=6)
                d_flush = nsu["_update_weight_ema"](0.0, 4520, force=True)
                self.assertAlmostEqual(d_flush, (4513.0 / 4520.0) ** 65.0, places=6)
                self.assertEqual(nsu["_EMA"]["step"], 4520)
                self.assertAlmostEqual(nsu["_EMA"]["pending_dt"], 0.0, places=6)

    def test_evict_memmap_flushes_madvises_and_drops_page_cache(self):
        calls = []
        class _FakeMmap:
            def madvise(self, opt):
                calls.append(("madvise", opt))
        class _FakeMemmap:
            def __init__(self):
                self._mmap = _FakeMmap()
            def flush(self):
                calls.append(("flush",))

        ns = _load_server_funcs(("_evict_memmap",), {
            "_drop_page_cache": lambda p, sync=False: calls.append(("drop", str(p), sync)),
        })
        ns["_evict_memmap"](_FakeMemmap(), Path("/tmp/outer_momentum.f32"))
        self.assertEqual(calls[0], ("flush",))
        self.assertEqual(calls[-1], ("drop", str(Path("/tmp/outer_momentum.f32")), True))

        calls.clear()
        class _FakeTensor:
            def __init__(self, mm):
                self._outer_mm = mm
        ns["_evict_memmap"](_FakeTensor(_FakeMemmap()), Path("/tmp/outer_momentum.f32"))
        self.assertEqual(calls[0], ("flush",))
        self.assertEqual(calls[-1], ("drop", str(Path("/tmp/outer_momentum.f32")), True))
        self.assertIn('elif not _OUTER.get("wte_zeroed"):', SOURCE)
        self.assertIn('_evict_memmap(grad_buf, OUTER_MOMENTUM_FILE)', SOURCE)

    def test_ema_cadence_batches_small_online_steps_and_aggregation_does_not_hold_shard_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            ns = self._make_ema_ns(tpath, model_size=24, eng_size=12, decay=0.8, min_dt=0.5)
            with mock.patch.dict(os.environ, {}, clear=False):
                os.environ.pop("CROWDGPT_WEIGHT_EMA_DECAY", None)
                os.environ.pop("CROWDGPT_WEIGHT_EMA_MIN_DT", None)
                self.assertTrue(ns["_ensure_weight_ema_files"]())
                disk_calls = []
                real_stream = ns["_stream_ema_file_update"]
                def _counting_stream(*args, **kwargs):
                    disk_calls.append(args[0].name)
                    return real_stream(*args, **kwargs)
                ns["_stream_ema_file_update"] = _counting_stream

                ns["global_weights"].fill_(4.0)
                ns["global_engram_weights"].fill_(9.0)
                # 9 small online pools of dt=0.05 (total 0.45 < 0.5): ZERO disk passes!
                for s in range(1, 10):
                    self.assertIsNone(ns["_update_weight_ema"](0.05, 100 + s))
                self.assertEqual(disk_calls, [])
                self.assertAlmostEqual(ns["_EMA"]["pending_dt"], 0.45, places=6)

                # 10th pool crosses min_dt=0.5 -> exactly ONE disk pass with decay**0.5
                d_eff = ns["_update_weight_ema"](0.05, 110)
                self.assertAlmostEqual(d_eff, 0.8 ** 0.5, places=6)
                self.assertEqual(disk_calls, ["ema_weights.f32", "ema_engram.f32"])
                self.assertEqual(ns["_EMA"]["updates"], 1)
                self.assertAlmostEqual(ns["_EMA"]["pending_dt"], 0.0, places=6)

        # Contract: apply_round_aggregation must NEVER hold shard_lock during weight math,
        # engram updates, save_global_state, or _update_weight_ema; and _update_weight_ema
        # must run outside BOTH shard_lock and weights_lock.
        agg_fn = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "apply_round_aggregation")
        for node in ast.walk(agg_fn):
            if isinstance(node, ast.With):
                lock_names = [
                    item.context_expr.id
                    for item in node.items
                    if isinstance(item.context_expr, ast.Name)
                ]
                body_src = ast.unparse(node)
                if "shard_lock" in lock_names:
                    for forbidden in (
                        "_update_weight_ema", "save_global_state", "stream_add_base_delta",
                        "_scatter_base_delta_decoupled", "_apply_engram_tails_streaming",
                        "grad_buf",
                    ):
                        self.assertNotIn(forbidden, body_src)
                if "weights_lock" in lock_names:
                    self.assertNotIn("_update_weight_ema", body_src)
                    self.assertNotIn("shard_lock", body_src)
        self.assertIn('1536 * 1024 * 1024', SOURCE)


class HfOutboundRingBufferTests(unittest.TestCase):
    def _make_hf_ns(self, stale_steps=128):
        log = logging.getLogger("test_hf_ring")
        log.addHandler(logging.NullHandler())
        ns = {
            "Optional": Optional, "List": List, "log": log,
            "HF_ENABLED": True,
            "HF_REPO_ID": "Vxtzq/Crowd-v1.6",
            "HF_WEIGHT_FILES": ["model_bf16.safetensors", "engram_bf16.safetensors"],
            "HF_STALE_STEPS": stale_steps,
            "HF_REVISION_RING_MAX": 4,
            "hf_info_lock": threading.Lock(),
            "current_hf_revision": None,
            "hf_revision_global_step": 0,
            "hf_files_info": {},
            "_HF_REVISIONS": [],
            "_WEIGHT_SNAPSHOTS": {},
            "global_step": 2670,
            "_hf_resolve_url": lambda rev, fn: f"https://hf.co/{rev}/{fn}",
            "_refresh_hf_file_info": lambda rev: {
                "model_bf16.safetensors": {"size": 1315574872, "sha256": f"m_{rev}"},
                "engram_bf16.safetensors": {"size": 700001368, "sha256": f"e_{rev}"},
            },
        }
        return _load_server_funcs(
            ("_set_hf_revision", "_hf_metadata_from_entry", "_build_hf_weights_metadata"),
            ns,
        )

    def test_inflight_pool_resolves_prior_hf_revision_instead_of_lag_negative_miss(self):
        ns = self._make_hf_ns(stale_steps=128)
        self.assertTrue(ns["_set_hf_revision"]("rev2626", 2626))
        self.assertTrue(ns["_set_hf_revision"]("rev2666", 2666))
        self.assertEqual(len(ns["_HF_REVISIONS"]), 2)

        # New pool at step 2670 gets latest HF commit rev2666 (lag = 4)
        md_new = ns["_build_hf_weights_metadata"]("bf16", target_step=2670)
        self.assertIsNotNone(md_new)
        self.assertEqual(md_new["revision"], "rev2666")
        self.assertEqual(md_new["step"], 2666)

        # In-flight pool opened at step 2650 BEFORE rev2666 landed used to fail lag=-16 < 0
        # and stream 2.0 GB directly from coordinator; now it resolves cleanly to rev2626!
        md_old_pool = ns["_build_hf_weights_metadata"]("bf16", target_step=2650)
        self.assertIsNotNone(md_old_pool)
        self.assertEqual(md_old_pool["revision"], "rev2626")
        self.assertEqual(md_old_pool["step"], 2626)

    def test_post_restart_fallback_avoids_coordinator_stream_when_no_local_snapshot(self):
        ns = self._make_hf_ns(stale_steps=128)
        ns["global_step"] = 2710
        self.assertTrue(ns["_set_hf_revision"]("rev2710", 2710))
        # Restored pool has base_step=2705 (no local disk snapshot exists after restart)
        md = ns["_build_hf_weights_metadata"]("bf16", target_step=2705)
        self.assertIsNotNone(md)
        self.assertEqual(md["revision"], "rev2710")
        # If target_step is way too stale (> HF_STALE_STEPS), still returns None
        self.assertIsNone(ns["_build_hf_weights_metadata"]("bf16", target_step=2500))

    def test_server_defaults_prevent_outbound_bleed(self):
        self.assertIn('_env_int("CROWDGPT_HF_STALE_STEPS", 128)', SOURCE)
        self.assertIn('_env_float("CROWDGPT_HF_FP32_UPLOAD_HOURS", 24.0)', SOURCE)
        self.assertIn('_env_float("CROWDGPT_WEIGHT_EMA_UPLOAD_HOURS", 2.0)', SOURCE)
        self.assertIn('CROWDGPT_WEIGHT_EMA_MODE = "power"', SOURCE)
        self.assertIn('CROWDGPT_WEIGHT_EMA_POWER_GAMMA = 64.0', SOURCE)
        self.assertIn('"weightEmaStep": int(_EMA.get("step", 0))', SOURCE)
        self.assertIn('"weightEmaMode": weight_ema_mode()', SOURCE)
        self.assertIn('(not intermediate)', SOURCE)
        self.assertIn('CROWDGPT_BLOCK_COORDINATOR_WEIGHT_STREAMS', SOURCE)


@unittest.skipUnless(HAS_TORCH, "needs torch")
class OnlineThroughputAndStalenessTests(unittest.TestCase):
    def test_stale_pool_scale_damps_lagged_pools_smoothly(self):
        ns = _load_server_funcs(("_stale_pool_scale",), {
            "Optional": Optional,
            "STALE_DAMP_HALF_STEPS": 32.0,
        })
        fn = ns["_stale_pool_scale"]
        self.assertAlmostEqual(fn(None, 3100), 1.0)
        self.assertAlmostEqual(fn(3100, 3100), 1.0)
        self.assertAlmostEqual(fn(3105, 3100), 1.0)
        self.assertAlmostEqual(fn(3068, 3100), 0.5, places=6)
        self.assertAlmostEqual(fn(3036, 3100), 1.0 / 3.0, places=6)
        self.assertAlmostEqual(fn(3004, 3100), 0.25, places=6)
        ns["STALE_DAMP_HALF_STEPS"] = 0.0
        self.assertAlmostEqual(fn(3000, 3100), 1.0)

    def test_stale_pool_scale_prefers_outer_lag_and_falls_back_to_update_lag(self):
        ns = _load_server_funcs(("_stale_pool_scale",), {
            "Optional": Optional,
            "STALE_DAMP_HALF_STEPS": 32.0,
            "STALE_DAMP_HALF_OUTER": 1.5,
        })
        fn = ns["_stale_pool_scale"]
        # 16 updates lag vs 3.0 outer steps lag -> damped purely by outer_lag (half_outer=1.5).
        self.assertAlmostEqual(fn(3084, 3100, 3.0), 1.0 / 3.0, places=6)
        # 32 updates lag (would be 0.5 by update count) vs 0.2 outer steps lag -> outer_lag
        # avoids double-damping bounded small pools.
        self.assertAlmostEqual(fn(3068, 3100, 0.2), 1.0 / (1.0 + 0.2 / 1.5), places=6)
        # Zero outer_lag returns 1.0 without falling back to update count.
        self.assertAlmostEqual(fn(3068, 3100, 0.0), 1.0, places=6)
        # None / NaN / +/-inf outer lag safely falls back to update-count damping.
        self.assertAlmostEqual(fn(3068, 3100, None), 0.5, places=6)
        self.assertAlmostEqual(fn(3068, 3100, float("nan")), 0.5, places=6)
        self.assertAlmostEqual(fn(3068, 3100, float("inf")), 0.5, places=6)
        self.assertAlmostEqual(fn(3068, 3100, float("-inf")), 0.5, places=6)
        # Disabling update-count damping still damps by outer_lag when known.
        ns["STALE_DAMP_HALF_STEPS"] = 0.0
        self.assertAlmostEqual(fn(3084, 3100, 3.0), 1.0 / 3.0, places=6)
        # Setting STALE_DAMP_HALF_OUTER=0 disables outer-lag damping and falls back to updates.
        ns["STALE_DAMP_HALF_STEPS"] = 32.0
        ns["STALE_DAMP_HALF_OUTER"] = 0.0
        self.assertAlmostEqual(fn(3084, 3100, 4.0), 1.0 / 1.5, places=6)
        # Setting both half-lives to 0 disables staleness damping completely.
        ns["STALE_DAMP_HALF_STEPS"] = 0.0
        self.assertAlmostEqual(fn(3084, 3100, 4.0), 1.0, places=6)
        # Verify default half-life and apply_round_aggregation wiring in server.py.
        src = SERVER_PY.read_text(encoding="utf-8")
        self.assertIn('STALE_DAMP_HALF_OUTER = _env_float("CROWDGPT_STALE_DAMP_HALF_OUTER", 1.5)', src)
        self.assertIn("_, _ol = _lfn(_ws, step_before)", src)
        self.assertIn("_sfn(_ws, step_before, _ol)", src)

    def test_should_periodic_hf_upload_gates_by_steps_cooldown_and_lock(self):
        lock = threading.Lock()
        ns = _load_server_funcs(("_hf_upload_steps", "_should_periodic_hf_upload"), {
            "Optional": Optional, "time": time,
            "MODEL_VERSION": "v1.7",
            "HF_ENABLED": True,
            "round_state": {"is_aggregating": False},
            "hf_upload_lock": lock,
            "global_step": 3100,
            "hf_revision_global_step": 3075,  # 25 steps behind (>= 20)
            "last_hf_upload_time": 1000.0,
            "_last_periodic_hf_attempt": 0.0,
            "HF_UPLOAD_MAX_STEPS": 20,
            "HF_UPLOAD_MIN_INTERVAL_S": 1500.0,  # 25 min
            "HF_UPLOAD_INTERVAL_HOURS": 2.0,
        })
        fn = ns["_should_periodic_hf_upload"]
        # Too soon after last upload (only 600s < 1500s)
        self.assertFalse(fn(1600.0))
        # Cooldown satisfied (1600s >= 1500s) and lag=25 >= 20 -> triggers!
        self.assertTrue(fn(2600.0))
        # Lock held -> never spawns duplicate upload
        with lock:
            self.assertFalse(fn(2600.0))
        # Recent failed attempt backoff (< 300s) -> suppresses spin
        ns["_last_periodic_hf_attempt"] = 2500.0
        self.assertFalse(fn(2600.0))
        ns["_last_periodic_hf_attempt"] = 0.0
        # Lag < 20 -> does not trigger at 30 min, DOES trigger after HF_UPLOAD_INTERVAL_HOURS (2h)
        ns["hf_revision_global_step"] = 3095
        self.assertFalse(fn(2600.0))
        self.assertTrue(fn(1000.0 + 7201.0))

    def test_early_hf_uploads_follow_published_step_and_keep_the_cooldown(self):
        ns = _load_server_funcs(("_hf_upload_steps", "_should_periodic_hf_upload"), {
            "Optional": Optional, "time": time, "MODEL_VERSION": "v1.7",
            "HF_ENABLED": True, "round_state": {"is_aggregating": False},
            "hf_upload_lock": threading.Lock(), "global_step": 1,
            "hf_revision_global_step": 0, "last_hf_upload_time": 1000.0,
            "_last_periodic_hf_attempt": 0.0, "HF_UPLOAD_MAX_STEPS": 20,
            "HF_UPLOAD_MIN_INTERVAL_S": 1500.0, "HF_UPLOAD_INTERVAL_HOURS": 2.0,
        })
        due = ns["_should_periodic_hf_upload"]
        self.assertFalse(due(2499.0))
        self.assertTrue(due(2500.0))
        with ns["hf_upload_lock"]:
            self.assertFalse(due(2500.0))
        ns["hf_revision_global_step"] = 1
        self.assertFalse(due(8500.0))  # Nothing new to publish
        ns.update(global_step=20, hf_revision_global_step=19)
        self.assertTrue(due(2500.0))
        ns["MODEL_VERSION"] = "v1.6"
        self.assertFalse(due(2500.0))
        ns.update(MODEL_VERSION="v1.7", HF_UPLOAD_MAX_STEPS=0)
        self.assertFalse(due(2500.0))
        ns.update(global_step=24, hf_revision_global_step=20, HF_UPLOAD_MAX_STEPS=20)
        self.assertFalse(due(2500.0))
        self.assertTrue(due(8200.0))  # Two-hour fallback
        ns["global_step"] = 25
        self.assertFalse(due(2499.0))
        self.assertTrue(due(2500.0))
        # Crossing 1,000 live must not postpone the last five-step upload.
        ns.update(global_step=1004, hf_revision_global_step=999)
        self.assertTrue(due(2500.0))
        ns.update(global_step=1019, hf_revision_global_step=1000)
        self.assertFalse(due(2500.0))
        ns["global_step"] = 1020
        self.assertTrue(due(2500.0))

    def test_hf_upload_steps_respect_configuration_and_legacy_models(self):
        ns = _load_server_funcs(("_hf_upload_steps",), {
            "MODEL_VERSION": "v1.7", "HF_UPLOAD_MAX_STEPS": 20,
        })
        steps = ns["_hf_upload_steps"]
        self.assertEqual(steps(-1), 20)  # No published revision yet
        self.assertEqual(steps(68), 5)
        ns["HF_UPLOAD_MAX_STEPS"] = 3
        self.assertEqual(steps(68), 3)
        ns["HF_UPLOAD_MAX_STEPS"] = 0
        self.assertEqual(steps(68), 0)
        ns.update(MODEL_VERSION="v1.6", HF_UPLOAD_MAX_STEPS=20)
        self.assertEqual(steps(68), 20)

    def test_online_queue_coalesces_concurrent_pools_into_bounded_batches(self):
        log = logging.getLogger("test_online_coalesce")
        log.addHandler(logging.NullHandler())
        apply_lock = threading.Lock()
        applied_batches = []
        pool_lock = threading.Lock()
        inflight = {}
        queue = []

        def _fake_apply(batch):
            applied_batches.append([e["pool_id"] for e in batch])

        ns = _load_server_funcs(
            ("_protect_agg_deltas", "_release_agg_deltas", "_persist_agg_queued", "_persist_agg_started",
             "_persist_agg_finished", "_drain_online_agg_queue", "_complete_pool_sync"),
            {
                "List": List, "ORCH": None, "os": os, "time": time, "log": log,
                "pool_lock": pool_lock, "_apply_lock": apply_lock,
                "pools": {}, "ready_pools": [], "client_pool_map": {},
                "_inflight_agg_deltas": inflight,
                "_online_agg_queue": queue,
                "ONLINE_AGG_MAX_BATCH": 2,
                "CROWDGPT_AGG_MODE": "online",
                "CROSS_CHECK": {"TARGET_BATCH_SIZE": 2},
                "POWER": {"SOLO_WEIGHT": 0.5},
                "POWER_POOL_ID": "power_solo",
                "MODEL_SIZE": 16,
                "PUB": SimpleNamespace(event=lambda *a, **kw: None),
                "_persist_pool_status": lambda *a, **kw: None,
                "_pub_pool_result": lambda *a, **kw: None,
                "_run_pool_cross_check": lambda p: [(list(p["deltas"].values())[0], 1.0)],
                "_pool_delta_stats": lambda s: {"tokens": 1000, "optimizerSteps": 10},
                "_any_sparse": lambda s: True,
                "_merge_pool_deltas": lambda *a, **kw: None,
                "_merge_power_solo": lambda *a, **kw: None,
                "_persist_pool_removed": lambda *a, **kw: None,
                "_wait_no_serving": lambda: None,
                "apply_round_aggregation": _fake_apply,
            },
        )
        # Hold _apply_lock so 3 pools finish concurrently and queue up before draining
        apply_lock.acquire()
        threads = []
        for idx in range(3):
            pid = f"p_{idx}"
            pool = {
                "pool_id": pid, "chunk_idx": idx, "clients": ["a", "b"],
                "deltas": {"a": f"/tmp/d_{idx}.bin"}, "target_steps": 100,
                "weight_step": 3050, "base_step": 3060,
            }
            ns["pools"][pid] = pool
            t = threading.Thread(target=ns["_complete_pool_sync"], args=(pool,))
            t.start()
            threads.append(t)
        deadline = time.time() + 5.0
        while len(queue) < 3 and time.time() < deadline:
            time.sleep(0.01)
        self.assertEqual(len(queue), 3)
        self.assertEqual(len(inflight), 3)
        apply_lock.release()
        for t in threads:
            t.join(timeout=5.0)
        # ONLINE_AGG_MAX_BATCH=2 -> drained as [2 pools] + [1 pool] instead of 3 serial calls!
        self.assertEqual(sorted(len(b) for b in applied_batches), [1, 2])
        self.assertEqual(sorted(pid for b in applied_batches for pid in b), ["p_0", "p_1", "p_2"])
        self.assertEqual(queue, [])
        self.assertEqual(inflight, {})

    def test_load_ema_meta_and_stream_promote_f32_into_tensor(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            log = logging.getLogger("test_promote_ema")
            log.addHandler(logging.NullHandler())
            gw = torch.full((20,), 9.0, dtype=torch.float32)
            ge = torch.full((10,), 8.0, dtype=torch.float32)
            ema_w = tpath / "ema_weights.f32"
            ema_e = tpath / "ema_engram.f32"
            np.full(20, 2.5, dtype="<f4").tofile(ema_w)
            np.full(10, 4.25, dtype="<f4").tofile(ema_e)
            ema_w.with_suffix(".meta.json").write_text(
                json.dumps({"decay": 0.95, "step": 3125, "updates": 59, "pending_dt": 0.25}),
                encoding="utf-8",
            )
            ns = _load_server_funcs(("_load_weight_ema_meta", "_load_f32_file_into_tensor"), {
                "os": os, "json": json, "np": np, "torch": torch, "Path": Path, "log": log,
                "MODEL_SIZE": 20, "EMA_WEIGHTS_FILE": ema_w, "EMA_ENGRAM_FILE": ema_e,
                "global_engram_weights": ge,
                "_EMA": {"ready": False, "has_engram": False, "updates": 0, "step": 0, "pending_dt": 0.0},
                "_drop_page_cache": lambda *_a, **_kw: None,
            })
            self.assertTrue(ns["_load_weight_ema_meta"]())
            self.assertEqual(ns["_EMA"]["updates"], 59)
            self.assertEqual(ns["_EMA"]["step"], 3125)
            self.assertAlmostEqual(ns["_EMA"]["pending_dt"], 0.25, places=6)
            self.assertTrue(ns["_EMA"]["has_engram"])

            self.assertTrue(ns["_load_f32_file_into_tensor"](ema_w, gw, chunk=7))
            self.assertTrue(ns["_load_f32_file_into_tensor"](ema_e, ge, chunk=4))
            self.assertTrue(torch.allclose(gw, torch.full((20,), 2.5)))
            self.assertTrue(torch.allclose(ge, torch.full((10,), 4.25)))

    def test_conditional_memmap_eviction_and_promote_ema_endpoint_wired(self):
        self.assertIn("OUTER_MEMMAP_EVICT_BELOW_GB", SOURCE)
        self.assertIn('if CROWDGPT_AGG_MODE != "online" or _avail_mem_gb() < _evict_below:', SOURCE)
        self.assertIn('@app.post("/api/admin/promote_ema")', SOURCE)
        self.assertIn("elif _should_periodic_hf_upload(time.time()):", SOURCE)


if __name__ == "__main__":
    unittest.main()
