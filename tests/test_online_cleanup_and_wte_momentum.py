"""Regression tests for:
1. Online/round aggregation in-flight delta protection against `_cleanup_tick` / `_sweep_orphans`
   (prevents 60s cleanup from unlinking >30-min-old Peer-1 deltas while queued behind `_apply_lock`).
2. Decoupled `wte` outer momentum (`CROWDGPT_WTE_OUTER_MOMENTUM=0.0`, trunk `CROWDGPT_OUTER_MOMENTUM=0.7`)
   and updated `CROWDGPT_SPARSE_FRAC` default (`0.0625`).
"""

import ast
import contextlib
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
from typing import Dict, List, Optional, Tuple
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
                     agg_mode="online", mode="fixed", power_gamma=64.0, global_step=100,
                     wsd=None, wsd_tokens=0, wsd_since_step=0):
        log = logging.getLogger("test_weight_ema")
        log.addHandler(logging.NullHandler())
        ns = {
            "os": os, "json": json, "math": math, "struct": struct, "np": np, "torch": torch,
            "Path": Path, "Optional": Optional, "Tuple": Tuple, "log": log,
            "MODEL_SIZE": model_size,
            "CROWDGPT_AGG_MODE": agg_mode,
            "CROWDGPT_WEIGHT_EMA_MODE": mode,
            "CROWDGPT_WEIGHT_EMA_POWER_GAMMA": power_gamma,
            "CROWDGPT_WEIGHT_EMA_DECAY": decay,
            "CROWDGPT_WEIGHT_EMA_MIN_DT": min_dt,
            "_EMA_OFF_VALUES": frozenset({"off", "none", "disabled", "false", "0"}),
            "EMA_WEIGHTS_FILE": tmpdir / "ema_weights.f32",
            "EMA_ENGRAM_FILE": tmpdir / "ema_engram.f32",
            "_EMA": {
                "ready": False, "has_engram": False, "updates": 0, "step": 0,
                "pending_dt": 0.0, "mode": None, "clock": 0.0, "clock_unit": None,
            },
            "_ST_DTYPES": {"bf16": ("BF16", 2), "fp32": ("F32", 4), "fp16": ("F16", 2)},
            "global_step": global_step,
            "WSD": wsd,
            "_wsd_progress": SimpleNamespace(tokens=wsd_tokens, since_step=wsd_since_step) if wsd is not None else None,
            "global_weights": torch.full((model_size,), 2.0, dtype=torch.float32),
            "global_engram_weights": torch.full((eng_size,), 5.0, dtype=torch.float32),
            "HARDEN": {"MIN_FREE_DISK_UPLOAD_BYTES": 0},
            "_mem_guard": lambda *_a, **_kw: True,
            "_free_disk_bytes": lambda: 10**12,
            "_drop_page_cache": lambda *_a, **_kw: None,
        }
        return _load_server_funcs(
            ("weight_ema_mode", "weight_ema_power_gamma", "weight_ema_decay", "weight_ema_enabled",
             "_weight_ema_clock", "_weight_ema_step_decay", "weight_ema_min_dt", "_write_weight_ema_meta",
             "_load_weight_ema_meta", "_reset_weight_ema", "_seed_f32_file_from_tensor",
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
                for k in ("CROWDGPT_WEIGHT_EMA_MODE", "CROWDGPT_WEIGHT_EMA_POWER_GAMMA",
                          "CROWDGPT_WEIGHT_EMA_DECAY", "CROWDGPT_WEIGHT_EMA_MIN_DT"):
                    os.environ.pop(k, None)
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

    def test_ema_disabled_and_env_validation(self):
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
            for off_val in ("off", "none", "disabled", "false", "0", "  OFF  "):
                with mock.patch.dict(os.environ, {"CROWDGPT_WEIGHT_EMA_MODE": off_val}, clear=False):
                    os.environ.pop("CROWDGPT_WEIGHT_EMA_DECAY", None)
                    os.environ.pop("CROWDGPT_WEIGHT_EMA_POWER_GAMMA", None)
                    self.assertEqual(ns["weight_ema_mode"](), "off")
                    self.assertFalse(ns["weight_ema_enabled"]())
                    self.assertIsNone(ns["_update_weight_ema"](0.5, 101))
            with mock.patch.dict(os.environ, {"CROWDGPT_WEIGHT_EMA_MODE": "bogus_mode"}, clear=False):
                self.assertEqual(ns["weight_ema_mode"](), "power")
            with mock.patch.dict(os.environ, {"CROWDGPT_WEIGHT_EMA_POWER_GAMMA": "not_a_num"}, clear=False):
                self.assertEqual(ns["weight_ema_power_gamma"](), 64.0)
            with mock.patch.dict(os.environ, {"CROWDGPT_WEIGHT_EMA_POWER_GAMMA": "nan"}, clear=False):
                self.assertEqual(ns["weight_ema_power_gamma"](), 0.0)
                self.assertFalse(ns["weight_ema_enabled"]())
            with mock.patch.dict(os.environ, {"CROWDGPT_WEIGHT_EMA_POWER_GAMMA": "-5"}, clear=False):
                self.assertEqual(ns["weight_ema_power_gamma"](), 0.0)
                self.assertEqual(ns["_weight_ema_step_decay"](100.0, 110.0, 0.5), 1.0)

    def test_power_ema_retention_telescoping_token_clock_lazy_seed_rewind_and_split_brain_guards(self):
        with tempfile.TemporaryDirectory() as tmp:
            # 1. Retention-factor telescoping on constant weights: 10 steps at min_dt=0 vs 1 batched pass at min_dt=0.5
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

                # 2. Token-clock coalescing & round-mode invariance when WSD is active:
                #    +60M tokens in 1 coalesced round (+1 step) vs 5 tiny online pools (+5 steps) gives identical d_eff!
                dt_a, dt_b = Path(tmp) / "tok_coal", Path(tmp) / "tok_split"
                dt_a.mkdir(); dt_b.mkdir()
                nsa = self._make_ema_ns(dt_a, mode="power", power_gamma=64.0, min_dt=0.5, global_step=4500,
                                        agg_mode="round", wsd=object(), wsd_tokens=33_000_000_000)
                nsb = self._make_ema_ns(dt_b, mode="power", power_gamma=64.0, min_dt=0.5, global_step=4500,
                                        agg_mode="online", wsd=object(), wsd_tokens=33_000_000_000)
                self.assertTrue(nsa["_ensure_weight_ema_files"]())
                self.assertTrue(nsb["_ensure_weight_ema_files"]())
                nsa["global_weights"].fill_(8.0); nsb["global_weights"].fill_(8.0)
                nsa["_wsd_progress"] = SimpleNamespace(tokens=33_060_000_000, since_step=0)
                d_coal = nsa["_update_weight_ema"](1.0, 4501)
                for k in range(1, 6):
                    nsb["_wsd_progress"] = SimpleNamespace(tokens=33_000_000_000 + k * 12_000_000, since_step=0)
                    d_split = nsb["_update_weight_ema"](0.1, 4500 + k)
                self.assertAlmostEqual(d_coal, (33_000_000_000.0 / 33_060_000_000.0) ** 65.0, places=6)
                self.assertAlmostEqual(d_split, d_coal, places=6)
                self.assertTrue(torch.allclose(self._read_f32(dt_a / "ema_weights.f32"), self._read_f32(dt_b / "ema_weights.f32"), atol=1e-5))
                self.assertEqual(nsa["_EMA"]["clock_unit"], "tokens")

                # 2b. Untracked WSD prefix (since_step > 0, e.g. v1.7 CROWDGPT_WSD=0 without PRIOR_TOKENS)
                #     and wsd_latest.json reset (Progress(0, step)) MUST fall back to global_step clock
                #     rather than collapsing width or permanently freezing EMA!
                dt_un = Path(tmp) / "tok_untracked"; dt_un.mkdir()
                nsu = self._make_ema_ns(dt_un, mode="power", power_gamma=64.0, min_dt=0.0, global_step=4500,
                                        wsd=object(), wsd_tokens=500_000_000, wsd_since_step=4500)
                self.assertTrue(nsu["_ensure_weight_ema_files"]())
                self.assertEqual(nsu["_EMA"]["clock_unit"], "steps")
                nsu["global_weights"].fill_(8.0)
                nsu["_wsd_progress"] = SimpleNamespace(tokens=550_000_000, since_step=4500)
                d_un = nsu["_update_weight_ema"](1.0, 4510)
                self.assertAlmostEqual(d_un, (4500.0 / 4510.0) ** 65.0, places=6)
                # Simulate wsd_latest.json mismatch reset on an active token-clock EMA:
                # transitions cleanly from 'tokens' to 'steps' instead of freezing at alpha=0!
                nsa["global_weights"].fill_(9.0)
                nsa["_wsd_progress"] = SimpleNamespace(tokens=0, since_step=4501)
                d_rst = nsa["_update_weight_ema"](1.0, 4511)
                self.assertAlmostEqual(d_rst, (4501.0 / 4511.0) ** 65.0, places=6)
                self.assertEqual(nsa["_EMA"]["clock_unit"], "steps")
                self.assertEqual(nsa["_EMA"]["step"], 4511)

                # 3. Step 0 -> 1 matches exact EDM2 beta_1 = 0 (replaces random init cleanly)
                d0 = Path(tmp) / "step0"; d0.mkdir()
                ns0 = self._make_ema_ns(d0, mode="power", power_gamma=64.0, min_dt=0.0, global_step=0)
                self.assertTrue(ns0["_ensure_weight_ema_files"]())
                ns0["global_weights"].fill_(7.5)
                d_step1 = ns0["_update_weight_ema"](0.5, 1)
                self.assertEqual(d_step1, 0.0)
                self.assertTrue(torch.allclose(self._read_f32(d0 / "ema_weights.f32"), torch.full((24,), 7.5), atol=1e-5))

                # 4. Lazy seed at step N does NOT fake updates=1 or double-count dt, and step_now < step_prev does NOT rewind
                dl = Path(tmp) / "lazy"; dl.mkdir()
                nsl = self._make_ema_ns(dl, mode="power", power_gamma=64.0, min_dt=0.0, global_step=4601)
                nsl["global_weights"].fill_(3.0)
                self.assertEqual(nsl["_update_weight_ema"](1.0, 4601), 1.0)
                self.assertEqual(nsl["_EMA"]["updates"], 0)
                self.assertEqual(nsl["_EMA"]["pending_dt"], 0.0)
                # Advance to 4610 -> real update
                nsl["global_weights"].fill_(5.0)
                self.assertLess(nsl["_update_weight_ema"](1.0, 4610), 1.0)
                self.assertEqual(nsl["_EMA"]["updates"], 1)
                self.assertEqual(nsl["_EMA"]["step"], 4610)
                # Rewind step_now < step_prev -> no-op, step stays 4610, updates stays 1 (both power and fixed)
                self.assertEqual(nsl["_update_weight_ema"](1.0, 4605), 1.0)
                self.assertEqual(nsl["_EMA"]["updates"], 1)
                self.assertEqual(nsl["_EMA"]["step"], 4610)
                dfx = Path(tmp) / "fixed_rewind"; dfx.mkdir()
                ns_fx = self._make_ema_ns(dfx, mode="fixed", decay=0.8, min_dt=0.0, global_step=100)
                self.assertTrue(ns_fx["_ensure_weight_ema_files"]())
                ns_fx["global_weights"].fill_(4.0)
                self.assertLess(ns_fx["_update_weight_ema"](0.5, 105), 1.0)
                self.assertEqual(ns_fx["_EMA"]["step"], 105)
                self.assertEqual(ns_fx["_update_weight_ema"](0.5, 102), 1.0)
                self.assertEqual(ns_fx["_EMA"]["step"], 105)
                self.assertEqual(ns_fx["_EMA"]["updates"], 1)

                # 5. Boot upgrade (_load_weight_ema_meta) clears legacy fixed AND corrupt-meta disk files immediately
                db = Path(tmp) / "boot_upgrade"; db.mkdir()
                np.full(24, -99.0, dtype="<f4").tofile(db / "ema_weights.f32")
                np.full(12, -88.0, dtype="<f4").tofile(db / "ema_engram.f32")
                (db / "ema_weights.meta.json").write_text(
                    json.dumps({"decay": 0.95, "step": 4585, "updates": 413, "pending_dt": 0.0}),
                    encoding="utf-8",
                )
                nsb_up = self._make_ema_ns(db, mode="power", power_gamma=64.0, min_dt=0.5, global_step=4600)
                self.assertFalse(nsb_up["_load_weight_ema_meta"]())
                self.assertFalse(nsb_up["_EMA"]["ready"])
                self.assertEqual(nsb_up["_EMA"]["updates"], 0)
                self.assertFalse((db / "ema_weights.f32").exists())
                self.assertFalse((db / "ema_engram.f32").exists())
                # Corrupt meta JSON at boot also clears stale disk files cleanly
                np.full(24, -77.0, dtype="<f4").tofile(db / "ema_weights.f32")
                (db / "ema_weights.meta.json").write_text("{not valid json", encoding="utf-8")
                self.assertFalse(nsb_up["_load_weight_ema_meta"]())
                self.assertFalse((db / "ema_weights.f32").exists())

                # 6. Split-brain engram re-seed failure recovery: if engram seeding fails mid-upgrade,
                #    stale engram + meta are already unlinked so retry re-seeds both cleanly!
                dsb = Path(tmp) / "split_brain"; dsb.mkdir()
                np.full(24, -99.0, dtype="<f4").tofile(dsb / "ema_weights.f32")
                np.full(12, -88.0, dtype="<f4").tofile(dsb / "ema_engram.f32")
                (dsb / "ema_weights.meta.json").write_text(
                    json.dumps({"decay": 0.95, "step": 4200, "updates": 400, "pending_dt": 0.0}),
                    encoding="utf-8",
                )
                nssb = self._make_ema_ns(dsb, mode="power", power_gamma=64.0, min_dt=0.5, global_step=4513)
                nssb["global_weights"].fill_(3.25); nssb["global_engram_weights"].fill_(6.75)
                real_seed = nssb["_seed_f32_file_from_tensor"]
                fail_once = {"eng": True}
                def _flaky_seed(path, src, chunk=4_000_000):
                    if path.name == "ema_engram.f32" and fail_once["eng"]:
                        fail_once["eng"] = False
                        raise OSError("simulated ENOSPC on engram")
                    return real_seed(path, src, chunk=chunk)
                nssb["_seed_f32_file_from_tensor"] = _flaky_seed
                self.assertFalse(nssb["_ensure_weight_ema_files"]())
                self.assertFalse((dsb / "ema_engram.f32").exists())
                self.assertIsNone(nssb["_EMA"]["mode"])
                # Next retry cleanly finishes engram and writes meta with mode='power'
                self.assertTrue(nssb["_ensure_weight_ema_files"]())
                self.assertEqual(nssb["_EMA"]["mode"], "power")
                self.assertTrue(torch.allclose(self._read_f32(dsb / "ema_weights.f32"), torch.full((24,), 3.25), atol=1e-5))
                self.assertTrue(torch.allclose(self._read_f32(dsb / "ema_engram.f32"), torch.full((12,), 6.75), atol=1e-5))

                # 7. Force flush with dt=0.0 applies pending_dt AND post-restart clock advance without pending_dt
                nssb["global_weights"].fill_(5.25)
                self.assertIsNone(nssb["_update_weight_ema"](0.2, 4517))
                d_flush = nssb["_update_weight_ema"](0.0, 4520, force=True)
                self.assertAlmostEqual(d_flush, (4513.0 / 4520.0) ** 65.0, places=6)
                self.assertEqual(nssb["_EMA"]["step"], 4520)
                self.assertEqual(nssb["_EMA"]["updates"], 1)
                self.assertAlmostEqual(nssb["_EMA"]["pending_dt"], 0.0, places=6)
                # Post-restart: pending_dt == 0.0, step advanced 4520 -> 4530 -> force flush still updates!
                nssb["global_weights"].fill_(7.25)
                d_post = nssb["_update_weight_ema"](0.0, 4530, force=True)
                self.assertAlmostEqual(d_post, (4520.0 / 4530.0) ** 65.0, places=6)
                self.assertEqual(nssb["_EMA"]["step"], 4530)
                self.assertEqual(nssb["_EMA"]["updates"], 2)

    def test_upload_to_huggingface_ema_round_end_flush_locking_torn_abort_and_honest_metadata(self):
        from crowdgpt_server import server as srv
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            ema_w = tpath / "ema_weights.f32"
            ema_e = tpath / "ema_engram.f32"
            published_commits = []

            class _MutatingApplyLock:
                def __init__(self, on_exit):
                    self.on_exit = on_exit
                def __enter__(self):
                    return self
                def __exit__(self, *exc):
                    if self.on_exit is not None:
                        self.on_exit()

            class _FakeDiff:
                mode = "paired"
                def __init__(self):
                    self.calls = []
                def prepare(self, temp_dir, step_snap, allow_patch, retry=False):
                    self.calls.append((step_snap, allow_patch))
                    return None
                def remember(self, *a, **kw):
                    pass

            def _fake_publish(_api, _op, _repo, temp_dir, msg, diff):
                ts = json.loads((temp_dir / "training_state.json").read_text(encoding="utf-8"))
                files = sorted(p.name for p in temp_dir.iterdir())
                published_commits.append({"msg": msg, "files": files, "state": ts})
                return SimpleNamespace(oid=f"rev_{ts['globalStep']}")

            fake_diff = _FakeDiff()
            # Seed fresh PowerEMA at step 4510 with updates=0 and pending_dt=0.25 (not yet crossed min_dt=0.5)
            gw = torch.full((24,), 6.0, dtype=torch.float32)
            ge = torch.full((12,), 9.0, dtype=torch.float32)
            np.full(24, 2.0, dtype="<f4").tofile(ema_w)
            np.full(12, 5.0, dtype="<f4").tofile(ema_e)
            ema_state = {
                "ready": True, "has_engram": True, "updates": 0, "step": 4510,
                "pending_dt": 0.25, "mode": "power", "clock": 4510.0, "clock_unit": "steps",
            }
            pub_ema = {"step": 0, "updates": 0, "mode": None}
            ts_map = {"fp32": time.time(), "ema": 0.0}

            def _bump_after_lock():
                # Simulates a concurrent online pool advancing step & EMA immediately after _apply_lock releases
                srv.global_step = 4599
                ema_state["step"] = 4599
                ema_state["updates"] = 99

            with contextlib.ExitStack() as stack:
                stack.enter_context(mock.patch.dict(os.environ, {}, clear=False))
                for attr, val in (
                    ("HF_ENABLED", True),
                    ("HF_TOKEN", "tok"),
                    ("HF_REPO_ID", "test/repo"),
                    ("CHECKPOINT_DIR", tpath),
                    ("DATA_DIR", tpath),
                    ("MODEL_SIZE", 24),
                    ("ENG_PARAMS", 12),
                    ("global_weights", gw),
                    ("global_engram_weights", ge),
                    ("global_step", 4520),
                    ("WSD", None),
                    ("_wsd_progress", None),
                    ("EMA_WEIGHTS_FILE", ema_w),
                    ("EMA_ENGRAM_FILE", ema_e),
                    ("_EMA", ema_state),
                    ("_HF_PUBLISHED_EMA", pub_ema),
                    ("_HF_UPLOAD_TIMESTAMPS", ts_map),
                    ("WEIGHT_EMA_UPLOAD_HOURS", 6.0),
                    ("HF_FP32_UPLOAD_HOURS", 24.0),
                    ("_HF_DIFF", fake_diff),
                    ("_apply_lock", _MutatingApplyLock(_bump_after_lock)),
                    ("HfApi", lambda **_kw: object()),
                    ("_set_hf_revision", lambda *_a, **_kw: True),
                    ("_free_disk_bytes", lambda: 10**12),
                    ("_avail_mem_gb", lambda: 16.0),
                ):
                    stack.enter_context(mock.patch.object(srv, attr, val))
                stack.enter_context(mock.patch.object(srv.checkpoint_diff, "publish", _fake_publish))
                for k in ("CROWDGPT_WEIGHT_EMA_MODE", "CROWDGPT_WEIGHT_EMA_POWER_GAMMA",
                          "CROWDGPT_WEIGHT_EMA_DECAY", "CROWDGPT_WEIGHT_EMA_MIN_DT"):
                    os.environ.pop(k, None)

                # 1. Round-end upload (intermediate=False) flushes pending_dt even when updates==0,
                #    uploads EMA files, and pins training_state.json atomically against post-lock mutation!
                self.assertTrue(srv.upload_to_huggingface(retries=1, intermediate=False))
                c1 = published_commits[-1]
                self.assertIn("model_ema_bf16.safetensors", c1["files"])
                self.assertIn("engram_ema_bf16.safetensors", c1["files"])
                self.assertEqual(c1["state"]["globalStep"], 4520)
                self.assertTrue(c1["state"]["weightEmaUploaded"])
                self.assertEqual(c1["state"]["weightEmaStep"], 4520)
                self.assertEqual(c1["state"]["weightEmaUpdates"], 1)
                self.assertEqual(c1["state"]["weightEmaMode"], "power")
                self.assertEqual(pub_ema["step"], 4520)

                # 2. Mid-round intermediate=True upload within 6h cooldown skips EMA, preserves patch mode,
                #    and reports LAST PUBLISHED HF EMA (4520), NOT local disk EMA (4599)!
                with mock.patch.object(srv, "_apply_lock", _MutatingApplyLock(None)), \
                     mock.patch.object(srv, "global_step", 4540):
                    ema_state.update({"step": 4538, "updates": 5, "pending_dt": 0.1})
                    self.assertTrue(srv.upload_to_huggingface(retries=1, intermediate=True))
                c2 = published_commits[-1]
                self.assertNotIn("model_ema_bf16.safetensors", c2["files"])
                self.assertFalse(c2["state"]["weightEmaUploaded"])
                self.assertEqual(c2["state"]["weightEmaStep"], 4520)
                self.assertEqual(c2["state"]["weightEmaUpdates"], 1)
                self.assertEqual(fake_diff.calls[-1], (4540, True))

                # 3. Torn-flush abort: if _update_weight_ema fails (returns None), EMA is NOT uploaded
                #    while model_bf16.safetensors still uploads cleanly!
                with mock.patch.object(srv, "_apply_lock", _MutatingApplyLock(None)), \
                     mock.patch.object(srv, "global_step", 4560), \
                     mock.patch.object(srv, "_update_weight_ema", lambda *_a, **_kw: None):
                    ema_state.update({"step": 4538, "updates": 5, "pending_dt": 0.2})
                    self.assertTrue(srv.upload_to_huggingface(retries=1, intermediate=False))
                c3 = published_commits[-1]
                self.assertIn("model_bf16.safetensors", c3["files"])
                self.assertNotIn("model_ema_bf16.safetensors", c3["files"])
                self.assertFalse(c3["state"]["weightEmaUploaded"])
                self.assertEqual(c3["state"]["weightEmaStep"], 4520)

                # 4. admin_promote_ema rejects mode mismatch with HTTP 409!
                from fastapi import HTTPException
                ema_state["mode"] = "fixed"
                with mock.patch.object(srv, "_admin_ok", lambda *_a: True):
                    with self.assertRaises(HTTPException) as ctx:
                        srv.admin_promote_ema(secret="ok", push=0)
                    self.assertEqual(ctx.exception.status_code, 409)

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
                for k in ("CROWDGPT_WEIGHT_EMA_MODE", "CROWDGPT_WEIGHT_EMA_POWER_GAMMA",
                          "CROWDGPT_WEIGHT_EMA_DECAY", "CROWDGPT_WEIGHT_EMA_MIN_DT"):
                    os.environ.pop(k, None)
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
        self.assertIn('_env_float("CROWDGPT_WEIGHT_EMA_UPLOAD_HOURS", 6.0)', SOURCE)
        self.assertIn('CROWDGPT_WEIGHT_EMA_MODE = "power"', SOURCE)
        self.assertIn('CROWDGPT_WEIGHT_EMA_POWER_GAMMA = 64.0', SOURCE)
        self.assertIn('"weightEmaUploaded": bool(_want_ema)', SOURCE)
        self.assertIn('"weightEmaStep": pub_ema_step', SOURCE)
        self.assertIn('"weightEmaMode": pub_ema_mode', SOURCE)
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
