"""Regression tests for admin weight-swap snapshot invalidation and reset_run durable cleanup."""
from __future__ import annotations

import ast
import gc
import json
import logging
import os
import sys
import tempfile
import threading
import time
import types
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from crowdgpt_server.orchestrator import Orchestrator
from server_source import SERVER_PY

TREE = ast.parse(SERVER_PY.read_text(encoding="utf-8"), filename=str(SERVER_PY))


def _load(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            copy = ast.parse(ast.unparse(node)).body[0]
            copy.decorator_list = []
            body.append(copy)
    found = {n.name for n in body}
    missing = set(names) - found
    if missing:
        raise AssertionError(f"Missing functions in server.py: {sorted(missing)}")
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


class _HTTPException(Exception):
    def __init__(self, status_code, detail=None):
        super().__init__(status_code, detail)
        self.status_code = status_code
        self.detail = detail


class _FakeTensor:
    def __init__(self, arr):
        self.arr = np.asarray(arr, dtype=np.float32)

    def __getitem__(self, key):
        return _FakeTensor(self.arr[key])

    def numel(self):
        return int(self.arr.size)

    def cpu(self):
        return self

    def float(self):
        return self

    def numpy(self):
        return self.arr


class _FakeTorch:
    Tensor = _FakeTensor

    @staticmethod
    def from_numpy(arr):
        return _FakeTensor(arr)


class SnapshotRingPurgeTests(unittest.TestCase):
    def test_release_weight_snapshot_purge_ring_evicts_cached_ring_entries(self):
        unlinked = []
        snap_active = {"model": None, "engram": None, "model_path": "/tmp/s10.bin",
                       "engram_path": None, "step": 10, "refs": 0, "evicted": False}
        snap_older = {"model": None, "engram": None, "model_path": "/tmp/s9.bin",
                      "engram_path": None, "step": 9, "refs": 0, "evicted": False}
        ns = {
            "gc": gc,
            "SNAPSHOT_RING_MAX": 3,
            "_WEIGHT_SNAPSHOT": snap_active,
            "_WEIGHT_SNAPSHOTS": {9: snap_older, 10: snap_active},
            "_snapshot_unlink": lambda s: unlinked.append(s["step"]) if (s and s.get("model_path")) else None,
            "_trim_heap": lambda: 0.0,
        }
        _load(("_release_weight_snapshot",), ns)

        # Normal step advance (purge_ring=False) leaves ring intact when SNAPSHOT_RING_MAX > 1.
        ns["_release_weight_snapshot"]()
        self.assertIsNone(ns["_WEIGHT_SNAPSHOT"]["step"])
        self.assertEqual(sorted(ns["_WEIGHT_SNAPSHOTS"].keys()), [9, 10])
        self.assertEqual(unlinked, [])

        # Out-of-band admin weight swap (purge_ring=True) evicts every cached ring entry.
        ns["_release_weight_snapshot"](purge_ring=True)
        self.assertEqual(ns["_WEIGHT_SNAPSHOTS"], {})
        self.assertEqual(sorted(unlinked), [9, 10])


class AdminReloadAndResetSnapshotTests(unittest.TestCase):
    def test_reload_checkpoint_and_admin_reset_purge_weight_snapshots(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            np.arange(8, dtype=np.float32).tofile(ckpt / "model_step_10.bin")
            np.arange(4, dtype=np.float32).tofile(ckpt / "engram_step_10.bin")
            rel_calls = []
            ns = {
                "np": np, "os": os, "gc": gc, "json": json, "time": time,
                "torch": _FakeTorch, "HTTPException": _HTTPException,
                "Request": object, "log": logging.getLogger("test_swap_snap"),
                "CHECKPOINT_DIR": ckpt,
                "LATEST_CHECKPOINT_FILE": ckpt / "model_latest.bin",
                "ENGRAM_CHECKPOINT_FILE": ckpt / "engram_latest.bin",
                "MODEL_SIZE": 8, "ENG_PARAMS": 4,
                "global_weights": _FakeTensor(np.zeros(8, dtype=np.float32)),
                "global_engram_weights": _FakeTensor(np.zeros(4, dtype=np.float32)),
                "global_step": 10,
                "loss_ratchet_state": {"lastAcceptedLoss": 1.5, "lastAcceptedStep": 10},
                "round_state": {"is_aggregating": False},
                "_apply_lock": threading.Lock(),
                "shard_lock": threading.RLock(),
                "weights_lock": threading.RLock(),
                "_OUTER": {"grad": None, "rounds": 0},
                "OUTER_MOMENTUM_FILE": ckpt / "outer.f32",
                "_admin_secret": lambda req, sec="": sec,
                "_admin_ok": lambda sec: sec == "ok",
                "_release_weight_snapshot": lambda purge_ring=False: rel_calls.append(purge_ring),
                "_reset_weights_to_init": lambda: None,
                "_save_loss_state": lambda: None,
                "save_latest_checkpoint": lambda: None,
                "sync_huggingface_state": lambda: None,
                "update_and_save_status": lambda push_hf=True: None,
            }
            _load(("reload_checkpoint", "admin_reset"), ns)

            ns["reload_checkpoint"](step=10, secret="ok")
            ns["admin_reset"](secret="ok", push=0)
            self.assertEqual(rel_calls, [True, True])

    def test_admin_promote_ema_purges_weight_snapshot_ring(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            ema_w = ckpt / "ema_weights.f32"
            np.arange(8, dtype=np.float32).tofile(ema_w)
            rel_calls = []
            ns = {
                "os": os, "gc": gc, "Request": object, "HTTPException": _HTTPException,
                "log": logging.getLogger("test_promote_ema_snap"),
                "_admin_secret": lambda req, sec="": sec,
                "_admin_ok": lambda sec: sec == "ok",
                "EMA_WEIGHTS_FILE": ema_w,
                "EMA_ENGRAM_FILE": ckpt / "missing_engram.f32",
                "MODEL_SIZE": 8, "ENG_PARAMS": 4,
                "global_weights": _FakeTensor(np.zeros(8, dtype=np.float32)),
                "global_engram_weights": None,
                "global_step": 10,
                "last_hf_upload_time": 0,
                "_apply_lock": threading.Lock(),
                "shard_lock": threading.RLock(),
                "weights_lock": threading.RLock(),
                "round_state": {"is_aggregating": False},
                "_OUTER": {"grad": None, "rounds": 0, "wte_zeroed": False},
                "OUTER_MOMENTUM_FILE": ckpt / "outer.f32",
                "_EMA": {"pending_dt": 0.5, "updates": 2, "step": 10},
                "loss_ratchet_state": {"lastAcceptedLoss": 1.5, "lastAcceptedStep": 10},
                "flat_norm": lambda t: 1.0,
                "_load_f32_file_into_tensor": lambda path, tensor: True,
                "_trim_heap": lambda: 0.0,
                "_release_weight_snapshot": lambda purge_ring=False: rel_calls.append(purge_ring),
                "_save_loss_state": lambda: None,
                "save_latest_checkpoint": lambda: None,
                "upload_to_huggingface": lambda: False,
                "update_and_save_status": lambda push_hf=False: None,
            }
            _load(("admin_promote_ema",), ns)
            res = ns["admin_promote_ema"](secret="ok", push=0)
            self.assertEqual(res["status"], "promoted_ema")
            self.assertEqual(rel_calls, [True])


class AdminResetRunDurableCleanupTests(unittest.TestCase):
    def test_admin_reset_run_clears_online_queue_tickets_and_sqlite_while_preserving_history(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            orch = Orchestrator.open(base / "state.sqlite3", identity_path=base / "node.pem")
            try:
                # Seed an old round (round 42), pool, ticket, queued agg entry, and a submission + proposal.
                orch.scheduling.save_round(42, state="open", global_step=99, participating={"c1": {"submitted": False}})
                orch.scheduling.create_pool("p_old", round_no=42, client_key="c1", hardware_sig=("CUDA", 2))
                orch.admission.issue("c1", "task_old", round_no=42, pool_id="p_old")
                orch.scheduling.enqueue_aggregation({"pool_id": "p_old", "deltas": []})
                orch.submission.record_submission(
                    client_key="c1", round_no=42, pool_id="p_old",
                    content_sha256="a" * 64, tokens=1000, steps=10, status="accepted",
                )

                rel_calls = []
                lock_checks = []

                class _TrackedLock:
                    def __init__(self):
                        self._lock = threading.RLock()
                        self.depth = 0
                    def acquire(self):
                        self._lock.acquire(); self.depth += 1
                    def release(self):
                        self.depth -= 1; self._lock.release()
                    def __enter__(self):
                        self.acquire(); return self
                    def __exit__(self, *exc):
                        self.release(); return False

                pool_lock = _TrackedLock()
                shard_lock = _TrackedLock()
                orig_reset_run = orch.scheduling.reset_run

                def _checked_reset_run():
                    lock_checks.append(("reset_run", pool_lock.depth > 0, shard_lock.depth > 0))
                    return orig_reset_run()

                orch.scheduling.reset_run = _checked_reset_run
                ns = {
                    "time": time, "Request": object, "HTTPException": _HTTPException,
                    "log": logging.getLogger("test_reset_run_db"),
                    "_admin_secret": lambda req, sec="": sec,
                    "_admin_ok": lambda sec: sec == "ok",
                    "_apply_lock": threading.Lock(),
                    "pool_lock": pool_lock,
                    "shard_lock": shard_lock,
                    "weights_lock": threading.RLock(),
                    "ORCH": orch,
                    "round_state": {"is_aggregating": False, "current_round": 42, "round_duration_hours": 4.0},
                    "global_step": 99,
                    "data_position": {},
                    "dataset_stats": {},
                    "pools": {"p_old": {"pool_id": "p_old"}},
                    "client_pool_map": {"c1": "p_old"},
                    "ready_pools": [{"pool_id": "p_old"}],
                    "_online_agg_queue": [{"pool_id": "p_old"}],
                    "_inflight_agg_deltas": {"/tmp/d.bin": 1},
                    "task_tickets": {"c1": {"taskId": "task_old"}},
                    "tickets_by_task": {"c1|task_old": object()},
                    "db": {"tasks": {"task_old": {"poolId": "p_old"}}},
                    "_STREAM_STEP": {"c1": 99},
                    "users_db": {"users": {"u1": {}}},
                    "_reset_weights_to_init": lambda: ns.__setitem__("global_step", 0),
                    "_release_weight_snapshot": lambda purge_ring=False: rel_calls.append(purge_ring),
                    "save_dataset_state": lambda: None,
                    "_persist_round_state": lambda state="open": (
                        lock_checks.append(("persist_round", pool_lock.depth > 0, shard_lock.depth > 0)),
                        orch.scheduling.save_round(
                            ns["round_state"]["current_round"], state=state, global_step=ns["global_step"]
                        ),
                    ),
                    "save_latest_checkpoint": lambda: None,
                    "sync_huggingface_state": lambda: None,
                    "update_and_save_status": lambda push_hf=False: None,
                }
                _load(("admin_reset_run",), ns)

                res = ns["admin_reset_run"](secret="ok", dataset=1, pools_and_round=1, push=0)
                self.assertTrue(res["ok"])
                self.assertEqual(rel_calls, [True])
                self.assertEqual(lock_checks, [("reset_run", True, True), ("persist_round", True, True)])

                # In-memory queues and caches cleared.
                self.assertEqual(ns["_online_agg_queue"], [])
                self.assertEqual(ns["_inflight_agg_deltas"], {})
                self.assertEqual(ns["tickets_by_task"], {})
                self.assertEqual(ns["db"]["tasks"], {})
                self.assertEqual(ns["_STREAM_STEP"], {})

                # SQLite durable scheduling state cleared and replaced by fresh round 1.
                latest_round = orch.scheduling.load_round()
                self.assertIsNotNone(latest_round)
                self.assertEqual(latest_round.round, 1)
                self.assertEqual(latest_round.global_step, 0)
                self.assertEqual(orch.scheduling.load_pools(), [])
                self.assertEqual(orch.admission.load_all(), {})
                self.assertEqual(orch.scheduling.load_aggregation_queue("queued"), [])

                # Historical submissions/leaderboard data preserved.
                self.assertEqual(len(orch.submission.load_submissions(round_no=42)), 1)
            finally:
                orch.close()

    def test_admin_reset_run_continues_after_the_last_published_round(self):
        # Records are keyed by round and the first one wins, so a reset must not reuse numbers.
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            orch = Orchestrator.open(base / "state.sqlite3", identity_path=base / "node.pem")
            try:
                orch.publication.publish_round(41, {"round": 41})
                first = orch.publication.publish_round(42, {"round": 42, "run": "old"})
                self.assertTrue(first["created"])
                again = orch.publication.publish_round(42, {"round": 42, "run": "new"})
                self.assertFalse(again["created"])
                self.assertEqual(orch.publication.last_round(), 42)
                ns = {
                    "time": time, "Request": object, "HTTPException": _HTTPException,
                    "log": logging.getLogger("test_reset_run_rounds"),
                    "_admin_secret": lambda req, sec="": sec, "_admin_ok": lambda sec: sec == "ok",
                    "_apply_lock": threading.Lock(), "pool_lock": threading.RLock(),
                    "shard_lock": threading.RLock(), "weights_lock": threading.RLock(),
                    "ORCH": orch,
                    "round_state": {"is_aggregating": False, "current_round": 43},
                    "global_step": 99, "data_position": {}, "dataset_stats": {},
                    "pools": {}, "client_pool_map": {}, "ready_pools": [], "task_tickets": {},
                    "users_db": {"users": {}},
                    "_reset_weights_to_init": lambda: ns.__setitem__("global_step", 0),
                    "save_dataset_state": lambda: None,
                    "_persist_round_state": lambda state="open": None,
                    "save_latest_checkpoint": lambda: None,
                    "sync_huggingface_state": lambda: None,
                    "update_and_save_status": lambda push_hf=False: None,
                }
                _load(("admin_reset_run",), ns)
                ns["admin_reset_run"](secret="ok", dataset=0, pools_and_round=1, push=0)
                self.assertEqual(ns["round_state"]["current_round"], 43)
            finally:
                orch.close()


class AdminRestoreFromHfResetTests(unittest.TestCase):
    def test_restore_from_hf_resets_outer_ema_ratchet_snapshot_and_frees_old_weights_before_reload(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            state_file = ckpt / "hf_training_state.json"
            state_file.write_text(json.dumps({"globalStep": 25}), encoding="utf-8")
            omf = ckpt / "outer_momentum.f32"
            omf_meta = omf.with_suffix(".meta.json")
            omf.write_bytes(b"old_momentum")
            omf_meta.write_text("{}", encoding="utf-8")

            model_vals = np.arange(1, 9, dtype=np.float32)
            eng_vals = np.arange(10, 14, dtype=np.float32)

            hf_mod = types.ModuleType("huggingface_hub")
            hf_mod.hf_hub_download = lambda *, filename, **kw: str(state_file) if filename == "training_state.json" else filename
            st_pkg = types.ModuleType("safetensors")
            st_torch = types.ModuleType("safetensors.torch")
            st_torch.load_file = lambda path: (
                {"weights": _FakeTensor(model_vals)} if path == "model_bf16.safetensors"
                else {"weights": _FakeTensor(eng_vals)}
            )
            st_pkg.torch = st_torch

            saved_mod = {k: sys.modules.get(k) for k in ("huggingface_hub", "safetensors", "safetensors.torch")}
            sys.modules["huggingface_hub"] = hf_mod
            sys.modules["safetensors"] = st_pkg
            sys.modules["safetensors.torch"] = st_torch
            try:
                events = []
                saw_freed_base = []
                saw_freed_engram = []

                def _trim():
                    if ns["global_weights"] is None:
                        saw_freed_base.append(True)
                    if ns["global_engram_weights"] is None:
                        saw_freed_engram.append(True)
                    return 0.0

                ns = {
                    "np": np, "os": os, "gc": gc, "json": json, "Path": Path,
                    "datetime": datetime, "timezone": timezone,
                    "torch": _FakeTorch, "HTTPException": _HTTPException,
                    "Request": object, "log": logging.getLogger("test_restore_reset"),
                    "CHECKPOINT_DIR": ckpt,
                    "HF_ENABLED": True, "HF_REPO_ID": "org/repo", "HF_TOKEN": "",
                    "MODEL_SIZE": 8, "ENG_PARAMS": 4,
                    "MODEL_CONFIG": {"vocabSize": 2, "dim": 2},
                    "WSD": None,
                    "global_weights": _FakeTensor(np.full(8, 99.0, dtype=np.float32)),
                    "global_engram_weights": _FakeTensor(np.full(4, -99.0, dtype=np.float32)),
                    "global_step": 25,
                    "_wsd_progress": None,
                    "round_state": {"is_aggregating": False},
                    "_OUTER": {"grad": "stale", "rounds": 7, "wte_zeroed": True},
                    "OUTER_MOMENTUM_FILE": omf,
                    "loss_ratchet_state": {"lastAcceptedLoss": 2.1, "lastAcceptedStep": 25},
                    "_apply_lock": threading.Lock(),
                    "shard_lock": threading.RLock(),
                    "weights_lock": threading.RLock(),
                    "stats_lock": threading.Lock(),
                    "_admin_secret": lambda req, sec="": sec,
                    "_admin_ok": lambda sec: sec == "ok",
                    "_trim_heap": _trim,
                    "_reset_weight_ema": lambda: events.append("reset_ema"),
                    "_reset_round_base_digest": lambda: events.append("reset_digest"),
                    "_save_loss_state": lambda: events.append("save_loss_state"),
                    "_release_weight_snapshot": lambda purge_ring=False: events.append(("release_snapshot", purge_ring)),
                    "flat_norm": lambda t: float(np.linalg.norm(t.arr)),
                    "save_latest_checkpoint": lambda: events.append("save_latest"),
                    "upload_to_huggingface": lambda: True,
                    "update_and_save_status": lambda push_hf=True: None,
                }
                _load(("admin_restore_from_hf",), ns)

                res = ns["admin_restore_from_hf"](secret="ok", revision="abcdef123456")
                self.assertEqual(res["status"], "restored")
                np.testing.assert_array_equal(ns["global_weights"].arr, model_vals)
                np.testing.assert_array_equal(ns["global_engram_weights"].arr, eng_vals)
                self.assertTrue(saw_freed_base, "global_weights should be freed before reloading from disk")
                self.assertTrue(saw_freed_engram, "global_engram_weights should be freed before reloading from disk")
                self.assertEqual(ns["_OUTER"], {"grad": None, "rounds": 0, "wte_zeroed": False})
                self.assertFalse(omf.exists())
                self.assertFalse(omf_meta.exists())
                self.assertEqual(ns["loss_ratchet_state"], {"lastAcceptedLoss": None, "lastAcceptedStep": None})
                self.assertIn("reset_ema", events)
                self.assertIn("reset_digest", events)
                self.assertIn("save_loss_state", events)
                self.assertIn(("release_snapshot", True), events)
            finally:
                for k, v in saved_mod.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v

    def test_restore_from_hf_recovers_latest_weights_if_fromfile_fails_after_free(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            state_file = ckpt / "hf_training_state.json"
            state_file.write_text(json.dumps({"globalStep": 25}), encoding="utf-8")
            model_vals = np.arange(1, 9, dtype=np.float32)
            eng_vals = np.arange(10, 14, dtype=np.float32)

            hf_mod = types.ModuleType("huggingface_hub")
            hf_mod.hf_hub_download = lambda *, filename, **kw: str(state_file) if filename == "training_state.json" else filename
            st_pkg = types.ModuleType("safetensors")
            st_torch = types.ModuleType("safetensors.torch")
            st_torch.load_file = lambda path: (
                {"weights": _FakeTensor(model_vals)} if path == "model_bf16.safetensors"
                else {"weights": _FakeTensor(eng_vals)}
            )
            st_pkg.torch = st_torch

            saved_mod = {k: sys.modules.get(k) for k in ("huggingface_hub", "safetensors", "safetensors.torch")}
            sys.modules["huggingface_hub"] = hf_mod
            sys.modules["safetensors"] = st_pkg
            sys.modules["safetensors.torch"] = st_torch
            try:
                recovered = []
                real_fromfile = np.fromfile

                def _bad_engram_fromfile(path, dtype=np.float32):
                    if "engram_step_" in str(path):
                        return np.zeros(2, dtype=np.float32)  # truncated read after free
                    return real_fromfile(path, dtype=dtype)

                fake_np = types.SimpleNamespace(float32=np.float32, fromfile=_bad_engram_fromfile, linalg=np.linalg)

                def _reload_model():
                    ns["global_weights"] = _FakeTensor(np.full(8, 7.0, dtype=np.float32))
                    recovered.append("model")
                    return True

                def _reload_engram():
                    ns["global_engram_weights"] = _FakeTensor(np.full(4, -7.0, dtype=np.float32))
                    recovered.append("engram")
                    return True

                ns = {
                    "np": fake_np, "os": os, "gc": gc, "json": json, "Path": Path,
                    "datetime": datetime, "timezone": timezone,
                    "torch": _FakeTorch, "HTTPException": _HTTPException,
                    "Request": object, "log": logging.getLogger("test_restore_recover"),
                    "CHECKPOINT_DIR": ckpt,
                    "HF_ENABLED": True, "HF_REPO_ID": "org/repo", "HF_TOKEN": "",
                    "MODEL_SIZE": 8, "ENG_PARAMS": 4,
                    "MODEL_CONFIG": {"vocabSize": 2, "dim": 2},
                    "WSD": None,
                    "global_weights": _FakeTensor(np.full(8, 7.0, dtype=np.float32)),
                    "global_engram_weights": _FakeTensor(np.full(4, -7.0, dtype=np.float32)),
                    "global_step": 10,
                    "_wsd_progress": None,
                    "round_state": {"is_aggregating": False},
                    "_apply_lock": threading.Lock(),
                    "shard_lock": threading.RLock(),
                    "weights_lock": threading.RLock(),
                    "stats_lock": threading.Lock(),
                    "_admin_secret": lambda req, sec="": sec,
                    "_admin_ok": lambda sec: sec == "ok",
                    "_trim_heap": lambda: 0.0,
                    "load_model_weights": _reload_model,
                    "load_engram_weights": _reload_engram,
                    "flat_norm": lambda t: float(np.linalg.norm(t.arr)),
                    "save_latest_checkpoint": lambda: None,
                    "upload_to_huggingface": lambda: True,
                    "update_and_save_status": lambda push_hf=True: None,
                }
                _load(("admin_restore_from_hf",), ns)

                with self.assertRaises(_HTTPException) as cm:
                    ns["admin_restore_from_hf"](secret="ok", revision="abcdef123456")
                self.assertEqual(cm.exception.status_code, 500)
                self.assertEqual(recovered, ["model", "engram"])
                self.assertIsNotNone(ns["global_weights"])
                self.assertIsNotNone(ns["global_engram_weights"])
                self.assertEqual(ns["global_step"], 10)
            finally:
                for k, v in saved_mod.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v


if __name__ == "__main__":
    unittest.main()
