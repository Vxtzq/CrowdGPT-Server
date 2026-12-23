"""Lock-ordering and _apply_lock serialization regressions for admin weight mutations."""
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

SERVER_PY = Path(__file__).resolve().parents[1] / "server.py"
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
        raise AssertionError(f"functions not found in server.py: {sorted(missing)}")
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


class _RecordingLock:
    """Thread-safe lock wrapper that records acquire/release events into a shared trace."""

    def __init__(self, name: str, trace: list, *, reentrant: bool = False):
        self.name = name
        self._trace = trace
        self._lock = threading.RLock() if reentrant else threading.Lock()
        self._held_count = 0
        self._meta = threading.Lock()

    def acquire(self, blocking=True, timeout=-1):
        ok = self._lock.acquire(blocking) if timeout == -1 else self._lock.acquire(blocking, timeout)
        if ok:
            with self._meta:
                self._held_count += 1
                self._trace.append(("acquire", self.name))
        return ok

    def release(self):
        with self._meta:
            self._held_count -= 1
            self._trace.append(("release", self.name))
        self._lock.release()

    def is_held(self) -> bool:
        with self._meta:
            return self._held_count > 0

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()
        return False


class LockHierarchyStaticTest(unittest.TestCase):
    """Static check on server.py: never invert _apply_lock -> pool_lock -> shard_lock -> weights_lock."""

    RANK = {
        "_apply_lock": 0,
        "pool_lock": 1,
        "shard_lock": 2,
        "weights_lock": 3,
    }

    def test_no_nested_with_inverts_lock_hierarchy(self):
        violations = []

        def lock_name(item):
            expr = item.context_expr
            if isinstance(expr, ast.Name) and expr.id in self.RANK:
                return expr.id
            return None

        def walk(node, fn_name, stack):
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    walk(child, child.name, [])
                elif isinstance(child, ast.With):
                    added = [lock_name(it) for it in child.items if lock_name(it)]
                    new_stack = stack + added
                    for prev in stack:
                        for cur in added:
                            if self.RANK[cur] < self.RANK[prev]:
                                violations.append(f"{fn_name}:{child.lineno}: {prev} -> {cur}")
                    for stmt in child.body:
                        walk(stmt, fn_name, new_stack)
                else:
                    walk(child, fn_name, stack)

        walk(TREE, "<module>", [])
        self.assertEqual(violations, [])


class AdminResetLockOrderTest(unittest.TestCase):
    def _make_ns(self, trace):
        apply_lock = _RecordingLock("_apply_lock", trace)
        pool_lock = _RecordingLock("pool_lock", trace)
        shard_lock = _RecordingLock("shard_lock", trace, reentrant=True)
        weights_lock = _RecordingLock("weights_lock", trace, reentrant=True)
        events = []

        def _reset():
            events.append((
                "reset",
                apply_lock.is_held(),
                pool_lock.is_held(),
                shard_lock.is_held(),
                weights_lock.is_held(),
            ))

        def _save_latest():
            events.append((
                "save_latest",
                apply_lock.is_held(),
                pool_lock.is_held(),
                shard_lock.is_held(),
                weights_lock.is_held(),
            ))

        def _sync_hf():
            # Mirrors upload_to_huggingface(), which acquires _apply_lock.
            self.assertFalse(apply_lock.is_held(), "_apply_lock must be released before sync_huggingface_state")
            with apply_lock:
                events.append(("sync_hf", True))

        ns = {
            "time": time,
            "Request": object,
            "HTTPException": _HTTPException,
            "log": logging.getLogger("test_admin_lock"),
            "_admin_secret": lambda req, sec="": sec,
            "_admin_ok": lambda sec: sec == "ok",
            "_apply_lock": apply_lock,
            "pool_lock": pool_lock,
            "shard_lock": shard_lock,
            "weights_lock": weights_lock,
            "round_state": {"is_aggregating": False, "current_round": 3},
            "global_step": 0,
            "data_position": {},
            "dataset_stats": {},
            "pools": {"p1": {}},
            "client_pool_map": {"c1": "p1"},
            "ready_pools": [{}],
            "task_tickets": {"c1": {}},
            "users_db": {"users": {"u1": {}}},
            "_reset_weights_to_init": _reset,
            "save_dataset_state": lambda: None,
            "_persist_round_state": lambda state="open": events.append(("persist_round", apply_lock.is_held())),
            "save_latest_checkpoint": _save_latest,
            "sync_huggingface_state": _sync_hf,
            "update_and_save_status": lambda push_hf=False: events.append(("status", apply_lock.is_held())),
        }
        _load(("admin_reset", "admin_reset_run"), ns)
        return ns, events

    def test_admin_reset_acquires_apply_lock_and_releases_before_hf_sync(self):
        trace = []
        ns, events = self._make_ns(trace)
        res = ns["admin_reset"](secret="ok", push=1)
        self.assertEqual(res["status"], "reset")
        self.assertEqual(events[0], ("reset", True, False, True, True))
        self.assertEqual(events[1], ("save_latest", True, False, False, False))
        self.assertEqual(events[2], ("sync_hf", True))
        self.assertEqual(events[3], ("status", False))
        acquires = [name for op, name in trace[:3] if op == "acquire"]
        self.assertEqual(acquires, ["_apply_lock", "shard_lock", "weights_lock"])

    def test_admin_reset_run_follows_pool_before_shard_and_avoids_deadlock(self):
        trace = []
        ns, events = self._make_ns(trace)
        res = ns["admin_reset_run"](secret="ok", dataset=1, pools_and_round=1, push=1)
        self.assertTrue(res["ok"])
        self.assertEqual(events[0], ("reset", True, True, True, True))
        self.assertEqual(events[1], ("persist_round", True))
        self.assertEqual(events[2], ("save_latest", True, False, False, False))
        self.assertEqual(events[3], ("sync_hf", True))
        self.assertEqual(events[4], ("status", False))
        self.assertEqual(ns["pools"], {})
        self.assertEqual(ns["client_pool_map"], {})
        self.assertEqual(ns["ready_pools"], [])
        acquires = [name for op, name in trace[:4] if op == "acquire"]
        self.assertEqual(acquires, ["_apply_lock", "pool_lock", "shard_lock", "weights_lock"])

    def test_admin_reset_run_concurrent_with_pool_then_shard_never_deadlocks(self):
        trace = []
        ns, _ = self._make_ns(trace)
        stop = threading.Event()
        errors = []

        def activator():
            # Mirrors _activate_pool(): acquires pool_lock -> shard_lock.
            try:
                while not stop.is_set():
                    with ns["pool_lock"]:
                        with ns["shard_lock"]:
                            pass
            except BaseException as exc:
                errors.append(exc)

        t = threading.Thread(target=activator, daemon=True)
        t.start()
        try:
            for _ in range(30):
                ns["admin_reset_run"](secret="ok", dataset=1, pools_and_round=1, push=0)
        finally:
            stop.set()
            t.join(timeout=5.0)
        self.assertFalse(t.is_alive(), "Deadlock between admin_reset_run and pool_lock -> shard_lock")
        self.assertEqual(errors, [])

    def test_admin_reset_run_releases_all_locks_on_409(self):
        trace = []
        ns, _ = self._make_ns(trace)
        ns["round_state"]["is_aggregating"] = True
        with self.assertRaises(_HTTPException) as cm:
            ns["admin_reset_run"](secret="ok", pools_and_round=1, push=0)
        self.assertEqual(cm.exception.status_code, 409)
        self.assertFalse(ns["_apply_lock"].is_held())
        self.assertFalse(ns["pool_lock"].is_held())
        self.assertFalse(ns["shard_lock"].is_held())
        self.assertFalse(ns["weights_lock"].is_held())


class ReloadAndRestoreApplyLockTest(unittest.TestCase):
    def test_reload_checkpoint_serializes_with_apply_lock_and_releases_before_hf_sync(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            np.arange(8, dtype=np.float32).tofile(ckpt / "model_step_10.bin")
            np.arange(4, dtype=np.float32).tofile(ckpt / "engram_step_10.bin")
            trace = []
            apply_lock = _RecordingLock("_apply_lock", trace)
            shard_lock = _RecordingLock("shard_lock", trace, reentrant=True)
            weights_lock = _RecordingLock("weights_lock", trace, reentrant=True)
            entered_save = threading.Event()
            sync_saw_unlocked = []

            def _save_latest():
                self.assertTrue(apply_lock.is_held())
                self.assertFalse(shard_lock.is_held())
                self.assertFalse(weights_lock.is_held())
                entered_save.set()

            def _sync_hf():
                sync_saw_unlocked.append(not apply_lock.is_held())
                with apply_lock:
                    pass

            ns = {
                "np": np, "os": os, "gc": gc, "json": json,
                "torch": _FakeTorch, "HTTPException": _HTTPException,
                "Request": object, "log": logging.getLogger("test_reload_lock"),
                "CHECKPOINT_DIR": ckpt,
                "LATEST_CHECKPOINT_FILE": ckpt / "model_latest.bin",
                "ENGRAM_CHECKPOINT_FILE": ckpt / "engram_latest.bin",
                "MODEL_SIZE": 8, "ENG_PARAMS": 4,
                "global_weights": _FakeTensor(np.zeros(8, dtype=np.float32)),
                "global_engram_weights": _FakeTensor(np.zeros(4, dtype=np.float32)),
                "global_step": 1,
                "loss_ratchet_state": {},
                "round_state": {"is_aggregating": False},
                "_apply_lock": apply_lock,
                "shard_lock": shard_lock,
                "weights_lock": weights_lock,
                "_OUTER": {"grad": None, "rounds": 0},
                "OUTER_MOMENTUM_FILE": ckpt / "outer.f32",
                "_admin_secret": lambda req, sec="": sec,
                "_admin_ok": lambda sec: sec == "ok",
                "_save_loss_state": lambda: None,
                "save_latest_checkpoint": _save_latest,
                "sync_huggingface_state": _sync_hf,
                "update_and_save_status": lambda push_hf=True: None,
            }
            _load(("reload_checkpoint",), ns)

            # Hold _apply_lock to verify reload_checkpoint waits behind an online aggregation.
            apply_lock.acquire()
            result = []
            errors = []

            def run_reload():
                try:
                    result.append(ns["reload_checkpoint"](step=10, secret="ok"))
                except BaseException as exc:
                    errors.append(exc)

            t = threading.Thread(target=run_reload, daemon=True)
            released = False
            t.start()
            try:
                self.assertFalse(entered_save.wait(timeout=0.05), "reload_checkpoint bypassed _apply_lock")
                apply_lock.release()
                released = True
                t.join(timeout=5.0)
            finally:
                if not released:
                    apply_lock.release()
                t.join(timeout=5.0)
            self.assertFalse(t.is_alive())
            self.assertEqual(errors, [])
            self.assertEqual(result, [{"status": "reloaded", "step": 10}])
            self.assertEqual(sync_saw_unlocked, [True])
            self.assertFalse(apply_lock.is_held())

    def test_admin_restore_from_hf_serializes_with_apply_lock_and_respects_is_aggregating(self):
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
                trace = []
                apply_lock = _RecordingLock("_apply_lock", trace)
                shard_lock = _RecordingLock("shard_lock", trace, reentrant=True)
                weights_lock = _RecordingLock("weights_lock", trace, reentrant=True)
                stats_lock = _RecordingLock("stats_lock", trace)
                events = []

                def _upload_hf():
                    self.assertFalse(apply_lock.is_held(), "_apply_lock must be released before upload_to_huggingface")
                    with apply_lock:
                        events.append("upload_hf")
                    return True

                ns = {
                    "np": np, "os": os, "gc": gc, "json": json, "Path": Path,
                    "datetime": datetime, "timezone": timezone,
                    "torch": _FakeTorch, "HTTPException": _HTTPException,
                    "Request": object, "log": logging.getLogger("test_restore_hf"),
                    "CHECKPOINT_DIR": ckpt,
                    "HF_ENABLED": True, "HF_REPO_ID": "org/repo", "HF_TOKEN": "",
                    "MODEL_SIZE": 8, "ENG_PARAMS": 4,
                    "MODEL_CONFIG": {"vocabSize": 2, "dim": 2},
                    "WSD": None,
                    "global_weights": _FakeTensor(np.full(8, 99.0, dtype=np.float32)),
                    "global_engram_weights": _FakeTensor(np.full(4, -99.0, dtype=np.float32)),
                    "global_step": 1,
                    "_wsd_progress": None,
                    "round_state": {"is_aggregating": True},
                    "_apply_lock": apply_lock,
                    "shard_lock": shard_lock,
                    "weights_lock": weights_lock,
                    "stats_lock": stats_lock,
                    "_admin_secret": lambda req, sec="": sec,
                    "_admin_ok": lambda sec: sec == "ok",
                    "_trim_heap": lambda: 0.0,
                    "flat_norm": lambda t: float(np.linalg.norm(t.arr)),
                    "save_latest_checkpoint": lambda: events.append(("save_latest", apply_lock.is_held())),
                    "upload_to_huggingface": _upload_hf,
                    "update_and_save_status": lambda push_hf=True: events.append(("status", apply_lock.is_held())),
                }
                _load(("admin_restore_from_hf",), ns)

                # Non-integer step must be rejected before any HF download or file write.
                with self.assertRaises(_HTTPException) as bad_step:
                    ns["admin_restore_from_hf"](secret="ok", revision="abcdef123456", step="../evil")
                self.assertEqual(bad_step.exception.status_code, 400)

                # While aggregating: must reject with 409 without mutating weights or leaving temp files.
                with self.assertRaises(_HTTPException) as cm:
                    ns["admin_restore_from_hf"](secret="ok", revision="abcdef123456")
                self.assertEqual(cm.exception.status_code, 409)
                self.assertEqual(ns["global_step"], 1)
                np.testing.assert_array_equal(ns["global_weights"].arr, np.full(8, 99.0, dtype=np.float32))
                np.testing.assert_array_equal(ns["global_engram_weights"].arr, np.full(4, -99.0, dtype=np.float32))
                self.assertFalse((ckpt / "model_step_25.bin").exists())
                self.assertFalse((ckpt / "model_step_25.bin.tmp").exists())
                self.assertFalse((ckpt / "engram_step_25.bin.tmp").exists())
                self.assertFalse(apply_lock.is_held())

                # Once idle: restores base + engram atomically under _apply_lock -> shard_lock -> weights_lock.
                trace.clear()
                ns["round_state"]["is_aggregating"] = False
                res = ns["admin_restore_from_hf"](secret="ok", revision="abcdef123456")
                self.assertEqual(res["status"], "restored")
                self.assertEqual(res["step"], 25)
                self.assertEqual(ns["global_step"], 25)
                np.testing.assert_array_equal(ns["global_weights"].arr, model_vals)
                np.testing.assert_array_equal(ns["global_engram_weights"].arr, eng_vals)
                self.assertEqual(events, [("save_latest", True), "upload_hf", ("status", False)])
                acquires = [name for op, name in trace[:4] if op == "acquire"]
                self.assertEqual(acquires, ["_apply_lock", "shard_lock", "weights_lock", "stats_lock"])
                self.assertFalse(apply_lock.is_held())
            finally:
                for k, v in saved_mod.items():
                    if v is None:
                        sys.modules.pop(k, None)
                    else:
                        sys.modules[k] = v


if __name__ == "__main__":
    unittest.main()
