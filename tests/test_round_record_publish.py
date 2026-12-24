"""Tests for signed round record publishing, lock-safe digest rollover, and version metadata."""

import ast
import gc
import hashlib
import json
import os
import secrets
import shutil
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Optional

import numpy as np

from crowdgpt_server.orchestrator import Orchestrator
from crowdgpt_server.orchestrator.nodes import NodeRegistry, local_node_record
from crowdgpt_server.orchestrator.records import build_round_record, digest_of, record_hash, sign_record
from server_source import SERVER_PY as SERVER
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))


def _function(name):
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            node.decorator_list = []
            return node
    raise AssertionError(f"{name} not found in server.py")


def _load(names, ns):
    module = ast.Module(body=[_function(n) for n in names], type_ignores=[])
    exec(compile(module, str(SERVER), "exec"), ns)
    return ns


class _FakeTensor:
    def __init__(self, arr):
        self.arr = np.ascontiguousarray(arr, dtype=np.float32)

    def detach(self):
        return self

    def cpu(self):
        return self

    def contiguous(self):
        return self

    def view(self, dtype):
        return _FakeTensorView(self.arr.view(dtype))

    def __mul__(self, other):
        return _FakeTensor(self.arr * other)

    def float(self):
        return self


class _FakeTensorView:
    def __init__(self, arr):
        self.arr = arr

    def numpy(self):
        return self.arr


class _FakeTorch:
    uint8 = np.uint8

    @staticmethod
    def manual_seed(_seed):
        pass

    @staticmethod
    def randn(n):
        return _FakeTensor(np.arange(1, n + 1, dtype=np.float32))

    @staticmethod
    def from_numpy(arr):
        return _FakeTensor(arr)


class _TrackedLock:
    def __init__(self, name, events):
        self.name = name
        self.events = events
        self.held = False
        self._lock = threading.Lock()

    def acquire(self):
        self._lock.acquire()
        self.held = True
        self.events.append(("acquire", self.name))
        return True

    def release(self):
        self.held = False
        self.events.append(("release", self.name))
        self._lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, exc_type, exc, tb):
        self.release()
        return False


def _expected_model_hash(w_arr, e_arr):
    h = hashlib.sha256()
    for arr in (w_arr, e_arr):
        if arr is None:
            continue
        h.update(memoryview(np.ascontiguousarray(arr, dtype=np.float32).view(np.uint8)))
    return h.hexdigest()


class RoundRecordPublishTest(unittest.TestCase):
    def _make_orch(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        orch = Orchestrator.open(
            root / "orchestrator.sqlite3",
            publication_jsonl=root / "public_rounds.jsonl",
            identity_path=root / "node_key.pem",
        )
        self.addCleanup(orch.close)
        return root, orch

    def _base_publish_ns(self, root, orch, w_arr, e_arr, *, step=0, lock_events=None, eval_fn=None):
        events = lock_events if lock_events is not None else []
        data_dir = root / "data"
        data_dir.mkdir(exist_ok=True)
        ns = {
            "os": os,
            "json": json,
            "hashlib": hashlib,
            "shutil": shutil,
            "Path": Path,
            "Optional": Optional,
            "datetime": datetime,
            "timezone": timezone,
            "torch": _FakeTorch,
            "ORCH": orch,
            "DATA_DIR": data_dir,
            "NODE_ID": "node-test",
            "SERVER_VERSION": "3.10",
            "CONTROL_PLANE": {"bytesIn": 200, "bytesOut": 100},
            "ROUND_BYTES_START": {"bytesIn": 0, "bytesOut": 0},
            "_ROUND_BASE_STATE": {"digest": None},
            "_apply_lock": _TrackedLock("_apply_lock", events),
            "weights_lock": _TrackedLock("weights_lock", events),
            "global_weights": _FakeTensor(w_arr),
            "global_engram_weights": _FakeTensor(e_arr) if e_arr is not None else None,
            "global_step": step,
            "build_round_record": build_round_record,
            "digest_of": digest_of,
            "record_hash": record_hash,
            "sign_record": sign_record,
            "_round_roots": lambda rnd: ("1" * 64, "2" * 64, "3" * 64),
            "_round_eval": eval_fn or (lambda held: None),
            "_write_nutrition": lambda rec, rnd, ev: None,
            "log": SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None),
        }
        _load((
            "_reset_round_base_digest",
            "_capture_round_base_digest",
            "_snapshot_round_digests_locked",
            "_model_digest",
            "_publish_round_record",
        ), ns)
        return ns

    def test_open_orchestrator_registers_server_version(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)
        data_dir = root / "data"
        data_dir.mkdir()
        ns = _load(("_open_orchestrator",), {
            "os": os,
            "secrets": secrets,
            "datetime": datetime,
            "timezone": timezone,
            "Orchestrator": Orchestrator,
            "NodeRegistry": NodeRegistry,
            "local_node_record": local_node_record,
            "ORCH": None,
            "OBJECT_STORE": None,
            "NODE_ID": None,
            "ORCH_DB_PATH": root / "orchestrator.sqlite3",
            "DATA_DIR": data_dir,
            "BASE_DIR": root,
            "CROWDGPT_PUBLIC_URL": "https://coord.example",
            "SERVER_VERSION": "3.10",
            "log": SimpleNamespace(info=lambda *a, **k: None, warning=lambda *a, **k: None, error=lambda *a, **k: None),
        })
        orch = ns["_open_orchestrator"]()
        self.assertIsNotNone(orch)
        self.addCleanup(orch.close)
        active = NodeRegistry(orch.store).active()
        self.assertEqual(len(active), 1)
        self.assertEqual(active[0].record["software_version"], "3.10")

    def test_publish_round_record_tracks_server_version_and_pre_post_weight_digests(self):
        root, orch = self._make_orch()
        w0 = np.arange(1, 9, dtype=np.float32)
        e0 = np.arange(10, 14, dtype=np.float32)
        w2 = w0 + 1.5
        e2 = e0 + 0.25
        w3 = w2 + 2.0
        e3 = e2 + 0.5

        digest_calls = []
        ns = self._base_publish_ns(root, orch, w0, e0, step=0)

        real_digest = ns["_model_digest"]
        def counted_digest():
            digest_calls.append(1)
            return real_digest()
        ns["_model_digest"] = counted_digest

        # Round 1: capture pre-round weights once, then advance through 2 online pools (step 0 -> 2).
        d0 = ns["_capture_round_base_digest"]()
        expected_d0 = digest_of({"model": _expected_model_hash(w0, e0), "step": 0})
        self.assertEqual(d0, expected_d0)
        self.assertEqual(len(digest_calls), 1)

        # Second pool in Round 1 must NOT re-hash or overwrite base_weights.
        ns["global_weights"] = _FakeTensor(w0 + 0.5)
        ns["global_step"] = 1
        self.assertEqual(ns["_capture_round_base_digest"](), expected_d0)
        self.assertEqual(len(digest_calls), 1)

        # Round 1 ends at step 2 with weights (w2, e2).
        ns["global_weights"] = _FakeTensor(w2)
        ns["global_engram_weights"] = _FakeTensor(e2)
        ns["global_step"] = 2
        orch.scheduling.save_round(1, state="closed", started_at=1000.0, global_step=2)
        ns["_publish_round_record"](1, success=True, loss_rejected=False, n_pools=2)

        rec1 = orch.publication.get_round(1)["record"]
        expected_d2 = digest_of({"model": _expected_model_hash(w2, e2), "step": 2})
        self.assertEqual(rec1["code_versions"], ["3.10"])
        self.assertEqual(rec1["base_weights"], expected_d0)
        self.assertEqual(rec1["aggregate_weights"], expected_d2)
        self.assertNotEqual(rec1["base_weights"], rec1["aggregate_weights"])
        self.assertEqual(len(digest_calls), 2)

        # Round 2: base_weights is already carried forward from Round 1 -> zero pre-round hash!
        self.assertEqual(ns["_capture_round_base_digest"](), expected_d2)
        self.assertEqual(len(digest_calls), 2)

        ns["global_weights"] = _FakeTensor(w3)
        ns["global_engram_weights"] = _FakeTensor(e3)
        ns["global_step"] = 3
        orch.scheduling.save_round(2, state="closed", started_at=2000.0, global_step=3)
        ns["_publish_round_record"](2, success=True, loss_rejected=False, n_pools=1)

        rec2 = orch.publication.get_round(2)["record"]
        expected_d3 = digest_of({"model": _expected_model_hash(w3, e3), "step": 3})
        self.assertEqual(rec2["code_versions"], ["3.10"])
        self.assertEqual(rec2["base_weights"], rec1["aggregate_weights"])
        self.assertEqual(rec2["aggregate_weights"], expected_d3)
        self.assertNotEqual(rec2["base_weights"], rec2["aggregate_weights"])
        # Round 2 performed only 1 model digest (at publication), not 2.
        self.assertEqual(len(digest_calls), 3)

    def test_publish_acquires_apply_then_weights_lock_and_releases_before_eval_io(self):
        root, orch = self._make_orch()
        w0 = np.arange(1, 5, dtype=np.float32)
        lock_events = []
        eval_lock_state = {}

        ns = self._base_publish_ns(root, orch, w0, None, step=0, lock_events=lock_events)
        def fake_eval(_held):
            eval_lock_state["apply_held"] = ns["_apply_lock"].held
            eval_lock_state["weights_held"] = ns["weights_lock"].held
            return None
        ns["_round_eval"] = fake_eval

        orch.scheduling.save_round(1, state="closed", started_at=1000.0, global_step=0)
        ns["_publish_round_record"](1, success=False, loss_rejected=False, n_pools=0)

        self.assertEqual(lock_events, [
            ("acquire", "_apply_lock"),
            ("acquire", "weights_lock"),
            ("release", "weights_lock"),
            ("release", "_apply_lock"),
        ])
        self.assertEqual(eval_lock_state, {"apply_held": False, "weights_held": False})

    def test_presnapshotted_digests_do_not_clobber_subsequent_admin_reset(self):
        root, orch = self._make_orch()
        w0 = np.arange(1, 5, dtype=np.float32)
        w1 = w0 + 3.0
        ns = self._base_publish_ns(root, orch, w0, None, step=0)

        # Capture pre-round digest, update weights, and roll over atomically under _apply_lock.
        d0 = ns["_capture_round_base_digest"]()
        ns["global_weights"] = _FakeTensor(w1)
        ns["global_step"] = 1
        with ns["_apply_lock"]:
            snap = ns["_snapshot_round_digests_locked"](1, True)
        expected_d1 = digest_of({"model": _expected_model_hash(w1, None), "step": 1})
        self.assertEqual(ns["_ROUND_BASE_STATE"]["digest"], expected_d1)

        # Simulate an admin reset running right after rollover, before _publish_round_record finishes I/O.
        ns["_reset_round_base_digest"]()
        self.assertIsNone(ns["_ROUND_BASE_STATE"]["digest"])

        orch.scheduling.save_round(1, state="closed", started_at=1000.0, global_step=1)
        ns["_publish_round_record"](1, success=True, loss_rejected=False, n_pools=1, weight_digests=snap)

        rec = orch.publication.get_round(1)["record"]
        self.assertEqual(rec["base_weights"], d0)
        self.assertEqual(rec["aggregate_weights"], expected_d1)
        # Publishing with pre-snapshotted digests must NOT resurrect the pre-reset digest.
        self.assertIsNone(ns["_ROUND_BASE_STATE"]["digest"])

    def test_loss_rejected_rollback_records_matching_base_and_aggregate_weights(self):
        root, orch = self._make_orch()
        w0 = np.arange(1, 5, dtype=np.float32)
        ns = self._base_publish_ns(root, orch, w0, None, step=4)

        d0 = ns["_capture_round_base_digest"]()
        # Simulate candidate update followed by rollback to (w0, step=4).
        ns["global_weights"] = _FakeTensor(w0 + 10.0)
        ns["global_step"] = 5
        ns["global_weights"] = _FakeTensor(w0.copy())
        ns["global_step"] = 4

        orch.scheduling.save_round(1, state="closed", started_at=1000.0, global_step=4)
        ns["_publish_round_record"](1, success=False, loss_rejected=True, n_pools=1)

        rec = orch.publication.get_round(1)["record"]
        self.assertEqual(rec["base_weights"], d0)
        self.assertEqual(rec["aggregate_weights"], d0)

    def test_quiet_round_without_updates_uses_same_base_and_aggregate_weights(self):
        root, orch = self._make_orch()
        w0 = np.arange(1, 5, dtype=np.float32)
        ns = self._base_publish_ns(root, orch, w0, None, step=0)
        orch.scheduling.save_round(1, state="closed", started_at=1000.0, global_step=0)
        ns["_publish_round_record"](1, success=False, loss_rejected=False, n_pools=0)

        rec = orch.publication.get_round(1)["record"]
        expected = digest_of({"model": _expected_model_hash(w0, None), "step": 0})
        self.assertEqual(rec["base_weights"], expected)
        self.assertEqual(rec["aggregate_weights"], expected)
        self.assertEqual(ns["_ROUND_BASE_STATE"]["digest"], expected)

    def test_reset_weights_and_promote_ema_and_reload_clear_cached_round_base_digest(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        root = Path(scratch.name)

        # 1) _reset_weights_to_init
        state = {"digest": "stale-digest"}
        ns_reset = _load(("_reset_round_base_digest", "_reset_weights_to_init"), {
            "os": os,
            "torch": _FakeTorch,
            "build_init_weights": lambda: _FakeTensor(np.zeros(4, dtype=np.float32)),
            "ENG_PARAMS": 4,
            "loss_ratchet_state": {},
            "_save_loss_state": lambda: None,
            "_WN_CACHE": {},
            "_OUTER": {"grad": None, "momentum": None, "rounds": 0},
            "OUTER_MOMENTUM_FILE": root / "outer_momentum.f32",
            "TARGET_TOKENS_PER_ROUND": 1000.0,
            "_ROUND_TOKENS": {"est": 1.0, "seen": 0},
            "_ROUND_WEIGHT": {"applied": 0.0},
            "_ROUND_TOKENS_FILE": root / "round_tokens.json",
            "_ROUND_BASE_STATE": state,
            "log": SimpleNamespace(warning=lambda *a, **k: None),
        })
        ns_reset["_reset_weights_to_init"]()
        self.assertIsNone(state["digest"])

        # 2) admin_promote_ema
        ema_w = root / "ema_weights.f32"
        np.ones(4, dtype=np.float32).tofile(ema_w)
        state = {"digest": "stale-before-ema"}
        ns_ema = _load(("_reset_round_base_digest", "admin_promote_ema"), {
            "Request": object,
            "HTTPException": Exception,
            "gc": gc,
            "_trim_heap": lambda: 0.0,
            "_admin_ok": lambda s: s == "ok",
            "_admin_secret": lambda r, s: s,
            "EMA_WEIGHTS_FILE": ema_w,
            "EMA_ENGRAM_FILE": root / "missing_engram.f32",
            "MODEL_SIZE": 4,
            "ENG_PARAMS": 2,
            "global_weights": _FakeTensor(np.zeros(4, dtype=np.float32)),
            "global_engram_weights": None,
            "global_step": 7,
            "last_hf_upload_time": 0,
            "_apply_lock": threading.Lock(),
            "shard_lock": threading.RLock(),
            "weights_lock": threading.RLock(),
            "round_state": {"is_aggregating": False},
            "flat_norm": lambda t: 1.0,
            "_load_f32_file_into_tensor": lambda path, tensor: True,
            "_OUTER": {"grad": None, "rounds": 1, "wte_zeroed": True},
            "OUTER_MOMENTUM_FILE": root / "outer_momentum.f32",
            "_EMA": {"pending_dt": 0.5, "updates": 2, "step": 7},
            "_release_weight_snapshot": lambda purge_ring=False: None,
            "loss_ratchet_state": {"lastAcceptedLoss": 1.0, "lastAcceptedStep": 7},
            "_save_loss_state": lambda: None,
            "save_latest_checkpoint": lambda: None,
            "upload_to_huggingface": lambda: False,
            "update_and_save_status": lambda **k: None,
            "_ROUND_BASE_STATE": state,
            "log": SimpleNamespace(warning=lambda *a, **k: None),
        })
        ns_ema["admin_promote_ema"](secret="ok", push=0)
        self.assertIsNone(state["digest"])

        # 3) reload_checkpoint
        step_w = root / "model_step_10.bin"
        np.arange(4, dtype=np.float32).tofile(step_w)
        state = {"digest": "stale-before-reload"}
        ns_reload = _load(("_reset_round_base_digest", "reload_checkpoint"), {
            "Request": object,
            "Optional": Optional,
            "HTTPException": Exception,
            "np": np,
            "os": os,
            "gc": gc,
            "torch": _FakeTorch,
            "_trim_heap": lambda: 0.0,
            "_admin_ok": lambda s: s == "ok",
            "_admin_secret": lambda r, s: s,
            "CHECKPOINT_DIR": root,
            "MODEL_SIZE": 4,
            "ENG_PARAMS": 2,
            "global_weights": _FakeTensor(np.zeros(4, dtype=np.float32)),
            "global_engram_weights": _FakeTensor(np.zeros(2, dtype=np.float32)),
            "global_step": 5,
            "round_state": {"is_aggregating": False},
            "_apply_lock": threading.Lock(),
            "shard_lock": threading.RLock(),
            "weights_lock": threading.RLock(),
            "_OUTER": {"grad": None, "rounds": 0},
            "OUTER_MOMENTUM_FILE": root / "outer_momentum.f32",
            "loss_ratchet_state": {"lastAcceptedLoss": 1.0, "lastAcceptedStep": 5},
            "_save_loss_state": lambda: None,
            "save_latest_checkpoint": lambda: None,
            "sync_huggingface_state": lambda: None,
            "update_and_save_status": lambda **k: None,
            "_ROUND_BASE_STATE": state,
            "log": SimpleNamespace(warning=lambda *a, **k: None),
        })
        ns_reload["reload_checkpoint"](step=10, secret="ok")
        self.assertIsNone(state["digest"])


if __name__ == "__main__":
    unittest.main()
