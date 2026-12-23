"""Regression tests for CROWDGPT_LOSS_CHECK_MODE in online aggregation mode."""
from __future__ import annotations

import ast
import gc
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
from unittest import mock
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional

import numpy as np

SERVER_DIR = Path(__file__).resolve().parents[1]
SERVER_PY = SERVER_DIR / "server.py"
TREE = ast.parse(SERVER_PY.read_text(encoding="utf-8"), filename=str(SERVER_PY))

if str(SERVER_DIR) not in sys.path:
    sys.path.insert(0, str(SERVER_DIR))

try:
    import torch
    import krum_stream
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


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


class _StopLoop(BaseException):
    pass


class DrainOnlineRollbackPointTests(unittest.TestCase):
    def _run_drain(self, mode, *, is_aggregating=False, force=False):
        events = []
        queue = [{"pool_id": "p1", "deltas": []}]
        ns = {
            "pool_lock": threading.Lock(),
            "_apply_lock": threading.Lock(),
            "_online_agg_queue": queue,
            "ONLINE_AGG_MAX_BATCH": 4,
            "HARDEN": {"LOSS_CHECK_MODE": mode},
            "round_state": {"is_aggregating": is_aggregating},
            "_persist_agg_started": lambda batch: events.append("started"),
            "_ensure_rollback_point": lambda: events.append("ensure_rollback"),
            "_wait_no_serving": lambda: events.append("wait_no_serving"),
            "apply_round_aggregation": lambda batch: events.append("apply"),
            "_persist_agg_finished": lambda batch: events.append("finished"),
            "_release_agg_deltas": lambda batch: events.append("release"),
        }
        _load(("_drain_online_agg_queue",), ns)
        ns["_drain_online_agg_queue"](force=force)
        return events, queue

    def test_enforce_mode_ensures_rollback_point_before_applying(self):
        events, queue = self._run_drain("enforce")
        self.assertIn("ensure_rollback", events)
        self.assertLess(events.index("ensure_rollback"), events.index("apply"))
        self.assertEqual(queue, [])

    def test_off_and_log_modes_skip_ensure_rollback_point(self):
        for mode in ("off", "log"):
            with self.subTest(mode=mode):
                events, _ = self._run_drain(mode)
                self.assertNotIn("ensure_rollback", events)

    def test_background_drain_defers_while_round_is_aggregating_unless_forced(self):
        events, queue = self._run_drain("enforce", is_aggregating=True, force=False)
        self.assertEqual(events, [])
        self.assertEqual(len(queue), 1)

        events_forced, queue_forced = self._run_drain("enforce", is_aggregating=True, force=True)
        self.assertIn("apply", events_forced)
        self.assertEqual(queue_forced, [])

    def test_non_dict_round_state_mock_does_not_block_drain(self):
        events = []
        queue = [{"pool_id": "p1", "deltas": []}]
        ns = {
            "pool_lock": threading.Lock(),
            "_apply_lock": threading.Lock(),
            "_online_agg_queue": queue,
            "ONLINE_AGG_MAX_BATCH": 4,
            "HARDEN": mock.MagicMock(name="HARDEN"),
            "round_state": mock.MagicMock(name="round_state"),
            "_persist_agg_started": lambda batch: events.append("started"),
            "_wait_no_serving": lambda: events.append("wait_no_serving"),
            "apply_round_aggregation": lambda batch: events.append("apply"),
            "_persist_agg_finished": lambda batch: events.append("finished"),
            "_release_agg_deltas": lambda batch: events.append("release"),
        }
        _load(("_drain_online_agg_queue",), ns)
        ns["_drain_online_agg_queue"]()
        self.assertIn("apply", events)
        self.assertEqual(queue, [])


class PeriodicHfUploadEnforceGatingTests(unittest.TestCase):
    def _check(self, agg_mode, loss_mode):
        ns = {
            "Optional": Optional,
            "time": time,
            "HF_ENABLED": True,
            "CROWDGPT_AGG_MODE": agg_mode,
            "HARDEN": {"LOSS_CHECK_MODE": loss_mode},
            "round_state": {"is_aggregating": False},
            "hf_upload_lock": threading.Lock(),
            "global_step": 50,
            "hf_revision_global_step": 10,
            "_last_periodic_hf_attempt": 0.0,
            "last_hf_upload_time": 0.0,
            "MODEL_VERSION": "v1.7",
            "HF_UPLOAD_MAX_STEPS": 20,
            "HF_UPLOAD_MIN_INTERVAL_S": 60.0,
            "HF_UPLOAD_INTERVAL_HOURS": 0.0,
        }
        _load(("_should_periodic_hf_upload", "_hf_upload_steps"), ns)
        return ns["_should_periodic_hf_upload"](now_ts=10_000.0)

    def test_periodic_hf_upload_disabled_in_online_enforce_mode(self):
        self.assertFalse(self._check("online", "enforce"))
        self.assertTrue(self._check("online", "log"))
        self.assertTrue(self._check("online", "off"))
        self.assertTrue(self._check("round", "enforce"))


class OnlineRoundWatchdogLossCheckTests(unittest.TestCase):
    def _run_one_round_end(self, *, mode, check_result=True, rollback_step=None,
                           last_saved_step=None, drain_raises=False):
        calls = []
        pub_end = []
        started_threads = []

        class _FakeThread:
            def __init__(self, target=None, daemon=None, **kw):
                self.target = target
                self.daemon = daemon

            def start(self):
                started_threads.append(self.target)

        sleep_calls = {"n": 0}

        def _fake_sleep(_s):
            sleep_calls["n"] += 1
            if sleep_calls["n"] > 1:
                raise _StopLoop()

        def _fake_loss_check(step_before):
            calls.append(("loss_check", step_before))
            if not check_result and rollback_step is not None:
                ns["global_step"] = rollback_step
            return check_result

        def _fake_drain(force=False):
            calls.append(("drain", force))
            if drain_raises:
                raise RuntimeError("boom before ended_step")
            ns["_ROUND_TOKENS"]["seen"] = 50_000_000

        ns = {
            "os": os,
            "time": SimpleNamespace(time=lambda: 10_000.0, sleep=_fake_sleep),
            "threading": SimpleNamespace(Thread=_FakeThread),
            "log": logging.getLogger("test_online_watchdog"),
            "ORCH": None,
            "HF_ENABLED": True,
            "CROWDGPT_AGG_MODE": "online",
            "ONLINE_STEP_TOKENS": 50_000_000,
            "TARGET_TOKENS_PER_ROUND": 100_000_000,
            "ROUND_WEIGHT_BUDGET": 1.0,
            "FL_CONFIG": {"IP_TIMEOUT_S": 60},
            "ROUND_CONFIG": {"ULTIMATUM_THRESHOLD": 0.9, "ULTIMATUM_TIMEOUT_MIN": 10},
            "HARDEN": {"LOSS_CHECK_MODE": mode},
            "shard_lock": threading.RLock(),
            "pool_lock": threading.Lock(),
            "_apply_lock": threading.Lock(),
            "pools": {},
            "ready_pools": [],
            "client_pool_map": {},
            "active_clients": {},
            "current_data_shard": {"consumed": False},
            "data_position": {"permutation": [0, 1], "permutationPos": 1, "consumed_through_pos": -1},
            "global_step": 15,
            "_LAST_SAVED_STEP": last_saved_step,
            "loss_ratchet_state": {"lastAcceptedLoss": 2.5, "lastAcceptedStep": 9},
            "_ROUND_TOKENS": {"est": 100_000_000.0, "seen": 0},
            "_ROUND_WEIGHT": {"applied": 0.5},
            "round_state": {
                "current_round": 4,
                "round_start_time": 0.0,
                "round_start_step": 10,
                "round_duration_hours": 1.0,
                "participating_clients": {},
                "is_aggregating": False,
                "force_end_at": None,
            },
            "_drain_online_agg_queue": _fake_drain,
            "_finish_with_loss_check": _fake_loss_check,
            "_save_round_tokens": lambda: calls.append(("save_round_tokens",)),
            "_persist_round_state": lambda *a, **k: calls.append(("persist_round_state",)),
            "save_dataset_state": lambda: calls.append(("save_dataset_state",)),
            "_pub_round_end": lambda rnd, succ, rej, n_pools, weight_digests=None: pub_end.append((rnd, succ, rej, n_pools)),
            "update_and_save_status": lambda push_hf=False: calls.append(("status", push_hf)),
            "_bg_hf_upload_and_status": lambda: calls.append(("bg_hf",)),
        }
        _load(("round_watchdog",), ns)
        with self.assertRaises(_StopLoop):
            ns["round_watchdog"]()
        return ns, calls, pub_end, started_threads

    def test_online_round_end_evaluates_loss_in_log_mode_and_advances_start_step(self):
        ns, calls, pub_end, threads = self._run_one_round_end(mode="log", check_result=True)
        self.assertIn(("drain", True), calls)
        self.assertIn(("loss_check", 10), calls)
        self.assertLess(calls.index(("drain", True)), calls.index(("loss_check", 10)))
        self.assertEqual(pub_end, [(4, True, False, 0)])
        self.assertEqual(ns["round_state"]["round_start_step"], 15)
        self.assertEqual(ns["round_state"]["current_round"], 5)
        self.assertEqual(len(threads), 1)

    def test_online_round_end_enforce_rejection_keeps_success_false_and_skips_hf_upload(self):
        ns, calls, pub_end, threads = self._run_one_round_end(
            mode="enforce", check_result=False, rollback_step=12, last_saved_step=12
        )
        # Enforce mode prefers _LAST_SAVED_STEP (matching model_latest.bin on disk) over stale round_start_step.
        self.assertIn(("loss_check", 12), calls)
        self.assertEqual(pub_end, [(4, False, True, 0)])
        self.assertEqual(ns["global_step"], 12)
        self.assertEqual(ns["round_state"]["round_start_step"], 12)
        self.assertEqual(threads, [])

    def test_online_round_end_skips_loss_check_when_mode_is_off(self):
        ns, calls, pub_end, threads = self._run_one_round_end(mode="off")
        self.assertFalse(any(c[0] == "loss_check" for c in calls))
        self.assertEqual(pub_end, [(4, True, False, 0)])
        self.assertEqual(ns["round_state"]["round_start_step"], 15)
        self.assertEqual(len(threads), 1)

    def test_round_watchdog_exception_before_ended_step_recovers_without_unbound_local(self):
        ns, calls, _, _ = self._run_one_round_end(mode="enforce", drain_raises=True)
        self.assertFalse(ns["round_state"]["is_aggregating"])
        self.assertEqual(ns["round_state"]["current_round"], 5)
        self.assertEqual(ns["round_state"]["round_start_step"], 15)
        self.assertEqual(ns["round_state"]["round_start_time"], 10_000.0)
        self.assertIn(("persist_round_state",), calls)


class FinishWithLossCheckRollbackTests(unittest.TestCase):
    def test_enforce_rollback_clears_outer_ema_snapshot_and_persists_step(self):
        with tempfile.TemporaryDirectory() as tmp:
            omf = Path(tmp) / "outer_momentum.f32"
            omf_meta = omf.with_suffix(".meta.json")
            omf.write_bytes(b"momentum")
            omf_meta.write_text("{}", encoding="utf-8")

            events = []
            unlinked = []
            ns = {
                "math": math,
                "datetime": datetime,
                "timezone": timezone,
                "log": logging.getLogger("test_loss_rollback"),
                "HARDEN": {"LOSS_CHECK_MODE": "enforce", "LOSS_FAIL_OPEN": False, "LOSS_TOLERANCE": 0.01},
                "global_step": 15,
                "loss_ratchet_state": {"lastAcceptedLoss": 2.0, "lastAcceptedStep": 10, "history": []},
                "_apply_lock": threading.Lock(),
                "shard_lock": threading.RLock(),
                "weights_lock": threading.RLock(),
                "stats_lock": threading.Lock(),
                "_OUTER": {"grad": "stale", "rounds": 5, "wte_zeroed": True},
                "OUTER_MOMENTUM_FILE": omf,
                "_WEIGHT_SNAPSHOTS": {9: {"step": 9}, 10: {"step": 10}, 15: {"step": 15}},
                "_snapshot_unlink": lambda s: unlinked.append(s["step"]) if s else None,
                "PUB": SimpleNamespace(event=lambda *a, **k: events.append(("pub", a[0]))),
                "_stage_candidate": lambda: {"modelUrl": "http://example/m"},
                "_query_evaluator": lambda step, cand: 2.5,  # delta +0.5 > tol 0.01 -> reject
                "_clear_candidate": lambda: events.append("clear_candidate"),
                "load_model_weights": lambda: events.append("load_model") or True,
                "load_engram_weights": lambda: events.append("load_engram") or True,
                "_reset_weight_ema": lambda: events.append("reset_ema"),
                "_reset_round_base_digest": lambda: events.append("reset_digest"),
                "_release_weight_snapshot": lambda: events.append("release_snapshot"),
                "save_global_state": lambda: events.append(("save_global_state", ns["global_step"])),
                "_save_loss_state": lambda: events.append("save_loss_state"),
                "handle_checkpoints": lambda: events.append("handle_checkpoints"),
            }
            _load(("_finish_with_loss_check",), ns)
            ok = ns["_finish_with_loss_check"](10)

            self.assertFalse(ok)
            self.assertEqual(ns["global_step"], 10)
            self.assertEqual(ns["_OUTER"], {"grad": None, "rounds": 0, "wte_zeroed": False})
            self.assertFalse(omf.exists())
            self.assertFalse(omf_meta.exists())
            self.assertIn("reset_ema", events)
            self.assertIn("reset_digest", events)
            self.assertIn("release_snapshot", events)
            self.assertIn(("save_global_state", 10), events)
            self.assertEqual(sorted(unlinked), [10, 15])
            self.assertEqual(list(ns["_WEIGHT_SNAPSHOTS"].keys()), [9])
            self.assertNotIn("handle_checkpoints", events)

    def test_failed_rollback_reload_does_not_rewind_step_or_persist_mismatched_state(self):
        events = []
        ns = {
            "math": math,
            "datetime": datetime,
            "timezone": timezone,
            "log": logging.getLogger("test_loss_rollback_fail"),
            "HARDEN": {"LOSS_CHECK_MODE": "enforce", "LOSS_FAIL_OPEN": False, "LOSS_TOLERANCE": 0.01},
            "global_step": 15,
            "loss_ratchet_state": {"lastAcceptedLoss": 2.0, "lastAcceptedStep": 10, "history": []},
            "_apply_lock": threading.Lock(),
            "shard_lock": threading.RLock(),
            "weights_lock": threading.RLock(),
            "stats_lock": threading.Lock(),
            "PUB": SimpleNamespace(event=lambda *a, **k: None),
            "_stage_candidate": lambda: {"modelUrl": "http://example/m"},
            "_query_evaluator": lambda step, cand: 2.5,
            "_clear_candidate": lambda: None,
            "load_model_weights": lambda: False,
            "load_engram_weights": lambda: True,
            "save_global_state": lambda: events.append("save_global_state"),
            "_save_loss_state": lambda: events.append("save_loss_state"),
            "handle_checkpoints": lambda: events.append("handle_checkpoints"),
        }
        _load(("_finish_with_loss_check",), ns)
        self.assertFalse(ns["_finish_with_loss_check"](10))
        self.assertEqual(ns["global_step"], 15)
        self.assertNotIn("save_global_state", events)
        self.assertIn("save_loss_state", events)

    def test_admin_loss_ratchet_switching_to_enforce_refreshes_rollback_point(self):
        saved = []

        class _HTTPException(Exception):
            def __init__(self, status_code, detail=None):
                super().__init__(status_code, detail)
                self.status_code = status_code

        ns = {
            "Request": object,
            "HTTPException": _HTTPException,
            "log": logging.getLogger("test_admin_lr"),
            "_admin_secret": lambda req, sec="": sec,
            "_admin_ok": lambda sec: sec == "ok",
            "_apply_lock": threading.Lock(),
            "shard_lock": threading.RLock(),
            "global_step": 17,
            "round_state": {"is_aggregating": False, "round_start_step": 10},
            "HARDEN": {"LOSS_CHECK_MODE": "off", "LOSS_FAIL_OPEN": True, "LOSS_TOLERANCE": 0.05, "LOSS_CHECK_URL": ""},
            "loss_ratchet_state": {"lastAcceptedLoss": None, "lastAcceptedStep": None, "history": []},
            "save_latest_checkpoint": lambda: saved.append(ns["global_step"]),
        }
        _load(("admin_loss_ratchet",), ns)
        res = ns["admin_loss_ratchet"](secret="ok", mode="enforce")
        self.assertEqual(res["mode"], "enforce")
        self.assertEqual(saved, [17])
        self.assertEqual(ns["round_state"]["round_start_step"], 17)


@unittest.skipUnless(HAS_TORCH, "needs torch")
class OnlineApplyCheckpointGatingTests(unittest.TestCase):
    def _run_apply(self, *, agg_mode, loss_mode):
        model_size = 8
        eng_dim = 2
        eng_buckets = 4
        with tempfile.TemporaryDirectory() as tmp:
            delta_path = Path(tmp) / "d0.bin"
            meta = json.dumps({"tokensProcessed": 1000, "optimizerSteps": 2}).encode("utf-8")
            vec = torch.full((model_size,), 0.05, dtype=torch.float32).to(torch.bfloat16)
            with open(delta_path, "wb") as f:
                f.write(struct.pack("<I", len(meta)))
                f.write(meta)
                f.write(vec.view(torch.uint16).numpy().tobytes())
                f.write(struct.pack("<I", 0))

            checkpoints = []
            ns = {
                "os": os, "gc": gc, "math": math, "time": time, "struct": struct, "json": json,
                "traceback": __import__("traceback"),
                "np": np, "torch": torch, "List": List, "Dict": Dict, "Optional": Optional,
                "Path": Path,
                "log": logging.getLogger("test_online_apply_ckpt"),
                "open_delta": krum_stream.open_delta,
                "stream_add_base_delta": krum_stream.stream_add_base_delta,
                "stream_add_base_delta_pair": krum_stream.stream_add_base_delta_pair,
                "MODEL_SIZE": model_size,
                "MODEL_CONFIG": {"vocabSize": 2, "dim": eng_dim, "engramDim": eng_dim, "maxSeqLen": 64},
                "ENG_DIM": eng_dim,
                "ENG_NUM_BUCKETS": eng_buckets,
                "ENG_PARAMS": eng_dim * eng_buckets,
                "global_weights": torch.ones(model_size, dtype=torch.float32),
                "global_engram_weights": torch.zeros(eng_dim * eng_buckets, dtype=torch.float32),
                "global_step": 0,
                "WSD": None,
                "_wsd_progress": None,
                "CROWDGPT_AGG_MODE": agg_mode,
                "ONLINE_STEP_TOKENS": 0,
                "AGG_CHECKPOINT_EVERY": 1,
                "ROUND_WEIGHT_BUDGET": 1.0,
                "_ROUND_TOKENS": {"est": 1000.0, "seen": 0},
                "_ROUND_WEIGHT": {"applied": 0.0},
                "_WEIGHT_SNAPSHOTS": {},
                "_LAST_SAVED_STEP": 0,
                "HARDEN": {
                    "LOSS_CHECK_MODE": loss_mode,
                    "ENGRAM_FULL_TRUST_WEIGHT": 1.0,
                    "ENGRAM_ROW_NORM_MAX": 10.0,
                },
                "FL_CONFIG": {
                    "WEIGHT_DECAY": 0.0, "SERVER_LR": 1.0, "MIN_LR_MULT": 1.0,
                    "MAX_DELTA_APPLY_NORM": 100.0, "MAX_WEIGHT_NORM": 1e6,
                },
                "CROSS_CHECK": {"TARGET_LOCAL_STEPS": 10, "TARGET_BATCH_SIZE": 2, "TARGET_ACCUM_STEPS": 2},
                "POWER_POOL_ID": "power_solo",
                "CROWDGPT_OUTER_MOMENTUM": 0.0,
                "OUTER_MOMENTUM_FILE": Path(tmp) / "outer.f32",
                "_OUTER": {"grad": None, "momentum": None, "rounds": 0},
                "_ANCHOR": {"step": None, "every": 0, "rounds": 0, "lastLoss": None},
                "_ANCHOR_FN": None,
                "OUTER_MEMMAP_EVICT_BELOW_GB": 0.0,
                "shard_lock": threading.RLock(),
                "weights_lock": threading.RLock(),
                "stats_lock": threading.Lock(),
                "PUB": SimpleNamespace(event=lambda *a, **k: None),
                "_any_sparse": lambda deltas: False,
                "_delta_metadata": lambda p: {"tokensProcessed": 1000, "optimizerSteps": 2, "delta_norm": 1.0},
                "_delta_opt_steps": lambda md: 2,
                "_mem_guard": lambda *a, **k: True,
                "_note_pool_lags": lambda *a, **k: [],
                "_outer_grad_buffer": lambda *a, **k: None,
                "_should_anchor": lambda *a, **k: False,
                "_wte_param_slice_end": lambda: 0,
                "anchor_every": lambda: 0,
                "outer_momentum": lambda: 0.0,
                "wte_outer_momentum": lambda: 0.0,
                "_compute_norm_server": lambda path, size: 1.0,
                "_server_lr": lambda step: 1.0,
                "_round_ref_steps": lambda s: 2,
                "_pool_token_count": lambda pr: 1000,
                "_pool_verified_tokens": lambda pr: 1000,
                "_step_scale": lambda nref, md: 1.0,
                "_outer_scales": lambda **k: {},
                "_open_base_delta_band_reader": None,
                "_update_weight_ema": lambda *a, **k: None,
                "_apply_engram_tails_streaming": lambda *a, **k: None,
                "_publish_weight_snapshot": lambda: False,
                "_release_weight_snapshot": lambda: None,
                "_restore_tensor_from_bf16_file": lambda *a, **k: False,
                "_avail_mem_gb": lambda: 16.0,
                "_evict_memmap": lambda *a, **k: None,
                "_trim_heap": lambda: 0.0,
                "flat_norm": lambda t: float(t.norm().item()),
                "save_global_state": lambda: None,
                "load_model_weights": lambda: True,
                "load_engram_weights": lambda: True,
                "handle_checkpoints": lambda: checkpoints.append(ns["global_step"]),
            }
            _load(("apply_round_aggregation",), ns)
            pool_entry = {"pool_id": "p1", "deltas": [(str(delta_path), 1.0)], "target_steps": 10, "target_bs": 2}
            ns["apply_round_aggregation"]([pool_entry])
            return checkpoints

    def test_online_checkpoints_in_off_and_log_and_defers_in_enforce(self):
        self.assertEqual(self._run_apply(agg_mode="online", loss_mode="off"), [1])
        self.assertEqual(self._run_apply(agg_mode="online", loss_mode="log"), [1])
        self.assertEqual(self._run_apply(agg_mode="online", loss_mode="enforce"), [])

    def test_round_mode_only_checkpoints_in_apply_when_loss_check_off(self):
        self.assertEqual(self._run_apply(agg_mode="round", loss_mode="off"), [1])
        self.assertEqual(self._run_apply(agg_mode="round", loss_mode="log"), [])
        self.assertEqual(self._run_apply(agg_mode="round", loss_mode="enforce"), [])


if __name__ == "__main__":
    unittest.main()
