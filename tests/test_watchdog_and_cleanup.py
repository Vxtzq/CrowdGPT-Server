"""Regression tests for round_watchdog persistence, _pool_cleanup_tick, _cleanup_tick, and admin_list_clients."""
from __future__ import annotations

import ast
import logging
import os
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from server_source import SERVER_PY
SOURCE = SERVER_PY.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=str(SERVER_PY))


def _load_funcs(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            cloned = ast.copy_location(node, node)
            cloned.decorator_list = []
            body.append(cloned)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


class PoolCleanupTickTests(unittest.TestCase):
    def _make_ns(self, pools, active_clients, orch=None):
        log = logging.getLogger("test_pool_cleanup")
        log.addHandler(logging.NullHandler())
        removed = []
        ended = []
        ns = {
            "time": time,
            "log": log,
            "pool_lock": threading.RLock(),
            "pools": pools,
            "active_clients": active_clients,
            "client_pool_map": {c: pid for pid, p in pools.items() for c in p["clients"]},
            "FL_CONFIG": {"IP_TIMEOUT_S": 60},
            "MATCHMAKING": {
                "POOL_SIZE": 2,
                "FORMING_TIMEOUT_S": 3600,
                "BF16_SOLO_DISSOLVE_S": 1800,
                "FP32_SOLO_DISSOLVE_S": 3600,
                "POOL_COMPLETE_S": 14400,
            },
            "ORCH": orch,
            "_persist_pool_removed": removed.append,
            "_note_pool_end": lambda p, outcome, now=None: ended.append((p["pool_id"], outcome)),
            "_activate_pool": lambda _p: None,
            "_maybe_complete_pool": lambda _p: False,
            "_after_member_left": lambda _p, _why, _now: False,
            "_open_rescue_seat": lambda _p, _why, _now: False,
            "_spawn_pool_completion": lambda _p: None,
            "_user_id_from_key": lambda _c: None,
            "_client_ip_for": lambda _c: None,
            "PUB": SimpleNamespace(event=lambda *a, **kw: None),
        }
        _load_funcs(("_pool_cleanup_tick",), ns)
        return ns, removed, ended

    def test_forming_eviction_mirrors_leave_pool_to_sqlite(self):
        now = time.time()
        left_calls = []
        orch = SimpleNamespace(
            scheduling=SimpleNamespace(leave_pool=lambda pid, ck: left_calls.append((pid, ck)))
        )
        pools = {
            "p_form": {
                "pool_id": "p_form",
                "status": "forming",
                "clients": ["c_alive", "c_dead"],
                "hardware_sig": ("CUDA", 2, "bf16"),
                "created_at": now - 10,
            }
        }
        ns, removed, _ = self._make_ns(pools, {"c_alive": now, "c_dead": now - 300}, orch=orch)
        ns["_pool_cleanup_tick"]()
        self.assertEqual(pools["p_form"]["clients"], ["c_alive"])
        self.assertEqual(left_calls, [("p_form", "c_dead")])
        self.assertEqual(removed, [])

    def test_empty_training_pool_without_rescue_is_dropped_immediately(self):
        now = time.time()
        pools = {
            "p_empty": {
                "pool_id": "p_empty",
                "status": "training",
                "clients": ["c1", "c2"],
                "deltas": {},
                "activated_at": now - 120,
            }
        }
        ns, removed, ended = self._make_ns(pools, {"c1": now - 300, "c2": now - 300})
        ns["_pool_cleanup_tick"]()
        self.assertNotIn("p_empty", pools)
        self.assertEqual(removed, ["p_empty"])
        self.assertEqual(ended, [("p_empty", "abandoned")])


class CleanupTickLocksAndLiveDeltaTests(unittest.TestCase):
    def test_cleanup_tick_locks_liar_maps_prunes_engram_and_keeps_live_deltas_past_5h(self):
        class _CountingLock:
            def __init__(self):
                self.acquires = 0
                self.releases = 0

            def acquire(self):
                self.acquires += 1

            def release(self):
                self.releases += 1

        with tempfile.TemporaryDirectory() as tmp:
            ddir = Path(tmp) / "pending_deltas"
            ddir.mkdir()
            live_old = ddir / "delta_live_6h.bin"
            orphan_old = ddir / "delta_orphan_1h.bin"
            live_old.write_bytes(b"live")
            orphan_old.write_bytes(b"orphan")
            now = time.time()
            os.utime(live_old, (now - 6 * 3600, now - 6 * 3600))
            os.utime(orphan_old, (now - 3600, now - 3600))

            dl_lock = _CountingLock()
            el_lock = _CountingLock()
            dense_liars = {"stale": now - 25 * 3600, "fresh": now - 60}
            engram_liars = {"stale": now - 25 * 3600, "fresh": now - 60}

            log = logging.getLogger("test_cleanup_tick_p1")
            log.addHandler(logging.NullHandler())
            ns = {
                "os": os,
                "gc": SimpleNamespace(collect=lambda: 0),
                "time": time,
                "threading": threading,
                "Path": Path,
                "log": log,
                "DELTA_TEMP_DIR": ddir,
                "pool_lock": threading.RLock(),
                "shard_lock": threading.RLock(),
                "pools": {"p1": {"deltas": {"c1": str(live_old)}}},
                "ready_pools": [],
                "_inflight_agg_deltas": {},
                "round_state": {"current_round": 1},
                "_auth_rate_lock": threading.Lock(),
                "_register_attempts": {}, "_login_attempts": {},
                "_reset_requests": {}, "_reset_attempts": {}, "_proposal_create_attempts": {}, "_proposal_vote_attempts": {},
                "active_clients": {}, "_WAITERS": {},
                "client_hardware": {}, "client_last_submit": {},
                "blacklisted_subnets": {}, "banned_client_keys": {}, "banned_users": {},
                "db": {"tasks": {}, "shardMeta": {}, "pendingSubmissions": {}},
                "FL_CONFIG": {"IP_TIMEOUT_S": 900, "SHARD_TIMEOUT_S": 1800},
                "_DENSE_LIARS": dense_liars,
                "_DENSE_LIARS_LOCK": dl_lock,
                "_ENGRAM_LIARS": engram_liars,
                "_ENGRAM_LIARS_LOCK": el_lock,
                "_cleanup_expired_uploads": lambda: None,
                "_sweep_orphans": lambda: None,
                "_pool_cleanup_tick": lambda: None,
                "_trim_heap": lambda: 0.0,
            }
            _load_funcs(("_cleanup_tick",), ns)
            ns["_cleanup_tick"]()

            self.assertEqual((dl_lock.acquires, dl_lock.releases), (1, 1))
            self.assertEqual((el_lock.acquires, el_lock.releases), (1, 1))
            self.assertEqual(list(dense_liars.keys()), ["fresh"])
            self.assertEqual(list(engram_liars.keys()), ["fresh"])
            self.assertTrue(live_old.exists(), "delta referenced by live pool must survive >5h")
            self.assertFalse(orphan_old.exists(), "unreferenced >30m delta should be deleted")

    def test_cleanup_tick_prunes_submit_counters_of_old_rounds(self):
        # Keys are (round, client_key) and (round, subnet): the round is the first field.
        with tempfile.TemporaryDirectory() as tmp:
            ddir = Path(tmp) / "pending_deltas"
            ddir.mkdir()
            log = logging.getLogger("test_cleanup_tick_counts")
            log.addHandler(logging.NullHandler())
            per_client = {(5, "user:a"): 3, (8, "user:a"): 1, (10, "user:a"): 2}
            per_subnet = {(5, "1.2.3.0/24"): 3, (10, "1.2.3.0/24"): 2}
            ns = {
                "os": os, "gc": SimpleNamespace(collect=lambda: 0), "time": time,
                "threading": threading, "Path": Path, "log": log, "DELTA_TEMP_DIR": ddir,
                "pool_lock": threading.RLock(), "shard_lock": threading.RLock(),
                "pools": {}, "ready_pools": [], "_inflight_agg_deltas": {},
                "round_state": {"current_round": 10},
                "submit_counts_client": per_client, "submit_counts_subnet": per_subnet,
                "_auth_rate_lock": threading.Lock(),
                "_register_attempts": {}, "_login_attempts": {},
                "_reset_requests": {}, "_reset_attempts": {}, "_proposal_create_attempts": {}, "_proposal_vote_attempts": {},
                "active_clients": {}, "_WAITERS": {},
                "client_hardware": {}, "client_last_submit": {},
                "blacklisted_subnets": {}, "banned_client_keys": {}, "banned_users": {},
                "db": {"tasks": {}, "shardMeta": {}, "pendingSubmissions": {}},
                "FL_CONFIG": {"IP_TIMEOUT_S": 900, "SHARD_TIMEOUT_S": 1800},
                "_cleanup_expired_uploads": lambda: None, "_sweep_orphans": lambda: None,
                "_pool_cleanup_tick": lambda: None, "_trim_heap": lambda: 0.0,
            }
            _load_funcs(("_cleanup_tick",), ns)
            ns["_cleanup_tick"]()
            self.assertEqual(sorted(per_client), [(8, "user:a"), (10, "user:a")])
            self.assertEqual(sorted(per_subnet), [(10, "1.2.3.0/24")])


class RoundWatchdogParticipatingPersistTests(unittest.TestCase):
    def test_closed_round_persists_participating_clients_before_clear(self):
        class _StopLoop(BaseException):
            pass

        saved_rounds = []
        orch = SimpleNamespace(
            scheduling=SimpleNamespace(
                save_round=lambda *a, **kw: saved_rounds.append((a, kw))
            )
        )
        sleep_calls = {"n": 0}

        def _fake_sleep(_s):
            sleep_calls["n"] += 1
            if sleep_calls["n"] > 1:
                raise _StopLoop()

        log = logging.getLogger("test_watchdog_part")
        log.addHandler(logging.NullHandler())
        now = time.time()
        participants = {
            "user:alice": {"joined": now - 100, "submitted": True, "poolId": "p1"},
            "user:bob": {"joined": now - 90, "submitted": True, "poolId": "p1"},
        }
        ns = {
            "os": os,
            "time": SimpleNamespace(time=time.time, sleep=_fake_sleep),
            "threading": threading,
            "log": log,
            "shard_lock": threading.RLock(),
            "pool_lock": threading.RLock(),
            "_apply_lock": threading.Lock(),
            "pools": {},
            "ready_pools": [],
            "client_pool_map": {},
            "active_clients": {},
            "global_step": 10,
            "CROWDGPT_AGG_MODE": "online",
            "HARDEN": {"LOSS_CHECK_MODE": "off"},
            "ROUND_CONFIG": {"ULTIMATUM_THRESHOLD": 0.9, "ULTIMATUM_TIMEOUT_MIN": 30},
            "FL_CONFIG": {"IP_TIMEOUT_S": 900},
            "TARGET_TOKENS_PER_ROUND": 1000,
            "ONLINE_STEP_TOKENS": 0,
            "ROUND_WEIGHT_BUDGET": 1.0,
            "_ROUND_TOKENS": {"seen": 1000, "est": 1000.0},
            "_ROUND_WEIGHT": {"applied": 0.5},
            "current_data_shard": {"consumed": False},
            "data_position": {"permutation": []},
            "HF_ENABLED": False,
            "ORCH": orch,
            "round_state": {
                "current_round": 5,
                "round_start_time": now - 7200,
                "round_duration_hours": 1.0,
                "round_start_step": 8,
                "participating_clients": dict(participants),
                "is_aggregating": False,
                "force_end_at": None,
                "aggregations_this_round": 2,
                "last_aggregation_time": now - 10,
            },
            "_save_round_tokens": lambda: None,
            "_persist_round_state": lambda: None,
            "save_dataset_state": lambda: None,
            "_pub_round_end": lambda *a, **kw: None,
            "update_and_save_status": lambda *a, **kw: None,
            "_should_periodic_hf_upload": lambda _t: False,
        }
        _load_funcs(("round_watchdog",), ns)
        with self.assertRaises(_StopLoop):
            ns["round_watchdog"]()

        self.assertEqual(len(saved_rounds), 1)
        args, kwargs = saved_rounds[0]
        self.assertEqual(args[0], 5)
        self.assertEqual(kwargs["state"], "closed")
        self.assertEqual(kwargs["participating"], participants)
        self.assertEqual(ns["round_state"]["participating_clients"], {})


class AdminListClientsLockTests(unittest.TestCase):
    def test_admin_list_clients_reads_pool_counts_under_pool_lock(self):
        class _GuardedPools(dict):
            def __init__(self, lock, *a, **kw):
                super().__init__(*a, **kw)
                self._lock = lock

            def values(self):
                if not self._lock.held:
                    raise AssertionError("pools.values() iterated without pool_lock")
                return super().values()

        class _TrackLock:
            def __init__(self):
                self.held = False

            def __enter__(self):
                self.held = True
                return self

            def __exit__(self, *args):
                self.held = False

        plock = _TrackLock()
        now = time.time()
        pools = _GuardedPools(
            plock,
            {
                "p1": {"pool_id": "p1", "status": "forming", "clients": ["u1"], "chunk_idx": 0, "created_at": now},
                "p2": {"pool_id": "p2", "status": "training", "clients": ["u2"], "chunk_idx": 1, "created_at": now},
            },
        )
        ns = {
            "time": time,
            "datetime": datetime,
            "timezone": timezone,
            "Request": object,
            "HTTPException": RuntimeError,
            "pool_lock": plock,
            "pools": pools,
            "active_clients": {"u1": now, "u2": now},
            "client_hardware": {},
            "FL_CONFIG": {"IP_TIMEOUT_S": 900},
            "_admin_ok": lambda _s: True,
            "_admin_secret": lambda _r, _s: "ok",
            "_gpu_arch_class": lambda _g: "ampere",
            "_gpu_card_class": lambda _g: "rtx",
            "_force_fp32_arch": lambda _g: False,
            "_is_power_client": lambda _ck: False,
        }
        _load_funcs(("admin_list_clients",), ns)
        res = ns["admin_list_clients"](None, "ok")
        self.assertEqual(res["formingPools"], 1)
        self.assertEqual(res["trainingPools"], 1)
        self.assertEqual(res["activeClients"], 2)


if __name__ == "__main__":
    unittest.main()
