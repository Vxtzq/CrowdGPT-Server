"""State-safety regressions: importing server.py must not overwrite state, users.json
writes are atomic, the cleanup thread survives races, and missing weights are reported.

Like test_reload_checkpoint.py, these tests do not import server.py (importing it
used to overwrite users.json and global_state.json). They extract the real
functions with ``ast`` and run them in a namespace that stands in for the module.

Run:  python3 -m unittest discover -s tests -v
"""
import ast
import gc
import hashlib
import json
import logging
import os
import re
import tempfile
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from server_source import SERVER_PY
TREE = ast.parse(SERVER_PY.read_text(encoding="utf-8"))


def _function(name):
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == name:
            return node
    raise AssertionError(f"{name} not found in server.py")


def _load(names, ns):
    funcs = []
    for name in names:
        fn = _function(name)
        fn.decorator_list = []
        funcs.append(fn)
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


def _calls_atexit_register(node):
    return any(
        isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "register"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "atexit"
        for n in ast.walk(node)
    )


class _FakeTorch:
    @staticmethod
    def from_numpy(arr):
        return arr


class ExitHookTest(unittest.TestCase):
    def test_import_does_not_register_exit_save(self):
        top_level = [n for n in TREE.body if not isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))]
        self.assertFalse(any(_calls_atexit_register(n) for n in top_level))

    def test_startup_registers_exit_save(self):
        self.assertTrue(_calls_atexit_register(_function("startup")))

    def test_shutdown_saves_once(self):
        # uvicorn re-raises SIGTERM after shutdown, so atexit hooks never run; shutdown() must save.
        calls = []
        atexit_stub = type("A", (), {"unregister": staticmethod(lambda fn: calls.append(("unregister", fn)))})
        save = lambda: calls.append("save")
        ns = _load(("shutdown",), {"atexit": atexit_stub, "emergency_save": save})
        ns["shutdown"]()
        self.assertEqual(calls, [("unregister", save), "save"])


class UsersDbTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "users.json"
        self.ns = _load(
            ("_write_json_atomic", "save_users_db", "load_users_db", "_hash_stored_sessions", "_session_key"),
            {"json": json, "os": os, "Path": Path, "log": logging.getLogger("test"), "hashlib": hashlib,
             "_SESSION_KEY": re.compile(r"[0-9a-f]{64}"),
             "USERS_DB_FILE": self.path, "users_db": {"users": {}, "tokens": {}}},
        )

    def tearDown(self):
        self.tmp.cleanup()

    def test_save_then_load_round_trips_without_temp_file(self):
        self.ns["users_db"] = {"users": {"u1": {"name": "a"}}, "tokens": {}}
        self.ns["save_users_db"]()
        self.assertFalse(self.path.with_suffix(".json.tmp").exists())
        self.ns["users_db"] = {}
        self.ns["load_users_db"]()
        self.assertEqual(self.ns["users_db"]["users"], {"u1": {"name": "a"}})

    def test_unreadable_file_raises_instead_of_starting_empty(self):
        self.path.write_text('{"users": {"u1"', encoding="utf-8")
        self.ns["users_db"] = {"users": {"keep": {}}, "tokens": {}}
        with self.assertRaises(json.JSONDecodeError):
            self.ns["load_users_db"]()
        self.assertEqual(self.ns["users_db"]["users"], {"keep": {}})
        self.assertEqual(self.path.read_text(encoding="utf-8"), '{"users": {"u1"')


class _VanishingFile:
    def stat(self):
        raise FileNotFoundError("removed by aggregation")

    def unlink(self):
        raise AssertionError("must not unlink a file it could not stat")


class _DeltaDir:
    def glob(self, _pattern):
        return [_VanishingFile()]


class CleanupTest(unittest.TestCase):
    def _ns(self):
        noop = lambda *a, **k: None  # noqa: E731
        return _load(("cleanup_loop", "_cleanup_tick"), {
            "time": time, "_trim_heap": noop, "gc": type("G", (), {"collect": staticmethod(noop)}),
            "log": logging.getLogger("test"), "_auth_rate_lock": threading.Lock(),
            "_register_attempts": {}, "_login_attempts": {}, "_reset_requests": {}, "_reset_attempts": {}, "_proposal_create_attempts": {}, "_proposal_vote_attempts": {},
            "active_clients": {}, "_WAITERS": {},
            "client_hardware": {}, "client_last_submit": {}, "blacklisted_subnets": {},
            "banned_client_keys": {}, "banned_users": {"old": {"until": 1.0}, "live": {"until": None}},
            "db": {"tasks": {}, "shardMeta": {}, "pendingSubmissions": {}},
            "FL_CONFIG": {"IP_TIMEOUT_S": 60, "SHARD_TIMEOUT_S": 60, "CLEANUP_INTERVAL_S": 0},
            "DELTA_TEMP_DIR": _DeltaDir(), "_cleanup_expired_uploads": noop,
            "_sweep_orphans": noop, "_pool_cleanup_tick": noop,
            # _cleanup_tick sweeps orphans under pool_lock against live pools/deltas
            "pool_lock": threading.Lock(), "pools": {}, "ready_pools": [], "_inflight_agg_deltas": {},
        })

    def test_tick_survives_delta_file_vanishing_and_expires_bans(self):
        ns = self._ns()
        ns["_cleanup_tick"]()
        self.assertEqual(set(ns["banned_users"]), {"live"})

    def test_tick_prunes_composite_tickets_by_task_and_expired_tickets(self):
        ns = self._ns()
        _load(("_ticket_key",), ns)
        ticket_key = ns["_ticket_key"]
        now = time.time()
        old_ms = int((now - 80 * 3600) * 1000)
        fresh_ms = int((now - 60) * 1000)
        ns["db"]["tasks"]["round_1_old"] = {"createdAt": old_ms}
        ns["db"]["tasks"]["round_2_live"] = {"createdAt": fresh_ms}

        class _Ticket:
            def __init__(self, task_id, expires_at):
                self.task_id = task_id
                self.expires_at = expires_at

        lock_events = []

        class _TrackLock:
            def acquire(self):
                lock_events.append("acquire")

            def release(self):
                lock_events.append("release")

        ns["shard_lock"] = _TrackLock()
        ns["tickets_by_task"] = {
            ticket_key("user:a", "round_1_old"): _Ticket("round_1_old", now + 3600),
            ticket_key("user:b", "round_1_old"): object(),  # no expires_at/task_id attrs
            "round_1_old": object(),  # legacy bare task_id key
            ticket_key("user:c", "round_2_live"): _Ticket("round_2_live", now - 10),
            ticket_key("user:d", "round_2_live"): _Ticket("round_2_live", now + 3600),
            ticket_key("user:e", "round_2_live"): _Ticket("round_2_live", False),
            ticket_key("user:f", "round_2_live"): _Ticket("round_2_live", None),
            ticket_key("ip:1.2.3.4", "round_0_gone"): _Ticket("round_0_gone", now - 60),
        }

        ns["_cleanup_tick"]()

        self.assertNotIn("round_1_old", ns["db"]["tasks"])
        self.assertIn("round_2_live", ns["db"]["tasks"])
        self.assertEqual(
            set(ns["tickets_by_task"].keys()),
            {
                ticket_key("user:d", "round_2_live"),
                ticket_key("user:e", "round_2_live"),
                ticket_key("user:f", "round_2_live"),
            },
        )
        self.assertEqual(lock_events, ["acquire", "release"])

        # Also works when shard_lock is absent from isolated test namespaces.
        ns_unlocked = self._ns()
        ns_unlocked["tickets_by_task"] = {
            ticket_key("user:x", "round_9"): _Ticket("round_9", now - 5),
            ticket_key("user:y", "round_9"): _Ticket("round_9", now + 3600),
        }
        ns_unlocked["_cleanup_tick"]()
        self.assertEqual(
            list(ns_unlocked["tickets_by_task"].keys()),
            [ticket_key("user:y", "round_9")],
        )

    def test_loop_keeps_running_after_a_failed_tick(self):
        ns = self._ns()
        calls = []

        def tick():
            calls.append(1)
            if len(calls) == 1:
                raise KeyError("raced")
            raise SystemExit  # stop the infinite loop after the second pass

        ns["_cleanup_tick"] = tick
        with self.assertLogs("test", level="ERROR"):
            with self.assertRaises(SystemExit):
                ns["cleanup_loop"]()
        self.assertEqual(len(calls), 2)


class TicketForTaskLockTest(unittest.TestCase):
    def test_ticket_for_task_acquires_shard_lock_for_lookup_and_expiry_pop(self):
        events = []

        class _TrackLock:
            def acquire(self):
                events.append("acquire")

            def release(self):
                events.append("release")

        class _Ticket:
            def __init__(self, expires_at):
                self.expires_at = expires_at

        now = time.time()
        live = _Ticket(now + 3600)
        expired = _Ticket(now - 10)
        ns = _load(("_ticket_key", "_ticket_for_task"), {
            "time": time,
            "shard_lock": _TrackLock(),
            "tickets_by_task": {},
        })
        tkey = ns["_ticket_key"]
        ns["tickets_by_task"][tkey("user:a", "task_live")] = live
        ns["tickets_by_task"][tkey("user:a", "task_old")] = expired

        self.assertIsNone(ns["_ticket_for_task"]("user:a", ""))
        self.assertEqual(events, [])

        self.assertIs(ns["_ticket_for_task"]("user:a", "task_live"), live)
        self.assertEqual(events, ["acquire", "release"])

        self.assertIsNone(ns["_ticket_for_task"]("user:a", "task_old"))
        self.assertNotIn(tkey("user:a", "task_old"), ns["tickets_by_task"])
        self.assertEqual(events, ["acquire", "release", "acquire", "release"])

        self.assertIsNone(ns["_ticket_for_task"]("user:a", "missing"))
        self.assertEqual(events, ["acquire", "release"] * 3)

    def test_ticket_for_task_works_without_shard_lock_in_isolated_namespace(self):
        class _Ticket:
            def __init__(self, expires_at):
                self.expires_at = expires_at

        live = _Ticket(time.time() + 3600)
        ns = _load(("_ticket_key", "_ticket_for_task"), {
            "time": time,
            "tickets_by_task": {},
        })
        ns["tickets_by_task"][ns["_ticket_key"]("user:b", "task_1")] = live
        self.assertIs(ns["_ticket_for_task"]("user:b", "task_1"), live)


class LoadWeightsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "model_latest.bin"
        self.ns = _load(("load_model_weights",), {
            "np": np, "torch": _FakeTorch, "log": logging.getLogger("test"),
            "LATEST_CHECKPOINT_FILE": self.path, "MODEL_SIZE": 4, "global_weights": None,
        })

    def tearDown(self):
        self.tmp.cleanup()

    def test_missing_file_returns_false(self):
        self.assertFalse(self.ns["load_model_weights"]())

    def test_short_file_returns_false(self):
        np.zeros(3, dtype=np.float32).tofile(self.path)
        self.assertFalse(self.ns["load_model_weights"]())
        self.assertIsNone(self.ns["global_weights"])

    def test_good_file_returns_true(self):
        np.arange(4, dtype=np.float32).tofile(self.path)
        self.assertTrue(self.ns["load_model_weights"]())
        self.assertEqual(list(self.ns["global_weights"]), [0, 1, 2, 3])


class _Weights:
    """Enough of a torch tensor for handle_checkpoints: slice, .cpu().float().numpy()."""

    def __init__(self, values):
        self.values = np.asarray(values, dtype=np.float32)

    def __getitem__(self, key):
        return _Weights(self.values[key])

    def cpu(self):
        return self

    def float(self):
        return self

    def numpy(self):
        return self.values


class StepCheckpointTest(unittest.TestCase):
    def test_step_file_stays_inside_the_checkpoint_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = _load(("_step_file",), {"os": os, "Path": Path, "CHECKPOINT_DIR": Path(tmp)})
            self.assertEqual(ns["_step_file"]("model", 7), Path(os.path.abspath(tmp)) / "model_step_7.bin")
            with self.assertRaises(ValueError):
                ns["_step_file"]("../model", 7)
            with self.assertRaises(ValueError):
                ns["_step_file"]("model", "../7")

    def test_step_files_are_renamed_into_place_and_linked(self):
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            fallback = []
            ns = _load(("_step_file", "_link_latest", "handle_checkpoints"), {
                "os": os, "json": json, "Path": Path, "gc": gc, "datetime": datetime, "timezone": timezone,
                "_trim_heap": lambda: 0.0, "log": logging.getLogger("test"),
                "CHECKPOINT_DIR": ckpt, "global_step": 7, "MODEL_SIZE": 4, "ENG_PARAMS": 3,
                "global_weights": _Weights([1, 2, 3, 4]), "global_engram_weights": _Weights([5, 6, 7]),
                "LATEST_CHECKPOINT_FILE": ckpt / "model_latest.bin",
                "ENGRAM_CHECKPOINT_FILE": ckpt / "engram_latest.bin",
                "save_model_weights": lambda: fallback.append("model"),
                "save_engram_weights": lambda: fallback.append("engram"),
                "FL_CONFIG": {"MAX_CHECKPOINTS": 5},
            })
            ns["handle_checkpoints"]()
            self.assertEqual(sorted(p.name for p in ckpt.glob("*.tmp")), [])
            engram = ckpt / "engram_step_7.bin"
            self.assertTrue(engram.exists())
            np.testing.assert_array_equal(np.fromfile(engram, dtype=np.float32), [5, 6, 7])
            self.assertTrue(os.path.samefile(engram, ckpt / "engram_latest.bin"))
            self.assertTrue(os.path.samefile(ckpt / "model_step_7.bin", ckpt / "model_latest.bin"))
            self.assertEqual(fallback, [])


if __name__ == "__main__":
    unittest.main()
