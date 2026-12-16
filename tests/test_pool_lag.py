"""Pool lag: how stale a pool's delta is when apply_round_aggregation applies it.

Runs the real helpers and `_complete_pool_sync` from server.py (extracted with ast, side
effects stubbed). Stdlib only.
"""

import ast
import logging
import math
import os
import threading
import time
import unittest
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "server.py"
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))
HELPERS = ("_record_update_dt", "_pool_lag", "_note_pool_lags", "_pool_lag_summary")
CONSTANTS = ("POOL_LAG_WINDOW", "_POOL_LAG")


def _extract(names, constants=()):
    body = []
    for node in TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            body.append(node)
        elif (isinstance(node, ast.Assign) and len(node.targets) == 1
              and isinstance(node.targets[0], ast.Name) and node.targets[0].id in constants):
            body.append(node)
    found = {n.name for n in body if isinstance(n, ast.FunctionDef)}
    missing = set(names) - found
    if missing:
        raise AssertionError(f"not found in server.py: {sorted(missing)}")
    return ast.Module(body=body, type_ignores=[])


def _load_helpers():
    ns = {"time": time, "math": math, "CROWDGPT_MAX_STALE_STEPS": 64}
    exec(compile(_extract(HELPERS, CONSTANTS), str(SERVER), "exec"), ns)
    return ns


def _apply(ns, step, dt, pools=()):
    """What apply_round_aggregation does for one successful update starting at `step`."""
    applied = {p["pool_id"] for p in pools}
    return ns["_note_pool_lags"](list(pools), applied, step, dt, now=1000.0)


class PoolLagHelpers(unittest.TestCase):
    def setUp(self):
        self.ns = _load_helpers()

    def test_fresh_pool_has_no_lag(self):
        self.assertEqual(_apply(self.ns, 10, 0.3, [{"pool_id": "a", "base_step": 10}]), [(0, 0.0)])

    def test_lag_in_updates_and_outer_steps(self):
        for s in range(10, 15):
            _apply(self.ns, s, 0.3)
        (lag, outer), = _apply(self.ns, 15, 0.3, [{"pool_id": "a", "base_step": 10}])
        self.assertEqual(lag, 5)
        self.assertAlmostEqual(outer, 1.5)

    def test_outer_unknown_without_history(self):
        # After a restart the dt of the updates before it is gone; the update count is not.
        _apply(self.ns, 14, 0.3)
        self.assertEqual(_apply(self.ns, 15, 0.3, [{"pool_id": "a", "base_step": 10}]), [(5, None)])

    def test_reverted_steps_are_forgotten(self):
        for s in range(18, 21):
            _apply(self.ns, s, 0.5)
        # The update at 20 was reverted to the disk checkpoint at 18; 18 is applied again.
        _apply(self.ns, 18, 0.2)
        (lag, outer), = _apply(self.ns, 19, 0.3, [{"pool_id": "a", "base_step": 18}])
        self.assertEqual(lag, 1)
        self.assertAlmostEqual(outer, 0.2)

    def test_only_applied_pools_with_a_base_step_count(self):
        pools = [{"pool_id": "a", "base_step": 3}, {"pool_id": "b", "base_step": 3},
                 {"pool_id": "c"}, {"pool_id": "d", "base_step": 9}]
        out = self.ns["_note_pool_lags"](pools, {"a", "c", "d"}, 5, 1.0, now=0.0)
        # b was rejected, c has no base step (restored after a restart), d's base is newer.
        self.assertEqual(out, [(2, None)])
        self.assertEqual(len(self.ns["_POOL_LAG"]["recent"]), 1)

    def test_window_is_bounded(self):
        window = self.ns["POOL_LAG_WINDOW"]
        for s in range(window + 50):
            _apply(self.ns, s, 0.1, [{"pool_id": "a", "base_step": s}])
        self.assertEqual(len(self.ns["_POOL_LAG"]["recent"]), window)

    def test_dt_history_is_bounded(self):
        for s in range(2000):
            _apply(self.ns, s, 0.1)
        self.assertLessEqual(len(self.ns["_POOL_LAG"]["dt"]), 4 * 64 + 1)

    def test_summary(self):
        self.assertEqual(self.ns["_pool_lag_summary"](),
                         {"pools": 0, "maxAllowed": 64, "updates": None,
                          "outerSteps": None, "ageMinutes": None})
        recent = self.ns["_POOL_LAG"]["recent"]
        for i in range(10):
            recent.append({"updates": i, "outer": i * 0.25, "ageS": 60.0 * (10 + i)})
        recent.append({"updates": 40, "outer": None, "ageS": None})
        s = self.ns["_pool_lag_summary"]()
        self.assertEqual(s["pools"], 11)
        self.assertEqual(s["updates"], {"p50": 5, "p90": 9, "max": 40})
        self.assertEqual(s["outerSteps"], {"p50": 1.25, "p90": 2.25, "max": 2.25})
        self.assertEqual(s["ageMinutes"], {"p50": 15.0, "p90": 19.0, "max": 19.0})


class _Log:
    def __getattr__(self, name):
        return lambda *a, **k: None


class CompletePoolPassesBaseStep(unittest.TestCase):
    """_complete_pool_sync hands base_step and activated_at to the aggregation."""

    def _run(self, online, queue=None, **pool_extra):
        applied, ready = [], []
        ns = {
            "os": os, "time": time, "log": _Log(), "PUB": _Log(),
            "CROWDGPT_AGG_MODE": "online" if online else "round",
            "CROSS_CHECK": {"TARGET_BATCH_SIZE": 2}, "POWER_POOL_ID": "power", "POWER": {"SOLO_WEIGHT": 1.0},
            "pool_lock": threading.Lock(), "_apply_lock": threading.Lock(),
            "pools": {}, "ready_pools": ready,
            "_persist_pool_status": lambda pool, status: None,
            "_persist_pool_removed": lambda pid: None,
            "_run_pool_cross_check": lambda pool: [("/tmp/a.delta", 0.5), ("/tmp/b.delta", 0.5)],
            "_pub_pool_result": lambda pool, survivors: None,
            "_pool_delta_stats": lambda survivors: {"tokens": 100, "optimizerSteps": 500},
            "_any_sparse": lambda survivors: False,
            "_merge_pool_deltas": lambda pid, survivors: "/tmp/merged.delta",
            "_merge_power_solo": lambda pool, survivors: None,
            "_wait_no_serving": lambda: None,
            "apply_round_aggregation": lambda entries: applied.extend(entries),
            "_protect_agg_deltas": lambda entries: None, "_release_agg_deltas": lambda entries: None,
            "_persist_agg_queued": lambda entry: None, "_persist_agg_started": lambda batch: None,
            "_persist_agg_finished": lambda batch: None,
            "_online_agg_queue": [] if queue is None else queue, "ONLINE_AGG_MAX_BATCH": 8,
        }
        exec(compile(_extract(("_complete_pool_sync", "_drain_online_agg_queue")), str(SERVER), "exec"), ns)
        pool = {"pool_id": "p1", "chunk_idx": 7, "clients": ["x", "y"], "hardware_sig": ("sig", 2),
                "target_steps": 500, "base_step": 1234, "activated_at": 99.5, **pool_extra}
        ns["pools"]["p1"] = pool
        ns["_complete_pool_sync"](pool)
        return applied if online else ready

    def test_online(self):
        entry, = self._run(online=True)
        self.assertEqual((entry["base_step"], entry["activated_at"]), (1234, 99.5))

    def test_online_queue_gets_a_complete_entry(self):
        # Another pool's thread can take the entry as soon as it is queued.
        class Queue(list):
            seen = []
            def append(self, entry):
                self.seen.append(dict(entry)); super().append(entry)
        entry, = self._run(online=True, queue=Queue())
        queued, = Queue.seen
        self.assertEqual((queued["base_step"], queued["activated_at"]), (1234, 99.5))
        self.assertEqual(entry["base_step"], 1234)

    def test_uses_the_step_the_weights_came_from(self):
        for online in (True, False):
            entry, = self._run(online=online, weight_step=1230)
            self.assertEqual(entry["base_step"], 1230)

    def test_round_mode(self):
        entry, = self._run(online=False)
        self.assertEqual((entry["base_step"], entry["activated_at"]), (1234, 99.5))


if __name__ == "__main__":
    unittest.main()
