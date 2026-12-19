"""Pool times: how long clients wait for a task, how long pool members take to deliver, how pools end.

Runs the real helpers and `_complete_pool_sync` from server.py (extracted with ast, side
effects stubbed). Stdlib only.
"""

import ast
import typing
import os
import threading
import time
import unittest
from pathlib import Path

SERVER = Path(__file__).resolve().parents[1] / "server.py"
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))
HELPERS = ("_times_append", "_note_task_ask", "_note_task_issued", "_note_pool_end", "_pool_times_summary")
CONSTANTS = ("POOL_TIMES_HOURS", "POOL_TIMES_MAX", "_POOL_TIMES", "_POOL_TIMES_LOCK", "_TASK_WAIT_SINCE")


class _Log:
    def __getattr__(self, name):
        return lambda *a, **k: None


def _extract(names, constants=()):
    body = []
    for node in TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            body.append(node)
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 \
                and isinstance(node.targets[0], ast.Name) and node.targets[0].id in constants:
            body.append(node)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) \
                and node.target.id in constants:
            body.append(node)
    found = {n.name for n in body if isinstance(n, ast.FunctionDef)}
    missing = set(names) - found
    if missing:
        raise AssertionError(f"not found in server.py: {sorted(missing)}")
    return ast.Module(body=body, type_ignores=[])


def _load(extra=None):
    ns = {"time": time, "threading": threading, "Optional": typing.Optional, "log": _Log(),
          "FL_CONFIG": {"IP_TIMEOUT_S": 300}}
    ns.update(extra or {})
    exec(compile(_extract(HELPERS, CONSTANTS), str(SERVER), "exec"), ns)
    return ns


class TaskWaits(unittest.TestCase):
    def setUp(self):
        self.ns = _load()

    def ask(self, c, t):
        self.ns["_note_task_ask"](c, now=t)

    def test_wait_runs_from_first_ask_to_the_task(self):
        for t in (100.0, 160.0, 220.0, 280.0):
            self.ask("c", t)
        self.ns["_note_task_issued"]("c", {"pool_id": "p"}, now=300.0)
        self.assertEqual(self.ns["_POOL_TIMES"]["waits"], [(300.0, 200.0)])
        self.assertNotIn("c", self.ns["_TASK_WAIT_SINCE"])

    def test_refetching_the_same_task_is_not_a_new_wait(self):
        pool = {"pool_id": "p"}
        self.ask("c", 100.0)
        self.ns["_note_task_issued"]("c", pool, now=700.0)
        self.ask("c", 710.0)                                # asked again after a failed download
        self.ns["_note_task_issued"]("c", pool, now=712.0)
        self.assertEqual(len(self.ns["_POOL_TIMES"]["waits"]), 1)
        self.assertNotIn("c", self.ns["_TASK_WAIT_SINCE"])
        self.ask("c", 4000.0)                               # next task, from another pool
        self.ns["_note_task_issued"]("c", {"pool_id": "q"}, now=4300.0)
        self.assertEqual(self.ns["_POOL_TIMES"]["waits"][-1], (4300.0, 300.0))

    def test_a_client_that_went_quiet_starts_a_new_wait(self):
        self.ask("c", 0.0)
        self.ask("c", 10_000.0)                             # gone longer than IP_TIMEOUT_S
        self.ns["_note_task_issued"]("c", {"pool_id": "p"}, now=10_060.0)
        self.assertEqual(self.ns["_POOL_TIMES"]["waits"], [(10_060.0, 60.0)])

    def test_no_ask_records_nothing(self):
        self.ns["_note_task_issued"]("c", {"pool_id": "p"}, now=5.0)
        self.assertEqual(self.ns["_POOL_TIMES"]["waits"], [])

    def test_stamps_of_clients_that_left_are_pruned(self):
        self.ns["POOL_TIMES_MAX"] = 3
        for i in range(4):
            self.ask(f"gone{i}", 0.0)
        self.ask("here", 1000.0)
        self.assertEqual(set(self.ns["_TASK_WAIT_SINCE"]), {"here"})


class PoolEnds(unittest.TestCase):
    def setUp(self):
        self.ns = _load()

    def test_member_times_spread_and_completion(self):
        pool = {"pool_id": "p", "activated_at": 1000.0, "submitted_at": {"a": 2200.0, "b": 1600.0},
                "completing_at": 2200.0}
        self.ns["_note_pool_end"](pool, "complete", now=2260.0)
        self.assertEqual(sorted(s for _t, s in self.ns["_POOL_TIMES"]["members"]), [600.0, 1200.0])
        self.assertEqual(self.ns["_POOL_TIMES"]["pools"], [(2260.0, "complete", 600.0, 60.0)])

    def test_pool_that_never_started_only_counts_its_outcome(self):
        self.ns["_note_pool_end"]({"pool_id": "p", "created_at": 0.0}, "dissolved", now=3600.0)
        self.assertEqual(self.ns["_POOL_TIMES"]["members"], [])
        self.assertEqual(self.ns["_POOL_TIMES"]["pools"], [(3600.0, "dissolved", None, None)])

    def test_bad_record_does_not_raise(self):
        self.ns["_note_pool_end"]({"pool_id": "p", "activated_at": "?", "submitted_at": {"a": 1.0}}, "complete")

    def test_lists_are_capped(self):
        cap = self.ns["POOL_TIMES_MAX"]
        for i in range(cap + 10):
            self.ns["_times_append"]("waits", (float(i), 1.0))
        self.assertEqual(len(self.ns["_POOL_TIMES"]["waits"]), cap)
        self.assertEqual(self.ns["_POOL_TIMES"]["waits"][0][0], 10.0)



class MissingDeltas(unittest.TestCase):
    """Members that were handed the task but never delivered, and why."""

    def setUp(self):
        self.ns = _load()

    def reasons(self):
        return sorted(r for _t, r in self.ns["_POOL_TIMES"]["missing"])

    def test_member_still_there_at_the_close_missed_the_deadline(self):
        pool = {"pool_id": "p", "activated_at": 0.0, "issued_to": ["a", "b"], "submitted_at": {"a": 600.0}}
        self.ns["_note_pool_end"](pool, "partial", now=4600.0)
        self.assertEqual(self.ns["_POOL_TIMES"]["missing"], [(4600.0, "deadline")])

    def test_members_that_left_keep_their_reason(self):
        pool = {"pool_id": "p", "activated_at": 0.0, "issued_to": ["a", "b", "c"], "submitted_at": {},
                "left_why": {"b": "silent", "c": "released"}}
        self.ns["_note_pool_end"](pool, "released", now=4600.0)
        self.assertEqual(self.reasons(), ["deadline", "released", "silent"])

    def test_round_end_replaces_the_deadline_but_not_a_leave_reason(self):
        pool = {"pool_id": "p", "activated_at": 0.0, "issued_to": ["a", "b", "c"], "submitted_at": {"a": 60.0},
                "left_why": {"c": "silent"}}
        self.ns["_note_pool_end"](pool, "partial", now=900.0, missing="roundEnded")
        self.assertEqual(self.reasons(), ["roundEnded", "silent"])

    def test_nobody_handed_the_task_records_nothing(self):
        self.ns["_note_pool_end"]({"pool_id": "p", "created_at": 0.0}, "dissolved", now=3600.0)
        pool = {"pool_id": "q", "activated_at": 0.0, "issued_to": ["a"], "submitted_at": {"a": 60.0}}
        self.ns["_note_pool_end"](pool, "complete", now=120.0)
        self.assertEqual(self.ns["_POOL_TIMES"]["missing"], [])

class Summary(unittest.TestCase):
    def setUp(self):
        self.ns = _load()

    def test_empty(self):
        s = self.ns["_pool_times_summary"](now=0.0)
        self.assertEqual((s["tasks"], s["deltas"], s["pools"], s["waitShare"]), (0, 0, 0, None))
        self.assertIsNone(s["waitForTaskMinutes"])
        self.assertEqual(s["missingDeltas"], {})

    def test_values(self):
        now = 100_000.0
        for m in range(1, 11):                                   # waits of 1..10 min
            self.ns["_times_append"]("waits", (now, 60.0 * m))
        for _ in range(4):                                       # 4 deltas, 60 min each
            self.ns["_times_append"]("members", (now, 3600.0))
        self.ns["_times_append"]("pools", (now, "complete", 300.0, 30.0))
        self.ns["_times_append"]("pools", (now, "partial", None, 90.0))
        self.ns["_times_append"]("pools", (now, "dissolved", None, None))
        self.ns["_times_append"]("waits", (now - 25 * 3600, 99999.0))   # older than the window
        for reason in ("deadline", "silent", "deadline", "released"):
            self.ns["_times_append"]("missing", (now, reason))
        self.ns["_times_append"]("missing", (now - 25 * 3600, "silent"))
        s = self.ns["_pool_times_summary"](now=now)
        self.assertEqual(s["tasks"], 10)
        self.assertEqual(s["waitForTaskMinutes"], {"p50": 6.0, "p90": 10.0, "max": 10.0})
        self.assertEqual(s["activationToDeltaMinutes"], {"p50": 60.0, "p90": 60.0, "max": 60.0})
        self.assertEqual(s["deltaSpreadMinutes"], {"p50": 5.0, "p90": 5.0, "max": 5.0})
        self.assertEqual(s["completionMinutes"], {"p50": 1.5, "p90": 1.5, "max": 1.5})
        self.assertEqual(s["outcomes"], {"complete": 1, "partial": 1, "dissolved": 1})
        self.assertEqual(s["missingDeltas"], {"deadline": 2, "silent": 1, "released": 1})
        # 55 min waiting against 240 min holding a task
        self.assertAlmostEqual(s["waitShare"], round(55 / 295, 3))


class CompletePoolOutcome(unittest.TestCase):
    """_complete_pool_sync records how each completion ended."""

    def _run(self, survivors=None, deltas=2, clients=2, explode=False):
        ns = _load()
        applied = []

        def cross_check(pool):
            if explode:
                raise RuntimeError("disk full")
            return survivors

        ns.update({
            "os": os, "PUB": _Log(), "CROWDGPT_AGG_MODE": "online",
            "CROSS_CHECK": {"TARGET_BATCH_SIZE": 2}, "POWER_POOL_ID": "power", "POWER": {"SOLO_WEIGHT": 1.0},
            "pool_lock": threading.Lock(), "_apply_lock": threading.Lock(), "pools": {}, "ready_pools": [],
            "_persist_pool_status": lambda pool, status: None, "_persist_pool_removed": lambda pid: None,
            "_run_pool_cross_check": cross_check, "_pub_pool_result": lambda pool, s: None,
            "_pool_delta_stats": lambda s: {"tokens": 100, "optimizerSteps": 500},
            "_any_sparse": lambda s: False, "_merge_pool_deltas": lambda pid, s: "/tmp/merged.delta",
            "_merge_power_solo": lambda pool, s: None, "_wait_no_serving": lambda: None,
            "apply_round_aggregation": lambda entries: applied.extend(entries),
            "_protect_agg_deltas": lambda entries: None, "_release_agg_deltas": lambda entries: None,
            "_persist_agg_queued": lambda entry: None, "_persist_agg_started": lambda batch: None,
            "_persist_agg_finished": lambda batch: None,
            "_online_agg_queue": [], "ONLINE_AGG_MAX_BATCH": 8,
        })
        exec(compile(_extract(("_complete_pool_sync", "_complete_pool_async", "_drain_online_agg_queue")),
                     str(SERVER), "exec"), ns)
        names = ["x", "y", "z"][:clients]
        pool = {"pool_id": "p1", "chunk_idx": 7, "clients": names, "hardware_sig": ("sig", 2),
                "target_steps": 500, "activated_at": time.time() - 3600,
                "deltas": {c: f"/tmp/{c}.delta" for c in names[:deltas]},
                "submitted_at": {c: time.time() - 60 for c in names[:deltas]}}
        ns["pools"]["p1"] = pool
        ns["_complete_pool_async"](pool)
        (_t, outcome, _spread, completion), = ns["_POOL_TIMES"]["pools"]
        self.assertIsNotNone(completion)
        self.assertEqual(pool["outcome"], outcome)
        return outcome, ns, applied

    def test_complete(self):
        outcome, ns, applied = self._run(survivors=[("/tmp/x.delta", 0.5), ("/tmp/y.delta", 0.5)])
        self.assertEqual(outcome, "complete")
        self.assertEqual(len(applied), 1)
        self.assertEqual(len(ns["_POOL_TIMES"]["members"]), 2)

    def test_partial(self):
        outcome, _ns, _a = self._run(survivors=[("/tmp/x.delta", 1.0)], deltas=1)
        self.assertEqual(outcome, "partial")

    def test_discarded(self):
        outcome, _ns, applied = self._run(survivors=[])
        self.assertEqual(outcome, "discarded")
        self.assertEqual(applied, [])

    def test_failed(self):
        outcome, ns, _a = self._run(explode=True)
        self.assertEqual(outcome, "failed")
        self.assertNotIn("p1", ns["pools"])


if __name__ == "__main__":
    unittest.main()
