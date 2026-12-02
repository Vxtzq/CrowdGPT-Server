"""A pool is a duo, and a duo must resolve inside its round.

The behaviour pinned here is what the 2026-12-02 fleet showed was missing:

* pools were trios whenever a peer was waiting (`activation_target` returned
  `pool_size + 1`), and a trio needs 3/3 deltas — 4 of the 6 training pools were
  trios and none of them completed;
* a member that stopped polling was still counted in the completion target, so the
  target was unreachable and the pool only resolved at `POOL_TIMEOUT_S` (4 h),
  which is longer than a round, at which point the round watchdog force-completed
  it and `_run_pool_cross_check` discarded the single delta it had;
* that discard is what threw away most of every round.

Run:  python -m pytest tests/test_duo_pools.py -v
"""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import server  # noqa: E402
import pool_policy  # noqa: E402


class DuoInvariantTest(unittest.TestCase):
    """No third seat is ever handed out up front."""

    def test_overflow_is_off(self):
        self.assertEqual(server.MATCHMAKING["POOL_OVERFLOW_MAX"], 0)
        self.assertEqual(pool_policy.hard_cap(server.MATCHMAKING["POOL_SIZE"], 0), 2)

    def test_a_starved_peer_cannot_pad_a_pair_into_a_trio(self):
        # This is the exact call _matchmake makes when a compatible peer is waiting.
        self.assertEqual(
            pool_policy.activation_target(pool_size=2, overflow_max=0, starved_waiting=True,
                                          forming_age_s=0.0, forming_timeout_s=1800),
            2)

    def test_admits_refuses_the_third_client_however_long_it_waited(self):
        self.assertTrue(pool_policy.admits(1, 0.0, pool_size=2, overflow_max=0, starved_s=600))
        self.assertFalse(pool_policy.admits(2, 10 ** 6, pool_size=2, overflow_max=0, starved_s=600))


class CompletionTest(unittest.TestCase):
    """A duo completes on what it has, inside the round."""

    def _pool(self, n_deltas, age_s):
        pool = {"pool_id": "p-test", "status": "training",
                "clients": ["ck-a", "ck-b"],
                "deltas": {c: f"/nonexistent/{c}.bin" for c in ("ck-a", "ck-b")[:n_deltas]},
                "activated_at": time.time() - age_s}
        return pool

    def test_both_members_delivered_completes_immediately(self):
        pool = self._pool(2, 1)
        self.assertTrue(server._maybe_complete_pool(pool))
        self.assertEqual(pool["status"], "completing")

    def test_one_delta_is_not_enough_before_the_deadline(self):
        pool = self._pool(1, 60)
        self.assertFalse(server._maybe_complete_pool(pool))
        self.assertEqual(pool["status"], "training")

    def test_one_delta_completes_at_the_deadline_not_at_the_4h_ticket_ttl(self):
        deadline = server.MATCHMAKING["POOL_COMPLETE_S"]
        self.assertLess(deadline, server.ROUND_CONFIG["MAX_ROUND_HOURS"] * 3600,
                        "a pool must resolve inside its round")
        pool = self._pool(1, deadline + 1)
        self.assertTrue(server._maybe_complete_pool(pool))
        self.assertEqual(pool["status"], "completing")


class SilentMemberTest(unittest.TestCase):
    """A member that stopped polling is evicted, so the target becomes reachable."""

    def setUp(self):
        self._saved_pools = dict(server.pools)
        self._saved_map = dict(server.client_pool_map)
        self._saved_active = dict(server.active_clients)
        self._saved_spawn = server._spawn_pool_completion
        self._saved_orch = server.ORCH
        self.spawned = []
        server._spawn_pool_completion = self.spawned.append
        server.ORCH = None                      # no sqlite writes from a unit test
        server.pools.clear()
        server.client_pool_map.clear()
        server.active_clients.clear()

    def tearDown(self):
        server.pools.clear(); server.pools.update(self._saved_pools)
        server.client_pool_map.clear(); server.client_pool_map.update(self._saved_map)
        server.active_clients.clear(); server.active_clients.update(self._saved_active)
        server._spawn_pool_completion = self._saved_spawn
        server.ORCH = self._saved_orch

    def test_silent_member_is_evicted_and_the_duo_completes(self):
        now = time.time()
        server.pools["p1"] = {"pool_id": "p1", "status": "training",
                              "clients": ["ck-a", "ck-b"],
                              "deltas": {"ck-a": "/nonexistent/ck-a.bin"},
                              "activated_at": now - 60, "created_at": now - 120,
                              "hardware_sig": ("CUDA", 1, "fp32", "any", "ada", "4090", ""),
                              "round": server.round_state["current_round"]}
        server.client_pool_map["ck-a"] = "p1"
        server.client_pool_map["ck-b"] = "p1"
        server.active_clients["ck-a"] = now          # still heartbeating
        # ck-b is absent -> silently stopped polling more than IP_TIMEOUT_S ago

        server._pool_cleanup_tick()

        pool = server.pools["p1"]
        self.assertEqual(pool["clients"], ["ck-a"], "the silent member must not hold a seat")
        self.assertEqual(pool["status"], "completing")
        self.assertIn(pool, self.spawned)
        self.assertNotIn("ck-b", server.client_pool_map)

    def test_a_pool_emptied_by_eviction_is_released_immediately(self):
        """Two zombies were observed live: training, 0 clients, 0 deltas, 40 and 61 min old."""
        now = time.time()
        server.pools["p3"] = {"pool_id": "p3", "status": "training",
                              "clients": ["ck-a", "ck-b"], "deltas": {},
                              "activated_at": now - 60, "created_at": now - 120,
                              "hardware_sig": ("CUDA", 1, "fp32", "any", "ada", "4090", ""),
                              "round": server.round_state["current_round"]}
        # neither client is in active_clients, and neither submitted
        server._pool_cleanup_tick()
        self.assertNotIn("p3", server.pools, "an unreachable pool must not wait for the deadline")
        self.assertEqual(self.spawned, [])

    def test_a_live_member_of_a_duo_is_never_evicted(self):
        now = time.time()
        server.pools["p2"] = {"pool_id": "p2", "status": "training",
                              "clients": ["ck-a", "ck-b"],
                              "deltas": {},
                              "activated_at": now - 60, "created_at": now - 120,
                              "hardware_sig": ("CUDA", 1, "fp32", "any", "ada", "4090", ""),
                              "round": server.round_state["current_round"]}
        server.active_clients["ck-a"] = now
        server.active_clients["ck-b"] = now          # both heartbeating, neither delivered yet

        server._pool_cleanup_tick()

        pool = server.pools["p2"]
        self.assertEqual(sorted(pool["clients"]), ["ck-a", "ck-b"])
        self.assertEqual(pool["status"], "training")


class SubchunkSizingTest(unittest.TestCase):
    """The slice a pool reads must cover its own token budget."""

    def test_the_floor_is_the_old_10mib(self):
        # 500 steps (TARGET_LOCAL_STEPS) x bs2 needs ~8 MiB, below the floor.
        self.assertEqual(server._pool_subchunk_bytes(500),
                         server.DATASET_CONFIG["subChunkMB"] * 1024 * 1024)

    def test_a_big_pool_gets_a_slice_that_covers_its_steps(self):
        # 1110 steps x bs2 x 2049 tokens x 4 B = 18.2 MB -- the case that used to loop.
        got = server._pool_subchunk_bytes(1110)
        self.assertGreater(got, 10 * 1024 * 1024)
        self.assertGreaterEqual(got, 1110 * 2 * server.DATASET_CONFIG["tokensPerSample"]
                                * server.DATASET_CONFIG["tokenBytes"])

    def test_it_never_shrinks_below_the_floor(self):
        self.assertGreaterEqual(server._pool_subchunk_bytes(1),
                                server.DATASET_CONFIG["subChunkMB"] * 1024 * 1024)

    def test_it_is_capped(self):
        self.assertEqual(server._pool_subchunk_bytes(10 ** 6), 48 * 1024 * 1024)

    def test_a_missing_budget_falls_back_to_the_global_target(self):
        a = server._pool_subchunk_bytes(None)
        b = server._pool_subchunk_bytes(server.CROSS_CHECK["TARGET_LOCAL_STEPS"])
        self.assertEqual(a, b)


class RoundBoundaryTest(unittest.TestCase):
    """Online mode: the round boundary must not destroy work in flight."""

    def setUp(self):
        self._saved_pools = dict(server.pools)
        self._saved_tasks = dict(server.db["tasks"])
        server.pools.clear()

    def tearDown(self):
        server.pools.clear(); server.pools.update(self._saved_pools)
        server.db["tasks"].clear(); server.db["tasks"].update(self._saved_tasks)

    def test_a_training_pool_survives_and_is_restamped(self):
        self.assertEqual(server.CROWDGPT_AGG_MODE, "online")
        server.pools["p1"] = {"pool_id": "p1", "status": "training", "clients": ["ck-a", "ck-b"],
                              "deltas": {"ck-a": "/nonexistent/a.bin"}, "task_id": "round_7_p1",
                              "round": 7, "hardware_sig": ("CUDA", 1, "fp32", "any", "ada", "4090", "")}
        server.db["tasks"]["round_7_p1"] = {"poolId": "p1", "round": 7}

        kept = server._carry_pools_across_round(8)

        self.assertEqual(kept, 1)
        self.assertIn("p1", server.pools, "the pool must not be destroyed at the boundary")
        self.assertEqual(server.pools["p1"]["round"], 8)
        # Without this the submit path answers duplicate/stale_round and the delta is lost.
        self.assertEqual(server.db["tasks"]["round_7_p1"]["round"], 8)
        self.assertEqual(server.pools["p1"]["deltas"], {"ck-a": "/nonexistent/a.bin"})

    def test_a_forming_pool_survives_too(self):
        server.pools["p2"] = {"pool_id": "p2", "status": "forming", "clients": ["ck-a"],
                              "deltas": {}, "task_id": None, "round": 7,
                              "hardware_sig": ("CUDA", 1, "fp32", "any", "ada", "4090", "")}
        self.assertEqual(server._carry_pools_across_round(8), 1)
        self.assertIn("p2", server.pools)
        self.assertEqual(server.pools["p2"]["round"], 8)


class OrphanDeltaTest(unittest.TestCase):
    """One delta with no partner is applied at half weight instead of being discarded."""

    def test_online_mode_keeps_the_orphan_at_half_weight(self):
        self.assertEqual(server.CROWDGPT_AGG_MODE, "online")
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
            path = f.name
            f.write(b"a delta that must survive")
        try:
            pool = {"pool_id": "p-test", "clients": ["ck-a", "ck-b"],
                    "deltas": {"ck-a": path}}
            out = server._run_pool_cross_check(pool)
            self.assertEqual(out, [(path, server.UNVERIFIED_POOL_WEIGHT)])
            self.assertLess(server.UNVERIFIED_POOL_WEIGHT, 1.0)
            self.assertTrue(os.path.exists(path), "the orphan delta must not be deleted")
        finally:
            try: os.unlink(path)
            except OSError: pass

    def test_round_mode_still_discards(self):
        saved = server.CROWDGPT_AGG_MODE
        with tempfile.NamedTemporaryFile(delete=False, suffix=".bin") as f:
            path = f.name
        server.CROWDGPT_AGG_MODE = "round"
        try:
            pool = {"pool_id": "p-test", "clients": ["ck-a", "ck-b"],
                    "deltas": {"ck-a": path}}
            self.assertIsNone(server._run_pool_cross_check(pool))
            self.assertFalse(os.path.exists(path))
        finally:
            server.CROWDGPT_AGG_MODE = saved
            try: os.unlink(path)
            except OSError: pass


if __name__ == "__main__":
    unittest.main()
