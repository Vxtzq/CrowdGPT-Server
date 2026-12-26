"""Tests for nested StateStore savepoints and batched orchestrator queries."""
import sqlite3
import tempfile
import unittest
from pathlib import Path

from crowdgpt_server.orchestrator import Orchestrator, StateStore


class _QueryCounter:
    def __init__(self, conn: sqlite3.Connection):
        self._conn = conn
        self.statements: list[str] = []

    def __enter__(self):
        self._conn.set_trace_callback(self.statements.append)
        return self

    def __exit__(self, *exc):
        self._conn.set_trace_callback(None)
        return False


class StateStoreSavepointTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = StateStore(Path(self.tmp.name) / "state.sqlite3")

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def test_nested_transaction_commits_both_outer_and_inner_writes(self):
        with self.store.transaction() as conn:
            conn.execute("INSERT INTO events(ts, kind, payload) VALUES(1.0, 'outer', '{}')")
            with self.store.transaction() as inner:
                inner.execute("INSERT INTO events(ts, kind, payload) VALUES(2.0, 'inner', '{}')")
                self.store.event("deep", {"ok": True})
        kinds = [e["kind"] for e in self.store.events(limit=10)]
        self.assertEqual(sorted(kinds), ["deep", "inner", "outer"])
        self.assertEqual(self.store._tx_depth, 0)
        self.assertFalse(self.store._conn.in_transaction)

    def test_nested_transaction_rollback_preserves_outer_writes(self):
        with self.store.transaction() as conn:
            conn.execute("INSERT INTO events(ts, kind, payload) VALUES(1.0, 'outer_before', '{}')")
            with self.assertRaisesRegex(RuntimeError, "inner boom"):
                with self.store.transaction() as inner:
                    inner.execute("INSERT INTO events(ts, kind, payload) VALUES(2.0, 'inner_rolled_back', '{}')")
                    raise RuntimeError("inner boom")
            conn.execute("INSERT INTO events(ts, kind, payload) VALUES(3.0, 'outer_after', '{}')")
        kinds = [e["kind"] for e in self.store.events(limit=10)]
        self.assertEqual(sorted(kinds), ["outer_after", "outer_before"])
        self.assertEqual(self.store._tx_depth, 0)

    def test_unhandled_inner_error_rolls_back_entire_outer_transaction(self):
        with self.assertRaisesRegex(RuntimeError, "abort all"):
            with self.store.transaction() as conn:
                conn.execute("INSERT INTO events(ts, kind, payload) VALUES(1.0, 'outer', '{}')")
                with self.store.transaction() as inner:
                    inner.execute("INSERT INTO events(ts, kind, payload) VALUES(2.0, 'inner', '{}')")
                    raise RuntimeError("abort all")
        self.assertEqual(self.store.events(limit=10), [])
        self.assertEqual(self.store._tx_depth, 0)
        self.assertFalse(self.store._conn.in_transaction)


class BatchedOrchestratorQueryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.orch = Orchestrator.open(Path(self.tmp.name) / "state.sqlite3")

    def tearDown(self):
        self.orch.close()
        self.tmp.cleanup()

    def test_load_pools_and_pool_stats_avoid_n_plus_one_queries(self):
        for i in range(25):
            pid = f"p{i:02d}"
            status = "training" if i % 2 == 0 else "forming"
            self.orch.scheduling.create_pool(
                pid, round_no=4, client_key=f"ip:a{i}", hardware_sig=("CUDA", 1, "bf16"),
                status=status, created_at=1000.0 + i,
            )
            self.orch.scheduling.join_pool(pid, f"ip:b{i}", 1)
            self.orch.submission.record_submission(
                client_key=f"ip:a{i}", round_no=4, content_sha256=f"{i:064x}",
                pool_id=pid, delta_path=f"/tmp/d{i}.bin", tokens=100, steps=5,
            )

        with _QueryCounter(self.orch.store._conn) as qc:
            pools = self.orch.scheduling.load_pools(round_no=4)
        self.assertEqual(len(pools), 25)
        self.assertLessEqual(len(qc.statements), 3, qc.statements)
        for p in pools:
            single = self.orch.scheduling.get_pool(p.pool_id)
            self.assertEqual(p, single)

        # Generator input for statuses still works, including an empty generator.
        with _QueryCounter(self.orch.store._conn) as qc_gen:
            training = self.orch.scheduling.load_pools(round_no=4, statuses=(s for s in ("training",)))
        self.assertEqual(len(training), 13)
        self.assertLessEqual(len(qc_gen.statements), 3)
        self.assertEqual(
            len(self.orch.scheduling.load_pools(round_no=4, statuses=(s for s in ()))),
            25,
        )

        with _QueryCounter(self.orch.store._conn) as qc_stats:
            stats = self.orch.scheduling.pool_stats(round_no=4)
        self.assertEqual(stats, {"activePools": 25, "formingPools": 12, "trainingPools": 13})
        self.assertEqual(len(qc_stats.statements), 1, qc_stats.statements)

    def test_load_pools_handles_more_than_500_pools_via_chunked_in_clauses(self):
        with self.orch.store.transaction() as conn:
            for i in range(520):
                pid = f"bulk_{i:04d}"
                conn.execute(
                    "INSERT INTO pools(pool_id,round,status,hardware_sig,created_at,last_activity,updated_at) "
                    "VALUES(?,9,'forming','[]',?,?,?)",
                    (pid, float(i), float(i), float(i)),
                )
                conn.execute(
                    "INSERT INTO pool_members(pool_id,client_key,position,joined_at) VALUES(?,?,0,?)",
                    (pid, f"ip:c{i}", float(i)),
                )
        pools = self.orch.scheduling.load_pools(round_no=9)
        self.assertEqual(len(pools), 520)
        self.assertEqual(pools[0].clients, ("ip:c0",))
        self.assertEqual(pools[-1].clients, ("ip:c519",))

    def test_proposal_list_batches_vote_tallies_in_two_queries(self):
        created = []
        for i in range(20):
            p = self.orch.proposals.create(f"Proposal {i}", f"Body {i}", author=f"user{i}")
            self.orch.proposals.vote(p["proposalId"], f"voter{i}", weight=10 + i)
            self.orch.proposals.vote(p["proposalId"], f"ip:anon{i}", weight=5)
            created.append(p["proposalId"])

        with _QueryCounter(self.orch.store._conn) as qc:
            listed = self.orch.proposals.list(limit=50)
        self.assertEqual(len(listed), 20)
        self.assertEqual(len(qc.statements), 2, qc.statements)
        for item in listed:
            self.assertEqual(item, self.orch.proposals.get(item["proposalId"]))


if __name__ == "__main__":
    unittest.main()
