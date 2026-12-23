"""Concurrency and boundary regressions for AdmissionService.consume."""
from __future__ import annotations

import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orchestrator.admission import AdmissionService
from orchestrator.state import StateStore


class AdmissionConsumeConcurrencyTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "state.sqlite3"
        self.store = StateStore(self.db_path)
        self.svc = AdmissionService(self.store)

    def tearDown(self):
        self.store.close()
        self._tmp.cleanup()

    def test_parallel_consume_same_store_succeeds_exactly_once(self):
        self.svc.issue("ip:a", "task-1", round_no=1)
        n = 12
        barrier = threading.Barrier(n)
        results = []
        errors = []
        lock = threading.Lock()

        def worker():
            try:
                barrier.wait(timeout=5.0)
                ok = self.svc.consume("ip:a", "task-1")
                with lock:
                    results.append(ok)
            except BaseException as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker, daemon=True) for _ in range(n)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        self.assertFalse(any(t.is_alive() for t in threads))

        self.assertEqual(errors, [])
        self.assertEqual(results.count(True), 1)
        self.assertEqual(results.count(False), n - 1)
        self.assertTrue(self.svc.get("ip:a").consumed)

    def test_parallel_consume_two_connections_succeeds_exactly_once(self):
        self.svc.issue("ip:a", "task-1", round_no=1)
        other_store = StateStore(self.db_path)
        other_svc = AdmissionService(other_store)
        try:
            n = 12
            barrier = threading.Barrier(n)
            results = []
            errors = []
            lock = threading.Lock()

            def worker(idx: int):
                svc = self.svc if idx % 2 == 0 else other_svc
                try:
                    barrier.wait(timeout=5.0)
                    ok = svc.consume("ip:a", "task-1")
                    with lock:
                        results.append(ok)
                except BaseException as exc:
                    with lock:
                        errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
            self.assertFalse(any(t.is_alive() for t in threads))

            self.assertEqual(errors, [])
            self.assertEqual(results.count(True), 1)
            self.assertEqual(results.count(False), n - 1)
            self.assertTrue(self.svc.get("ip:a").consumed)
        finally:
            other_store.close()

    def test_consume_validates_missing_task_id_and_expiry(self):
        self.assertFalse(self.svc.consume("ip:missing", "task-1"))

        self.svc.issue("ip:a", "task-1", round_no=1)
        self.assertFalse(self.svc.consume("ip:a", "wrong-task"))
        self.assertFalse(self.svc.get("ip:a").consumed)

        # Re-issue with a new task_id; consuming the superseded task_id must fail.
        self.svc.issue("ip:a", "task-2", round_no=1)
        self.assertFalse(self.svc.consume("ip:a", "task-1"))
        self.assertFalse(self.svc.get("ip:a").consumed)
        self.assertTrue(self.svc.consume("ip:a", "task-2"))
        self.assertFalse(self.svc.consume("ip:a"))

        # Expired tickets cannot be consumed.
        self.svc.issue("ip:expired", "task-exp", round_no=1, ttl_s=0.01)
        time.sleep(0.03)
        self.assertFalse(self.svc.consume("ip:expired", "task-exp"))
        self.assertFalse(self.svc.get("ip:expired").consumed)

        # Consuming with task_id=None still works for valid unconsumed tickets.
        self.svc.issue("ip:any", "task-any", round_no=1)
        self.assertTrue(self.svc.consume("ip:any"))
        self.assertFalse(self.svc.consume("ip:any"))

    def test_parallel_issue_same_task_returns_identical_ticket(self):
        other_store = StateStore(self.db_path)
        other_svc = AdmissionService(other_store)
        try:
            n = 12
            barrier = threading.Barrier(n)
            issued = []
            errors = []
            lock = threading.Lock()

            def worker(idx: int):
                svc = self.svc if idx % 2 == 0 else other_svc
                try:
                    barrier.wait(timeout=5.0)
                    t = svc.issue("ip:same", "task-42", round_no=3)
                    with lock:
                        issued.append(t.ticket_id)
                except BaseException as exc:
                    with lock:
                        errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
            self.assertFalse(any(t.is_alive() for t in threads))
            self.assertEqual(errors, [])
            self.assertEqual(len(set(issued)), 1)
            stored = self.svc.get("ip:same")
            self.assertIsNotNone(stored)
            self.assertEqual(stored.ticket_id, issued[0])
        finally:
            other_store.close()


if __name__ == "__main__":
    unittest.main()
