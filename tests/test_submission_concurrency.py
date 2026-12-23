"""Concurrency regressions for SubmissionService SQLite transactions."""
from __future__ import annotations

import sys
import tempfile
import threading
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from orchestrator.state import StateStore
from orchestrator.submission import SubmissionService


class SubmissionConcurrencyTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "state.sqlite3"
        self.store = StateStore(self.db_path)
        self.svc = SubmissionService(self.store)

    def tearDown(self):
        self.store.close()
        self._tmp.cleanup()

    def test_parallel_mark_chunk_same_store_preserves_all_chunks(self):
        total = 16
        upload_id = self.svc.begin_upload(
            "ip:a", expected_bytes=total * 8, chunk_size=8, chunks=total,
        )
        barrier = threading.Barrier(total)
        errors = []
        lock = threading.Lock()

        def worker(idx: int):
            try:
                barrier.wait(timeout=5.0)
                self.svc.mark_chunk(upload_id, idx, size=8)
            except BaseException as exc:
                with lock:
                    errors.append(exc)

        threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(total)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
        self.assertFalse(any(t.is_alive() for t in threads))

        self.assertEqual(errors, [])
        upload = self.svc.get_upload(upload_id)
        self.assertEqual(upload["received_chunks"], list(range(total)))
        finalized = self.svc.finalize_upload(upload_id)
        self.assertEqual(finalized["state"], "open")
        self.assertEqual(self.svc.get_upload(upload_id)["state"], "finalized")

    def test_parallel_mark_chunk_two_connections_preserves_all_chunks(self):
        total = 12
        upload_id = self.svc.begin_upload(
            "ip:a", expected_bytes=total * 4, chunk_size=4, chunks=total,
        )
        other_store = StateStore(self.db_path)
        other_svc = SubmissionService(other_store)
        try:
            barrier = threading.Barrier(total)
            errors = []
            lock = threading.Lock()

            def worker(idx: int):
                svc = self.svc if idx % 2 == 0 else other_svc
                try:
                    barrier.wait(timeout=5.0)
                    svc.mark_chunk(upload_id, idx, size=4)
                except BaseException as exc:
                    with lock:
                        errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(total)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
            self.assertFalse(any(t.is_alive() for t in threads))

            self.assertEqual(errors, [])
            self.assertEqual(
                self.svc.get_upload(upload_id)["received_chunks"],
                list(range(total)),
            )
        finally:
            other_store.close()

    def test_parallel_finalize_upload_succeeds_exactly_once(self):
        upload_id = self.svc.begin_upload(
            "ip:a", expected_bytes=16, chunk_size=8, chunks=2,
        )
        self.svc.mark_chunk(upload_id, 0, size=8)
        self.svc.mark_chunk(upload_id, 1, size=8)

        other_store = StateStore(self.db_path)
        other_svc = SubmissionService(other_store)
        try:
            n = 8
            barrier = threading.Barrier(n)
            successes = []
            not_open = []
            unexpected = []
            lock = threading.Lock()

            def worker(idx: int):
                svc = self.svc if idx % 2 == 0 else other_svc
                try:
                    barrier.wait(timeout=5.0)
                    res = svc.finalize_upload(upload_id)
                    with lock:
                        successes.append(res)
                except ValueError as exc:
                    if str(exc) == "upload not open":
                        with lock:
                            not_open.append(exc)
                    else:
                        with lock:
                            unexpected.append(exc)
                except BaseException as exc:
                    with lock:
                        unexpected.append(exc)

            threads = [threading.Thread(target=worker, args=(i,), daemon=True) for i in range(n)]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=10.0)
            self.assertFalse(any(t.is_alive() for t in threads))

            self.assertEqual(unexpected, [])
            self.assertEqual(len(successes), 1)
            self.assertEqual(len(not_open), n - 1)
            self.assertEqual(self.svc.get_upload(upload_id)["state"], "finalized")
        finally:
            other_store.close()

    def test_parallel_record_submission_is_idempotent_without_integrity_error(self):
        other_store = StateStore(self.db_path)
        other_svc = SubmissionService(other_store)
        try:
            n = 8
            barrier = threading.Barrier(n)
            results = []
            errors = []
            lock = threading.Lock()

            def worker(idx: int):
                svc = self.svc if idx % 2 == 0 else other_svc
                try:
                    barrier.wait(timeout=5.0)
                    res = svc.record_submission(
                        client_key="ip:a",
                        round_no=7,
                        content_sha256="c" * 64,
                        ticket_id="t1",
                        pool_id="p1",
                        delta_path="/tmp/d.bin",
                        tokens=128,
                        steps=4,
                    )
                    with lock:
                        results.append(res)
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
            self.assertEqual(len(results), n)
            created_flags = [created for _, created in results]
            ids = {sub.submission_id for sub, _ in results}
            self.assertEqual(created_flags.count(True), 1)
            self.assertEqual(created_flags.count(False), n - 1)
            self.assertEqual(len(ids), 1)
        finally:
            other_store.close()

    def test_mark_chunk_and_finalize_error_paths_preserved(self):
        with self.assertRaises(KeyError):
            self.svc.mark_chunk("missing", 0)
        with self.assertRaises(KeyError):
            self.svc.finalize_upload("missing")

        upload_id = self.svc.begin_upload(
            "ip:a", expected_bytes=16, chunk_size=8, chunks=2,
        )
        with self.assertRaises(ValueError):
            self.svc.mark_chunk(upload_id, -1)
        with self.assertRaises(ValueError):
            self.svc.mark_chunk(upload_id, 2)
        with self.assertRaises(ValueError):
            self.svc.finalize_upload(upload_id)

        self.svc.mark_chunk(upload_id, 0, size=8)
        self.svc.mark_chunk(upload_id, 1, size=8)
        self.svc.finalize_upload(upload_id)
        with self.assertRaises(ValueError):
            self.svc.mark_chunk(upload_id, 0, size=8)


if __name__ == "__main__":
    unittest.main()
