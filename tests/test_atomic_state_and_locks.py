"""Regression tests for atomic state persistence, 0o600 secret creation, subnet locks, and decl eviction."""
from __future__ import annotations

import os
import stat
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from crowdgpt_server.public_log import PublicLog

try:
    import torch  # noqa: F401
    from crowdgpt_server import server
    HAS_SERVER = True
except ImportError:
    HAS_SERVER = False


class PublicLogSaltModeTests(unittest.TestCase):
    def test_load_salt_creates_private_file_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            pl = PublicLog(base)
            self.assertTrue(pl.salt_file.exists())
            self.assertEqual(len(pl.salt_file.read_text(encoding="utf-8").strip()), 32)
            self.assertEqual(list(base.glob("*.tmp")), [])
            if sys.platform != "win32":
                mode = stat.S_IMODE(pl.salt_file.stat().st_mode)
                self.assertEqual(mode, 0o600)


@unittest.skipUnless(HAS_SERVER, "needs torch and server")
class AtomicStateAndLocksTests(unittest.TestCase):
    def test_subnet_ban_helpers_acquire_subnet_ban_lock(self):
        class _CountingLock:
            def __init__(self):
                self.acquires = 0
                self.releases = 0

            def acquire(self):
                self.acquires += 1
                return True

            def release(self):
                self.releases += 1

            def __enter__(self):
                self.acquire()
                return self

            def __exit__(self, *a):
                self.release()
                return False

        lock = _CountingLock()
        bans = {}
        flags = {}
        with (mock.patch.object(server, "_subnet_ban_lock", lock),
              mock.patch.object(server, "blacklisted_subnets", bans),
              mock.patch.object(server, "byzantine_flag_counts", flags),
              mock.patch.object(server.PUB, "event", lambda *a, **k: None)):
            server.ban_subnet("203.0.113.5", "test", hours=1)
            self.assertTrue(server.is_blacklisted("203.0.113.99"))
            snap = server._snapshot_byzantine_flag_counts()
            self.assertEqual(snap, {})
            with mock.patch.object(server, "_admin_ok", lambda s: s == "ok"), \
                 mock.patch.object(server, "_admin_secret", lambda r, s="": s), \
                 mock.patch.object(server, "update_and_save_status", lambda **k: None):
                listed = server.admin_list_bans(secret="ok")
                self.assertEqual(len(listed["subnets"]), 1)
                cleared = server.admin_clear_subnet_bans(secret="ok")
                self.assertEqual(cleared["subnets_cleared"], 1)

        self.assertGreaterEqual(lock.acquires, 5)
        self.assertEqual(lock.acquires, lock.releases)

    def test_cleanup_tick_evicts_stale_solo_and_paradigm_decls(self):
        now = time.time()
        solo_decl = {"alive": {"x": 1}, "pooled": {"x": 2}, "gone": {"x": 3}}
        paradigm_decl = {"alive": {"p": "a"}, "pooled": {"p": "b"}, "gone": {"p": "c"}}
        with tempfile.TemporaryDirectory() as tmp:
            ddir = Path(tmp) / "pending"
            ddir.mkdir()
            with (mock.patch.object(server, "active_clients", {"alive": now}),
                  mock.patch.object(server, "client_pool_map", {"pooled": "p1"}),
                  mock.patch.object(server, "_SOLO_DECL", solo_decl),
                  mock.patch.object(server, "_PARADIGM_DECL", paradigm_decl),
                  mock.patch.object(server, "DELTA_TEMP_DIR", ddir),
                  mock.patch.object(server, "pools", {}),
                  mock.patch.object(server, "ready_pools", []),
                  mock.patch.object(server, "_inflight_agg_deltas", {}),
                  mock.patch.object(server, "_cleanup_expired_uploads", lambda: None),
                  mock.patch.object(server, "_sweep_orphans", lambda: None),
                  mock.patch.object(server, "_pool_cleanup_tick", lambda: None),
                  mock.patch.object(server, "_trim_heap", lambda: 0.0)):
                server._cleanup_tick()

        self.assertEqual(set(solo_decl.keys()), {"alive", "pooled"})
        self.assertEqual(set(paradigm_decl.keys()), {"alive", "pooled"})

    def test_write_json_atomic_uses_unique_temp_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "status.json"
            seen_tmps = []
            real_replace = os.replace

            def spy_replace(src, dst):
                seen_tmps.append(Path(src).name)
                return real_replace(src, dst)

            with mock.patch("crowdgpt_server.server.os.replace", side_effect=spy_replace):
                server._write_json_atomic(target, {"n": 1})
                server._write_json_atomic(target, {"n": 2})

            self.assertEqual(len(seen_tmps), 2)
            self.assertNotEqual(seen_tmps[0], seen_tmps[1])
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])

    @unittest.skipIf(os.name == "nt", "NTFS concurrent MoveFileExW on one target")
    def test_write_json_atomic_uses_unique_temp_files_under_concurrency(self):
        with tempfile.TemporaryDirectory() as tmp:
            target = Path(tmp) / "status.json"
            errors = []

            def worker(idx):
                try:
                    for n in range(15):
                        server._write_json_atomic(target, {"worker": idx, "n": n})
                except Exception as exc:
                    errors.append(exc)

            threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
            for t in threads:
                t.start()
            for t in threads:
                t.join()

            self.assertEqual(errors, [])
            self.assertTrue(target.exists())
            self.assertEqual(list(Path(tmp).glob("*.tmp")), [])


if __name__ == "__main__":
    unittest.main()
