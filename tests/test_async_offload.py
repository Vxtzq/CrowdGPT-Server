"""Regression tests verifying blocking work in async routes/middlewares stays off the event loop."""
from __future__ import annotations

import asyncio
import hashlib
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

try:
    import torch  # noqa: F401
    from crowdgpt_server import server
    from starlette.responses import JSONResponse
except ImportError as _missing:  # pragma: no cover
    raise unittest.SkipTest(f"needs torch and server: {_missing}")


class _StreamReq:
    def __init__(self, chunks, headers=None, path="/fl/submit/chunk", host="127.0.0.1"):
        self._chunks = list(chunks)
        self.headers = dict(headers or {})
        self.url = SimpleNamespace(path=path)
        self.client = SimpleNamespace(host=host)

    async def stream(self):
        for chunk in self._chunks:
            yield chunk


class AsyncOffloadTests(unittest.TestCase):
    def test_count_refusals_offloads_lock_and_pub_event_off_event_loop(self):
        loop_tid = threading.get_ident()
        seen_tids = []

        def fake_pub_event(*args, **kwargs):
            seen_tids.append(threading.get_ident())

        req = _StreamReq([], path="/fl/task")

        async def call_next(_req):
            return JSONResponse({"detail": "denied"}, status_code=403)

        with (mock.patch.object(server, "_REFUSED", {}),
              mock.patch.object(server.PUB, "event", side_effect=fake_pub_event)):
            asyncio.run(server._count_refusals(req, call_next))

        self.assertEqual(len(seen_tids), 1)
        self.assertNotEqual(seen_tids[0], loop_tid)

    def test_stamp_country_middleware_offloads_stamping_off_event_loop(self):
        loop_tid = threading.get_ident()
        seen_tids = []

        def fake_stamp(_req):
            seen_tids.append(threading.get_ident())

        req = _StreamReq([], path="/fl/task")

        async def call_next(_req):
            return "ok"

        with mock.patch.object(server, "stamp_client_country", side_effect=fake_stamp):
            res = asyncio.run(server._stamp_country_middleware(req, call_next))

        self.assertEqual(res, "ok")
        self.assertEqual(len(seen_tids), 1)
        self.assertNotEqual(seen_tids[0], loop_tid)

    def test_submit_chunk_offloads_disk_io_and_sqlite_off_event_loop(self):
        loop_tid = threading.get_ident()
        mark_tids = []
        payload = b"0123456789abcdef"
        sha = hashlib.sha256(payload).hexdigest()
        upload_id = "e" * 32

        fake_orch = SimpleNamespace(
            submission=SimpleNamespace(
                mark_chunk=lambda uid, idx, size=0: mark_tids.append((threading.get_ident(), uid, idx, size))
            )
        )

        with tempfile.TemporaryDirectory() as tmp:
            up_dir = Path(tmp)
            uploads = {
                upload_id: {
                    "dir": up_dir,
                    "status": "open",
                    "chunks": 1,
                    "chunk_size": len(payload),
                    "total_bytes": len(payload),
                    "chunk_sizes": {},
                    "bytes_received": 0,
                    "received": set(),
                    "last_activity": time.time(),
                    "client_key": "ip:127.0.0.1",
                    "user_uuid": None,
                }
            }
            req = _StreamReq([payload[:8], payload[8:]], headers={"X-Chunk-Sha256": sha})
            with (mock.patch.object(server, "_active_uploads", uploads),
                  mock.patch.object(server, "ORCH", fake_orch),
                  mock.patch.object(server, "_banned_reason", lambda _r: None),
                  mock.patch.object(server, "_assert_upload_owner", lambda _u, _r: None)):
                res = asyncio.run(server.submit_chunk(req, upload_id, 0))

            self.assertTrue(res["ok"])
            self.assertEqual((up_dir / "part_000000.bin").read_bytes(), payload)
            self.assertEqual(list(up_dir.glob("*.tmp")), [])
            self.assertEqual(len(mark_tids), 1)
            self.assertNotEqual(mark_tids[0][0], loop_tid)

    def test_object_put_offloads_stream_writes_and_commit(self):
        loop_tid = threading.get_ident()
        commit_tids = []
        payload = b"hello-object-store"
        sha = hashlib.sha256(payload).hexdigest()

        with tempfile.TemporaryDirectory() as tmp:
            work_tmp = Path(tmp)

            class _Store:
                def verify(self, key, exp, digest, sig):
                    return True

                def commit_file(self, key, src, expected_sha256=None):
                    commit_tids.append(threading.get_ident())
                    self.saved = Path(src).read_bytes()
                    return {"key": key, "sha256": expected_sha256, "size": len(self.saved)}

            store = _Store()
            req = _StreamReq([payload[:5], payload[5:]], path="/fl/object/deltas/a.bin")
            with (mock.patch.object(server, "OBJECT_STORE", store),
                  mock.patch.object(server, "WORK_TMP", work_tmp)):
                res = asyncio.run(server.object_put(req, "deltas/a.bin", int(time.time()) + 60, sha, "sig"))

            self.assertTrue(res["ok"])
            self.assertEqual(store.saved, payload)
            self.assertEqual(list(work_tmp.glob("*.part")), [])
            self.assertEqual(len(commit_tids), 1)
            self.assertNotEqual(commit_tids[0], loop_tid)

    def test_submit_delta_offloads_writes_without_using_request_pool(self):
        loop_tid = threading.get_ident()
        proc_tids = []
        payload = b"compressed-delta-bytes"
        seen_bytes = []

        def fake_process(path, ip, ck, req, _extra):
            proc_tids.append(threading.get_ident())
            seen_bytes.append(Path(path).read_bytes())
            return {"status": "success"}

        req = _StreamReq([payload[:10], payload[10:]], path="/fl/submit")
        with (mock.patch.object(server, "_banned_reason", lambda _r: None),
              mock.patch.object(server, "_version_gate", lambda _r: None),
              mock.patch.object(server, "round_state", {"is_aggregating": False}),
              mock.patch.object(server, "_check_upload_capacity", lambda: None),
              mock.patch.object(server, "_capture_client_key", lambda *a: None),
              mock.patch.object(server, "_guarded_process", side_effect=fake_process),
              mock.patch.object(server, "run_in_threadpool", side_effect=AssertionError("must not use request pool"))):
            res = asyncio.run(server.submit_delta(req))

        self.assertEqual(res, {"status": "success"})
        self.assertEqual(seen_bytes, [payload])
        self.assertEqual(len(proc_tids), 1)
        self.assertNotEqual(proc_tids[0], loop_tid)

    def test_create_proposal_offloads_auth_and_sqlite_off_event_loop(self):
        loop_tid = threading.get_ident()
        auth_tids = []
        create_tids = []

        def fake_user(_req):
            auth_tids.append(threading.get_ident())
            return {"uuid": "u-prop"}

        fake_orch = SimpleNamespace(
            proposals=SimpleNamespace(
                create=lambda title, text, uid: (
                    create_tids.append((threading.get_ident(), title, text, uid))
                    or {"proposal_id": "p1", "title": title}
                )
            )
        )

        async def fake_read_json(_req, _limit):
            return {"title": "Test", "body": "Body"}

        req = _StreamReq([], path="/api/proposals")
        with (mock.patch.object(server, "ORCH", fake_orch),
              mock.patch.object(server, "get_current_user", side_effect=fake_user),
              mock.patch.object(server, "_rate_limit_auth", lambda *a: True),
              mock.patch.object(server, "_read_json_object", side_effect=fake_read_json)):
            res = asyncio.run(server.create_proposal(req))

        self.assertEqual(res["proposal_id"], "p1")
        self.assertEqual(len(auth_tids), 1)
        self.assertNotEqual(auth_tids[0], loop_tid)
        self.assertEqual(len(create_tids), 1)
        self.assertNotEqual(create_tids[0][0], loop_tid)

    def test_streaming_handlers_close_and_unlink_temp_files_when_cancelled(self):
        # Simulates Starlette/AnyIO level-triggered cancellation where awaiting
        # run_in_threadpool / _run_bulk inside finally immediately raises CancelledError.
        class _CancellingStreamReq(_StreamReq):
            async def stream(self):
                yield b"partial-data"
                raise asyncio.CancelledError()

        async def _cancelled_offload(fn, *args):
            if fn.__name__ in ("_close_and_unlink", "_close_only"):
                raise asyncio.CancelledError()
            return fn(*args)

        # 1. object_put
        with tempfile.TemporaryDirectory() as tmp:
            work_tmp = Path(tmp)

            class _Store:
                def verify(self, *a):
                    return True

            req = _CancellingStreamReq([], path="/fl/object/deltas/a.bin")
            with (mock.patch.object(server, "OBJECT_STORE", _Store()),
                  mock.patch.object(server, "WORK_TMP", work_tmp),
                  mock.patch.object(server, "run_in_threadpool", side_effect=_cancelled_offload)):
                with self.assertRaises(asyncio.CancelledError):
                    asyncio.run(server.object_put(req, "deltas/a.bin", int(time.time()) + 60, "a" * 64, "sig"))
            self.assertEqual(list(work_tmp.glob("*.part")), [])

        # 2. submit_chunk
        upload_id = "f" * 32
        with tempfile.TemporaryDirectory() as tmp:
            up_dir = Path(tmp)
            uploads = {
                upload_id: {
                    "dir": up_dir,
                    "status": "open",
                    "chunks": 1,
                    "chunk_size": 1024,
                    "total_bytes": 1024,
                    "chunk_sizes": {},
                    "bytes_received": 0,
                    "received": set(),
                    "last_activity": time.time(),
                }
            }
            req = _CancellingStreamReq([], path="/fl/submit/chunk")
            with (mock.patch.object(server, "_active_uploads", uploads),
                  mock.patch.object(server, "_banned_reason", lambda _r: None),
                  mock.patch.object(server, "_assert_upload_owner", lambda _u, _r: None),
                  mock.patch.object(server, "run_in_threadpool", side_effect=_cancelled_offload)):
                with self.assertRaises(asyncio.CancelledError):
                    asyncio.run(server.submit_chunk(req, upload_id, 0))
            self.assertEqual(list(up_dir.glob("*.tmp")), [])

        # 3. submit_delta
        created = []
        real_ntf = server.tempfile.NamedTemporaryFile

        def _track_ntf(*args, **kwargs):
            f = real_ntf(*args, **kwargs)
            created.append(f)
            return f

        req = _CancellingStreamReq([], path="/fl/submit")
        with (mock.patch.object(server, "_banned_reason", lambda _r: None),
              mock.patch.object(server, "_version_gate", lambda _r: None),
              mock.patch.object(server, "round_state", {"is_aggregating": False}),
              mock.patch.object(server, "_check_upload_capacity", lambda: None),
              mock.patch.object(server, "_capture_client_key", lambda *a: None),
              mock.patch.object(server, "_run_bulk", side_effect=_cancelled_offload),
              mock.patch.object(server.tempfile, "NamedTemporaryFile", side_effect=_track_ntf)):
            with self.assertRaises(asyncio.CancelledError):
                asyncio.run(server.submit_delta(req))
        self.assertEqual(len(created), 1)
        self.assertTrue(created[0].closed)
        self.assertFalse(Path(created[0].name).exists())


if __name__ == "__main__":
    unittest.main()
