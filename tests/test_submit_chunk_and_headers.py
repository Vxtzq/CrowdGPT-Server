"""Regression tests for submit_chunk atomic temp files / status recheck and safe header parsing."""
from __future__ import annotations

import ast
import asyncio
import hashlib
import logging
import math
import os
import tempfile
import threading
import time
import unittest
import uuid
from pathlib import Path

SERVER_PY = Path(__file__).resolve().parents[1] / "server.py"
TREE = ast.parse(SERVER_PY.read_text(encoding="utf-8"), filename=str(SERVER_PY))


def _load(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            copy = ast.parse(ast.unparse(node)).body[0]
            copy.decorator_list = []
            body.append(copy)
    found = {n.name for n in body}
    missing = set(names) - found
    if missing:
        raise AssertionError(f"Missing functions in server.py: {sorted(missing)}")
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


class _HTTPException(Exception):
    def __init__(self, status_code, detail=None):
        super().__init__(status_code, detail)
        self.status_code = status_code
        self.detail = detail


class _ClientDisconnect(Exception):
    pass


class _StreamRequest:
    def __init__(self, chunks, headers=None, on_yield=None):
        self._chunks = list(chunks)
        self.headers = dict(headers or {})
        self._on_yield = on_yield

    async def stream(self):
        for i, chunk in enumerate(self._chunks):
            if self._on_yield is not None:
                await self._on_yield(i)
            yield chunk


class SubmitChunkSafetyTests(unittest.TestCase):
    def _make_env(self, up_dir: Path, *, total_bytes=32, chunk_size=16, chunks=2):
        upload_id = "a" * 32
        ns = {
            "os": os,
            "Path": Path,
            "time": time,
            "uuid": uuid,
            "hashlib": hashlib,
            "Request": object,
            "HTTPException": _HTTPException,
            "ClientDisconnect": _ClientDisconnect,
            "log": logging.getLogger("test_submit_chunk"),
            "ORCH": None,
            "uploads_lock": threading.RLock(),
            "_active_uploads": {
                upload_id: {
                    "dir": up_dir,
                    "status": "open",
                    "chunks": chunks,
                    "chunk_size": chunk_size,
                    "total_bytes": total_bytes,
                    "chunk_sizes": {},
                    "bytes_received": 0,
                    "received": set(),
                    "last_activity": time.time(),
                }
            },
            "_banned_reason": lambda req: None,
            "_valid_upload_id": lambda uid: isinstance(uid, str) and len(uid) == 32,
            "_assert_upload_owner": lambda up, req: None,
        }
        _load(("submit_chunk",), ns)
        return ns, upload_id

    def test_concurrent_retries_for_same_chunk_never_truncate_or_corrupt_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            up_dir = Path(tmp)
            ns, uid = self._make_env(up_dir, total_bytes=32, chunk_size=16, chunks=2)
            payload = b"ABCD1234EFGH5678"
            sha = hashlib.sha256(payload).hexdigest()

            async def _run():
                a_started = asyncio.Event()
                b_finished = asyncio.Event()

                async def on_a(i):
                    if i == 1:
                        a_started.set()
                        await b_finished.wait()

                req_a = _StreamRequest([payload[:8], payload[8:]],
                                       headers={"X-Chunk-Sha256": sha}, on_yield=on_a)
                req_b = _StreamRequest([payload], headers={"X-Chunk-Sha256": sha})

                async def run_b():
                    await a_started.wait()
                    res = await ns["submit_chunk"](req_b, uid, 0)
                    b_finished.set()
                    return res

                res_a, res_b = await asyncio.gather(
                    ns["submit_chunk"](req_a, uid, 0),
                    run_b(),
                )
                return res_a, res_b

            res_a, res_b = asyncio.run(_run())
            self.assertTrue(res_a["ok"] and res_b["ok"])
            self.assertEqual((up_dir / "part_000000.bin").read_bytes(), payload)
            self.assertEqual(list(up_dir.glob("*.tmp")), [])
            self.assertEqual(ns["_active_uploads"][uid]["bytes_received"], len(payload))
            self.assertEqual(ns["_active_uploads"][uid]["received"], {0})

    def test_submit_chunk_rechecks_open_status_before_replacing_final_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            up_dir = Path(tmp)
            ns, uid = self._make_env(up_dir, total_bytes=32, chunk_size=16, chunks=2)
            existing = up_dir / "part_000000.bin"
            existing.write_bytes(b"ORIGINAL")

            async def flip_to_finalizing(i):
                if i == 0:
                    ns["_active_uploads"][uid]["status"] = "finalizing"

            req = _StreamRequest([b"OVERWRITE"], on_yield=flip_to_finalizing)
            with self.assertRaises(_HTTPException) as cm:
                asyncio.run(ns["submit_chunk"](req, uid, 0))

            self.assertEqual(cm.exception.status_code, 409)
            self.assertEqual(existing.read_bytes(), b"ORIGINAL")
            self.assertEqual(list(up_dir.glob("*.tmp")), [])

    def test_submit_chunk_413_total_bytes_preserves_existing_valid_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            up_dir = Path(tmp)
            ns, uid = self._make_env(up_dir, total_bytes=8, chunk_size=16, chunks=2)
            existing = up_dir / "part_000000.bin"
            existing.write_bytes(b"12345")
            ns["_active_uploads"][uid]["chunk_sizes"][0] = 5
            ns["_active_uploads"][uid]["bytes_received"] = 5
            ns["_active_uploads"][uid]["received"].add(0)

            # Retry for chunk 0 exceeds declared total_bytes=8 while still <= chunk_size=16.
            req = _StreamRequest([b"0123456789"])
            with self.assertRaises(_HTTPException) as cm:
                asyncio.run(ns["submit_chunk"](req, uid, 0))

            self.assertEqual(cm.exception.status_code, 413)
            self.assertEqual(existing.read_bytes(), b"12345")
            self.assertEqual(ns["_active_uploads"][uid]["bytes_received"], 5)
            self.assertEqual(list(up_dir.glob("*.tmp")), [])

    def test_submit_chunk_missing_upload_dir_returns_404(self):
        with tempfile.TemporaryDirectory() as tmp:
            up_dir = Path(tmp) / "vanished"
            ns, uid = self._make_env(up_dir)
            req = _StreamRequest([b"data"])
            with self.assertRaises(_HTTPException) as cm:
                asyncio.run(ns["submit_chunk"](req, uid, 0))
            self.assertEqual(cm.exception.status_code, 404)

    def test_submit_chunk_vanished_temp_before_replace_returns_404(self):
        with tempfile.TemporaryDirectory() as tmp:
            up_dir = Path(tmp)
            ns, uid = self._make_env(up_dir)

            async def remove_temp_mid_stream(i):
                if i == 1:
                    for p in up_dir.glob("*.tmp"):
                        p.unlink()

            req = _StreamRequest([b"ab", b"cd"], on_yield=remove_temp_mid_stream)
            with self.assertRaises(_HTTPException) as cm:
                asyncio.run(ns["submit_chunk"](req, uid, 0))
            self.assertEqual(cm.exception.status_code, 404)


class ClientHardwareHeaderParsingTests(unittest.TestCase):
    def setUp(self):
        self.ns = _load(("_parse_nonneg_int_header", "_parse_nonneg_float_header"), {"math": math})

    def test_nonneg_int_header_handles_malformed_and_negative_values(self):
        fn = self.ns["_parse_nonneg_int_header"]
        for bad in (None, "", "   ", "abc", "1.5", "-3", "nan"):
            with self.subTest(bad=bad):
                self.assertEqual(fn(bad), 0)
        self.assertEqual(fn("-3", default=5), 5)
        self.assertEqual(fn("0"), 0)
        self.assertEqual(fn(" 7 "), 7)
        self.assertEqual(fn("9" * 50), 1_000_000)

    def test_nonneg_float_header_rejects_nan_inf_negative_and_clamps_huge_values(self):
        fn = self.ns["_parse_nonneg_float_header"]
        for bad in (None, "", "   ", "abc", "-1.0", "nan", "NaN", "inf", "-inf", "1e309"):
            with self.subTest(bad=bad):
                self.assertEqual(fn(bad), 0.0)
        self.assertEqual(fn("24.5"), 24.5)
        self.assertEqual(fn("48"), 48.0)
        self.assertEqual(fn("999999"), 4096.0)

    def test_get_task_uses_safe_parsers_for_oom_downscales_and_vram_gb(self):
        get_task_node = next(
            n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "get_task"
        )
        src = ast.unparse(get_task_node)
        self.assertIn("_parse_nonneg_int_header", src)
        self.assertIn("_parse_nonneg_float_header", src)
        self.assertNotIn("int(request.headers.get('X-Client-Oom-Downscales')", src)
        self.assertNotIn("float(request.headers.get('X-Client-Vram-Gb')", src)


if __name__ == "__main__":
    unittest.main()
