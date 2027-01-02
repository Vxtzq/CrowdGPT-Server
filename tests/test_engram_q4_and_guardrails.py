"""Unit tests for 4-bit (q4) engram delta codec and old-client rolling-upgrade guardrails.

Covers:
1. Row-major per-128-block symmetric q4 codec (`_engram_q4_row_bytes`,
   `_encode_engram_q4_rows`, `_decode_engram_q4_rows`): wire size, accuracy
   (cosine > 0.99), odd/non-multiple-of-128 widths, zero/extreme values,
   chunked streaming equivalence, and malformed/NaN/negative-scale rejection.
2. Rolling-upgrade guardrails:
   - `_engram_codec_gate` under `prefer` vs `reject`, `X-Client-Engram: 0`,
     and header-liar fast refusal.
   - `_load_min_client_version` with `CROWDGPT_MIN_CLIENT_VERSION` + file
     precedence and `_version_gate` semver ordering (`4.9 < 4.24`).
   - `CROWDGPT_SPARSE_FRAC` and `CROWDGPT_DENSE_DELTA_POLICY` env wiring.
3. End-to-end streaming decode in `process_decompressed_payload` for both q4
   and legacy bf16 (absent `engramCodec`), init mismatch, unknown codec,
   NaN-scale rejection, and `ENGRAM_CODEC_POLICY=reject`.
"""

import ast
import json
import logging
import math
import os
import struct
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional
from unittest import mock

import numpy as np

from server_source import SERVER_PY

SOURCE = SERVER_PY.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=str(SERVER_PY))

try:
    import torch
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


class _DummyHTTPException(Exception):
    def __init__(self, status_code: int, detail=None, headers=None):
        super().__init__(f"HTTP {status_code}: {detail}")
        self.status_code = status_code
        self.detail = detail
        self.headers = headers or {}


class _DummyResponse:
    def __init__(self, content=b"", status_code: int = 200, media_type: str = "", headers=None):
        self.content = content if isinstance(content, (bytes, bytearray)) else str(content).encode()
        self.status_code = status_code
        self.media_type = media_type
        self.headers = headers or {}


def _load_server_funcs(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            node.decorator_list = []
            body.append(node)
    found = {n.name for n in body}
    missing = set(names) - found
    if missing:
        raise AssertionError(f"Missing functions in server.py: {sorted(missing)}")
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


@unittest.skipUnless(HAS_TORCH, "needs torch")
class EngramQ4CodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ns = _load_server_funcs(
            ("_engram_q4_row_bytes", "_encode_engram_q4_rows", "_decode_engram_q4_rows"),
            {
                "np": np,
                "torch": torch,
                "_ENGRAM_IO_ROWS": 16,
                "ENGRAM_Q4_BLOCK": 128,
                "ENGRAM_Q4_LEVELS": 7,
            },
        )

    def test_row_bytes_formula(self):
        fn = self.ns["_engram_q4_row_bytes"]
        # Production dim=1536: 12 * 2B scales + 768B packed nibbles = 792 B (vs 3072 B bf16 = 3.88x)
        self.assertEqual(fn(1536), 792)
        self.assertEqual(fn(128), 66)
        self.assertEqual(fn(129), 69)
        self.assertEqual(fn(1), 3)
        self.assertEqual(fn(4), 4)
        with self.assertRaises(ValueError):
            fn(0)
        with self.assertRaises(ValueError):
            fn(-8)

    def test_roundtrip_accuracy_1536(self):
        torch.manual_seed(42)
        rows = torch.randn(40, 1536, dtype=torch.float32) * 0.01
        # Exact zero row + sparse spike row + very small subnormal-underflow row
        rows[0].zero_()
        rows[1] = 0.0
        rows[1, 17] = 0.25
        rows[1, 1535] = -0.18
        rows[2].fill_(1e-12)
        raw = self.ns["_encode_engram_q4_rows"](rows)
        self.assertEqual(len(raw), 40 * 792)
        dec = self.ns["_decode_engram_q4_rows"](raw, 40, 1536)
        self.assertEqual(tuple(dec.shape), (40, 1536))
        self.assertTrue(bool(torch.isfinite(dec).all()))
        # Zero row stays exact zero
        self.assertEqual(float(dec[0].abs().max()), 0.0)
        # Spike row preserves spikes tightly
        self.assertAlmostEqual(float(dec[1, 17]), 0.25, places=3)
        self.assertAlmostEqual(float(dec[1, 1535]), -0.18, places=3)
        # Global cosine across all rows > 0.99
        cos = float(torch.nn.functional.cosine_similarity(
            rows.reshape(1, -1), dec.reshape(1, -1)
        ).item())
        self.assertGreater(cos, 0.99)

    def test_roundtrip_non_multiple_of_128_and_odd_dims(self):
        torch.manual_seed(7)
        for dim in (1, 3, 4, 7, 127, 128, 129, 255, 257):
            rows = torch.randn(5, dim, dtype=torch.float32) * 0.05
            raw = self.ns["_encode_engram_q4_rows"](rows)
            self.assertEqual(len(raw), 5 * self.ns["_engram_q4_row_bytes"](dim))
            dec = self.ns["_decode_engram_q4_rows"](raw, 5, dim)
            self.assertEqual(tuple(dec.shape), (5, dim))
            self.assertTrue(bool(torch.isfinite(dec).all()))
            cos = float(torch.nn.functional.cosine_similarity(
                rows.reshape(1, -1), dec.reshape(1, -1)
            ).item())
            self.assertGreater(cos, 0.985, f"low cosine for dim={dim}: {cos}")

    def test_empty_zero_rows(self):
        raw = self.ns["_encode_engram_q4_rows"](torch.empty((0, 1536), dtype=torch.float32))
        self.assertEqual(raw, b"")
        dec = self.ns["_decode_engram_q4_rows"](b"", 0, 1536)
        self.assertEqual(tuple(dec.shape), (0, 1536))

    def test_chunked_streaming_matches_full_decode(self):
        torch.manual_seed(123)
        n_rows, dim = 50, 1536
        rows = torch.randn(n_rows, dim, dtype=torch.float32) * 0.02
        raw = self.ns["_encode_engram_q4_rows"](rows)
        full = self.ns["_decode_engram_q4_rows"](raw, n_rows, dim)
        rb = self.ns["_engram_q4_row_bytes"](dim)
        chunks = []
        for start in range(0, n_rows, 16):
            take = min(16, n_rows - start)
            piece = raw[start * rb:(start + take) * rb]
            chunks.append(self.ns["_decode_engram_q4_rows"](piece, take, dim))
        streamed = torch.cat(chunks, dim=0)
        self.assertTrue(torch.equal(full, streamed))

    def test_malformed_payloads_and_nibble_clamp(self):
        dim = 128
        rb = self.ns["_engram_q4_row_bytes"](dim)
        # Wrong length
        with self.assertRaises(ValueError):
            self.ns["_decode_engram_q4_rows"](b"\x00" * (rb - 1), 1, dim)
        with self.assertRaises(ValueError):
            self.ns["_decode_engram_q4_rows"](b"\x00" * (rb + 1), 1, dim)
        # Negative scale rejected
        neg_scale = np.array([-1.0], dtype="<f2").tobytes() + bytes([0x88] * (dim // 2))
        with self.assertRaises(ValueError):
            self.ns["_decode_engram_q4_rows"](neg_scale, 1, dim)
        # NaN / Inf scale yields non-finite output (caught by server isfinite guard)
        for bad_val in (float("nan"), float("inf")):
            bad_scale = np.array([bad_val], dtype="<f2").tobytes() + bytes([0x88] * (dim // 2))
            dec = self.ns["_decode_engram_q4_rows"](bad_scale, 1, dim)
            self.assertFalse(bool(torch.isfinite(dec).all()))
        # Corrupted nibble 0 (0 - 8 = -8) is clamped symmetrically to -7
        one_scale = np.array([1.0], dtype="<f2").tobytes() + bytes([0x00] * (dim // 2))
        dec = self.ns["_decode_engram_q4_rows"](one_scale, 1, dim)
        self.assertTrue(torch.allclose(dec, torch.full((1, dim), -7.0)))


class EngramGuardrailAndVersionGateTests(unittest.TestCase):
    def _make_gate_ns(self, tmpdir: Path, engram_codec="q4", policy="prefer", min_ver=""):
        log = logging.getLogger("test_guardrails")
        log.addHandler(logging.NullHandler())
        ns = {
            "os": os, "json": json, "time": time, "threading": threading,
            "Dict": Dict, "Optional": Optional, "Path": Path,
            "Request": object, "Response": _DummyResponse, "log": log,
            "MIN_CLIENT_VERSION_FILE": tmpdir / "min_client_version.json",
            "_min_client_version": min_ver,
            "_HF_DIFF": SimpleNamespace(min_client_version=""),
            "_block_unversioned": True,
            "CLIENT_ENGRAM_CODEC": engram_codec,
            "ENGRAM_CODEC_POLICY": policy,
            "_ENGRAM_LIARS": {},
            "_ENGRAM_LIAR_TTL_S": 6 * 3600,
            "_ENGRAM_LIARS_LOCK": threading.Lock(),
            "get_client_key": lambda req: req.headers.get("X-Test-Key", "peer1"),
        }
        return _load_server_funcs(
            ("_vtuple", "_effective_min_client_version", "_load_min_client_version", "_version_gate",
             "_mark_engram_liar", "_engram_liar_age", "_engram_codec_gate"),
            ns,
        )

    def test_engram_codec_gate_prefer_allows_legacy_clients(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_gate_ns(Path(tmp), engram_codec="q4", policy="prefer")
            req = SimpleNamespace(headers={})
            self.assertIsNone(ns["_engram_codec_gate"](req))

    def test_engram_codec_gate_reject_blocks_legacy_and_allows_q4_or_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_gate_ns(Path(tmp), engram_codec="q4", policy="reject")
            # Missing header -> 426
            r_old = ns["_engram_codec_gate"](SimpleNamespace(headers={}))
            self.assertIsNotNone(r_old)
            self.assertEqual(r_old.status_code, 426)
            self.assertEqual(r_old.headers.get("X-Status"), "update")
            self.assertEqual(r_old.headers.get("X-Required-Engram-Codec"), "q4")
            body = json.loads(r_old.content.decode())
            self.assertEqual(body["reason"], "engram_q4_required")
            # Explicit bf16 -> 426
            r_bf16 = ns["_engram_codec_gate"](SimpleNamespace(headers={"X-Client-Engram-Codec": "bf16"}))
            self.assertEqual(r_bf16.status_code, 426)
            # Explicit q4 -> allowed
            self.assertIsNone(ns["_engram_codec_gate"](SimpleNamespace(headers={"X-Client-Engram-Codec": "q4"})))
            # Engram disabled -> allowed even without q4 header
            self.assertIsNone(ns["_engram_codec_gate"](SimpleNamespace(headers={"X-Client-Engram": "0"})))

    def test_engram_liar_blocked_immediately_under_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_gate_ns(Path(tmp), engram_codec="q4", policy="reject")
            self.assertTrue(ns["_mark_engram_liar"]("peer_liar"))
            self.assertFalse(ns["_mark_engram_liar"]("peer_liar"))
            req = SimpleNamespace(headers={"X-Test-Key": "peer_liar", "X-Client-Engram-Codec": "q4"})
            resp = ns["_engram_codec_gate"](req)
            self.assertIsNotNone(resp)
            self.assertEqual(resp.status_code, 426)
            self.assertEqual(json.loads(resp.content.decode())["reason"], "engram_codec_header_lies")

    def test_min_client_version_env_and_semver_ordering(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            ns = self._make_gate_ns(tpath)
            # Env only
            with mock.patch.dict(os.environ, {"CROWDGPT_MIN_CLIENT_VERSION": "4.24"}):
                self.assertEqual(ns["_load_min_client_version"](), "4.24")
            # File older than env -> env wins at startup
            (tpath / "min_client_version.json").write_text(json.dumps({"min": "4.13"}))
            with mock.patch.dict(os.environ, {"CROWDGPT_MIN_CLIENT_VERSION": "4.24"}):
                self.assertEqual(ns["_load_min_client_version"](), "4.24")
            # File newer than env -> file wins
            (tpath / "min_client_version.json").write_text(json.dumps({"min": "4.25"}))
            with mock.patch.dict(os.environ, {"CROWDGPT_MIN_CLIENT_VERSION": "4.24"}):
                self.assertEqual(ns["_load_min_client_version"](), "4.25")
            # Semver gate: 4.9 < 4.24 must be 426 (not string-compared!)
            ns["_min_client_version"] = "4.24"
            r_49 = ns["_version_gate"](SimpleNamespace(headers={"X-Client-Version": "4.9"}))
            self.assertIsNotNone(r_49)
            self.assertEqual(r_49.status_code, 426)
            r_423 = ns["_version_gate"](SimpleNamespace(headers={"X-Client-Version": "4.23"}))
            self.assertEqual(r_423.status_code, 426)
            self.assertIsNone(ns["_version_gate"](SimpleNamespace(headers={"X-Client-Version": "4.24"})))
            self.assertIsNone(ns["_version_gate"](SimpleNamespace(headers={"X-Client-Version": "4.25"})))

    def test_web_trainer_has_its_own_version_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            ns = self._make_gate_ns(Path(tmp), min_ver="4.70")
            web = {"X-Client-Backend": "WEBGPU", "X-Client-Version": "4.45"}
            # The desktop floor does not lock out the browser.
            self.assertIsNone(ns["_version_gate"](SimpleNamespace(headers=web)))
            self.assertIsNone(ns["_version_gate"](SimpleNamespace(headers={**web, "X-Client-Backend": "webgpu"})))
            # Desktop clients still get it.
            r = ns["_version_gate"](SimpleNamespace(headers={"X-Client-Backend": "CUDA", "X-Client-Version": "4.45"}))
            self.assertEqual(r.status_code, 426)
            self.assertEqual(json.loads(r.content.decode())["minVersion"], "4.70")
            # A web floor applies to the browser only.
            ns["_min_web_client_version"] = "4.50"
            r = ns["_version_gate"](SimpleNamespace(headers=web))
            self.assertEqual(r.status_code, 426)
            self.assertEqual(json.loads(r.content.decode())["minVersion"], "4.50")
            self.assertIsNone(ns["_version_gate"](SimpleNamespace(headers={**web, "X-Client-Version": "4.50"})))
            ns["_min_client_version"] = ""
            self.assertIsNone(ns["_version_gate"](SimpleNamespace(headers={"X-Client-Version": "4.45"})))

    def test_server_source_wires_env_knobs_and_gates(self):
        self.assertIn('os.getenv("CROWDGPT_SPARSE_FRAC"', SOURCE)
        self.assertIn('os.getenv("CROWDGPT_DENSE_DELTA_POLICY"', SOURCE)
        self.assertIn('os.getenv("CROWDGPT_ENGRAM_CODEC"', SOURCE)
        self.assertIn('os.getenv("CROWDGPT_ENGRAM_CODEC_POLICY"', SOURCE)
        self.assertIn('os.getenv("CROWDGPT_MIN_CLIENT_VERSION"', SOURCE)
        self.assertIn('"targetEngramCodec": CLIENT_ENGRAM_CODEC', SOURCE)
        self.assertIn('"engramCodec": CLIENT_ENGRAM_CODEC', SOURCE)
        self.assertIn('"engramCodecPolicy": ENGRAM_CODEC_POLICY', SOURCE)
        self.assertIn('"minClientVersion": _min_client_version or None', SOURCE)
        self.assertIn('_engram_gate = _engram_codec_gate(request)', SOURCE)


@unittest.skipUnless(HAS_TORCH, "needs torch")
class StreamingEngramSubmitTests(unittest.TestCase):
    """Test streaming q4 and legacy bf16 engram decode through `process_decompressed_payload`."""

    def _run_submit_case(self, tmpdir: Path, body_dict: dict, base_bytes: bytes,
                         engram_idx: np.ndarray, engram_payload: bytes,
                         engram_policy: str = "prefer", init_meta=None):
        log = logging.getLogger("test_submit_engram")
        log.addHandler(logging.NullHandler())
        banned = []
        marked_liars = []
        pub_events = []

        def _read_exact(f, n):
            chunks = []
            rem = n
            while rem > 0:
                b = f.read(rem)
                if not b:
                    break
                chunks.append(b)
                rem -= len(b)
            return b"".join(chunks)

        dim = 128
        model_size = 16
        delta_dir = tmpdir / "deltas"
        delta_dir.mkdir(exist_ok=True)
        work_tmp = tmpdir / "work"
        work_tmp.mkdir(exist_ok=True)

        dec_path = tmpdir / "payload.bin"
        hdr = json.dumps(body_dict).encode("utf-8")
        with open(dec_path, "wb") as f:
            f.write(struct.pack("<I", len(hdr)))
            f.write(hdr)
            f.write(base_bytes)
            if len(engram_idx) > 0:
                f.write(engram_idx.astype("<u4").tobytes())
                f.write(engram_payload)

        ns = {
            "os": os, "json": json, "math": math, "struct": struct, "time": time,
            "tempfile": tempfile, "np": np, "torch": torch, "log": log,
            "Optional": Optional, "Dict": Dict, "Request": object,
            "HTTPException": _DummyHTTPException,
            "MODEL_SIZE": model_size,
            "MAX_SUBMIT_HEADER_BYTES": 4 * 1024 * 1024,   # process_decompressed_payload refuses oversized headers before reading
            "MODEL_CONFIG": {"dim": dim},
            "ENG_NUM_BUCKETS": 1000,
            "_ENGRAM_IO_ROWS": 8,
            "ENGRAM_Q4_BLOCK": 128,
            "ENGRAM_Q4_LEVELS": 7,
            "WORK_TMP": work_tmp,
            "DELTA_TEMP_DIR": delta_dir,
            "HARDEN": {"ENGRAM_ROW_NORM_MAX": 10.0, "MAX_LOCAL_STEPS": 5000},
            "FL_CONFIG": {"DELTA_NORM_ABSOLUTE_MAX": 1e6},
            "LORA_CONFIG": {"FULL_RANK": dim},
            "CLIENT_CODEC": "off",
            "USE_SPK3": False,
            "CLIENT_SPARSE_FRAC": 0.03125,
            "DENSE_DELTA_POLICY": "deprecated",
            "CLIENT_ENGRAM_CODEC": "q4",
            "ENGRAM_CODEC_POLICY": engram_policy,
            "round_state": {"current_round": 1},
            "db": {"tasks": {"t1": {"round": 1, "shardId": "p1", "targetLocalSteps": 100, "targetOptimizer": "adamw_fp32"}}},
            "PUB": SimpleNamespace(
                who=lambda k: k,
                event=lambda *a, **kw: pub_events.append((a, kw)),
            ),
            "_ticket_rejection": lambda *a, **kw: None,
            "_check_receipt": lambda *a, **kw: None,
            "_check_submission_quota": lambda *a, **kw: None,
            "_bytes_per_param": lambda fmt: 2,
            "_decode_delta_chunk": lambda buf, fmt: torch.frombuffer(buf, dtype=torch.uint16).view(torch.bfloat16).float(),
            "_encode_float32_to_bf16_bytes": lambda t: t.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes(),
            "read_exact": _read_exact,
            "ban_subnet": lambda ip, reason: banned.append((ip, reason)),
            "_mark_engram_liar": lambda k: (marked_liars.append(k) or True),
            "_projection_required": lambda: False,
            "_EMB_SHARED_AT": "2026-12-05T18:00:00Z",
        }
        _load_server_funcs(
            ("_engram_q4_row_bytes", "_encode_engram_q4_rows", "_decode_engram_q4_rows",
             "_write_engram_tail_from_file", "_cc_matches_ticket", "process_decompressed_payload"),
            ns,
        )
        # We want to verify everything up to writing the final delta file; intercept
        # right after task_meta lookup fails or let it fail cleanly on a known sentinel
        # after engram streaming completes.
        ns["db"]["tasks"] = {}   # triggers 404 Task expired AFTER engram decode+validation!
        saved_temp_engrams = []
        orig_unlink = os.unlink

        # Capture temp_engram_path contents right before finally cleans it up
        def _spy_unlink(p):
            if str(p).endswith(".engram") and os.path.exists(p):
                saved_temp_engrams.append(Path(p).read_bytes())
            return orig_unlink(p)

        req = SimpleNamespace(headers={"X-Client-Engram-Codec": "q4"})
        err = None
        with mock.patch("os.unlink", side_effect=_spy_unlink):
            try:
                ns["process_decompressed_payload"](str(dec_path), "1.2.3.4", "peer1", req, init_meta=init_meta)
            except _DummyHTTPException as exc:
                err = exc
        return err, saved_temp_engrams, banned, marked_liars, ns

    def test_q4_streams_multi_chunk_decodes_clips_and_writes_bf16(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            torch.manual_seed(99)
            base_bf16 = (torch.randn(16) * 0.1).to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            n_rows, dim = 20, 128   # > _ENGRAM_IO_ROWS=8 -> tests 3 streaming chunks!
            rows = torch.randn(n_rows, dim, dtype=torch.float32) * 0.05
            rows[0] = torch.full((dim,), 2.0)   # norm = 2 * sqrt(128) = 22.6 > ENGRAM_ROW_NORM_MAX=10.0 -> clipped!
            idx = np.arange(10, 10 + n_rows, dtype=np.uint32)
            ns_enc = _load_server_funcs(
                ("_engram_q4_row_bytes", "_encode_engram_q4_rows", "_decode_engram_q4_rows"),
                {"np": np, "torch": torch, "_ENGRAM_IO_ROWS": 8, "ENGRAM_Q4_BLOCK": 128, "ENGRAM_Q4_LEVELS": 7},
            )
            q4_bytes = ns_enc["_encode_engram_q4_rows"](rows)
            body = {
                "taskId": "t1", "weightFormat": "bf16", "hasEngram": True,
                "engramSparseCount": n_rows, "engramCodec": "q4",
            }
            err, saved, banned, liars, _ = self._run_submit_case(
                tpath, body, base_bf16, idx, q4_bytes, engram_policy="reject",
                init_meta={"taskId": "t1", "weightFormat": "bf16", "hasEngram": True,
                           "engramSparseCount": n_rows, "engramCodec": "q4"},
            )
            # Passed engram decode cleanly and hit the post-decode task lookup sentinel (404)
            self.assertIsNotNone(err)
            self.assertEqual(err.status_code, 404)
            self.assertEqual(banned, [])
            self.assertEqual(liars, [])
            self.assertEqual(len(saved), 1)
            # Decoded temp file is standard bf16 (n_rows * dim * 2 bytes)
            decoded_bf16 = torch.frombuffer(bytearray(saved[0]), dtype=torch.uint16).view(torch.bfloat16).reshape(n_rows, dim).float()
            # Row 0 was clipped to norm ~ 10.0
            self.assertAlmostEqual(float(decoded_bf16[0].norm()), 10.0, delta=0.15)
            # Remaining rows closely match input (cos > 0.99)
            cos = float(torch.nn.functional.cosine_similarity(
                rows[1:].reshape(1, -1), decoded_bf16[1:].reshape(1, -1)
            ).item())
            self.assertGreater(cos, 0.99)

    def test_legacy_bf16_accepted_under_prefer_and_rejected_under_reject(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            base_bf16 = (torch.randn(16) * 0.1).to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            rows_bf16 = (torch.randn(4, 128) * 0.05).to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            idx = np.array([1, 2, 3, 4], dtype=np.uint32)
            # Legacy client omits engramCodec completely
            body = {"taskId": "t1", "weightFormat": "bf16", "hasEngram": True, "engramSparseCount": 4}
            err_pref, saved_pref, _, liars_pref, _ = self._run_submit_case(
                tpath, body, base_bf16, idx, rows_bf16, engram_policy="prefer"
            )
            self.assertEqual(err_pref.status_code, 404)   # passed engram decode!
            self.assertEqual(len(saved_pref), 1)
            self.assertEqual(liars_pref, [])

            err_rej, saved_rej, _, liars_rej, _ = self._run_submit_case(
                tpath, body, base_bf16, idx, rows_bf16, engram_policy="reject"
            )
            self.assertEqual(err_rej.status_code, 426)
            self.assertEqual(saved_rej, [])
            self.assertEqual(liars_rej, ["peer1"])

    def test_init_mismatch_unknown_codec_and_nan_scale(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            base_bf16 = (torch.randn(16) * 0.1).to(torch.bfloat16).view(torch.uint16).numpy().tobytes()
            idx = np.array([1], dtype=np.uint32)
            # Init mismatch on engramCodec
            body = {"taskId": "t1", "weightFormat": "bf16", "hasEngram": True,
                    "engramSparseCount": 1, "engramCodec": "bf16"}
            err, _, _, _, _ = self._run_submit_case(
                tpath, body, base_bf16, idx, b"\x00" * 256,
                init_meta={"taskId": "t1", "weightFormat": "bf16", "hasEngram": True,
                           "engramSparseCount": 1, "engramCodec": "q4"},
            )
            self.assertEqual(err.status_code, 400)
            self.assertIn("engramCodec", str(err.detail))

            # Unsupported engramCodec
            body_bad = {"taskId": "t1", "weightFormat": "bf16", "hasEngram": True,
                        "engramSparseCount": 1, "engramCodec": "int4"}
            err2, _, _, _, _ = self._run_submit_case(tpath, body_bad, base_bf16, idx, b"\x00" * 66)
            self.assertEqual(err2.status_code, 400)

            # NaN fp16 scale triggers ban + 400
            nan_row = np.array([float("nan")], dtype="<f2").tobytes() + bytes([0x88] * 64)
            body_q4 = {"taskId": "t1", "weightFormat": "bf16", "hasEngram": True,
                       "engramSparseCount": 1, "engramCodec": "q4"}
            err3, _, banned3, _, _ = self._run_submit_case(tpath, body_q4, base_bf16, idx, nan_row)
            self.assertEqual(err3.status_code, 400)
            self.assertEqual(len(banned3), 1)
            self.assertIn("NaN/Inf", banned3[0][1])


if __name__ == "__main__":
    unittest.main()
