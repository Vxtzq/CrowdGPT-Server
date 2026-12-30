"""Tests for sanitized HF upload diagnostics, retry backoff, and multi-mount disk reporting."""
from __future__ import annotations

import ast
import contextlib
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Optional
from unittest import mock

from server_source import server_function


def _load_funcs(names, extra_ns=None):
    ns = {
        "Optional": Optional,
        "Path": Path,
        "os": os,
        "re": re,
        "shutil": shutil,
        "tempfile": tempfile,
        "time": time,
        "log": logging.getLogger("test_hf_diag"),
    }
    if extra_ns:
        ns.update(extra_ns)
    mod = ast.Module(
        body=[server_function(n, strip_decorators=True) for n in names],
        type_ignores=[],
    )
    ast.fix_missing_locations(mod)
    exec(compile(mod, "server.py", "exec"), ns)
    return ns


class HfUploadDiagnosticsUnitTests(unittest.TestCase):
    def test_sanitize_hf_error_scrubs_secrets_urls_ips_and_uuids(self):
        ns = _load_funcs(
            ("_sanitize_hf_error",),
            {"HF_TOKEN": "super_secret_hf_val", "ADMIN_SECRET": "adm_secret_1234"},
        )
        san = ns["_sanitize_hf_error"]

        raw = RuntimeError(
            "403 Client Error: Forbidden for url: "
            "https://huggingface.co/api/models/CrowdGPT/Crowd-v1.7/preupload/main"
            "?token=abc123&X-Amz-Signature=deadbeef "
            "Authorization: Bearer tok_xyz999 hf_AbCdEfGhIjKlMnOp "
            "super_secret_hf_val adm_secret_1234 "
            "host=203.0.113.42 req=3f2b8c1e-9a4d-4e7b-8f10-2c6d5e4a1b90"
        )
        out = san(raw, max_len=400)
        self.assertIn("RuntimeError: 403 Client Error: Forbidden", out)
        for forbidden in (
            "abc123",
            "deadbeef",
            "tok_xyz999",
            "hf_AbCdEfGhIjKlMnOp",
            "super_secret_hf_val",
            "adm_secret_1234",
            "203.0.113.42",
            "3f2b8c1e-9a4d-4e7b-8f10-2c6d5e4a1b90",
        ):
            self.assertNotIn(forbidden, out)
        self.assertIn("[redacted]", out)
        self.assertIn("[ip]", out)
        self.assertIn("[id]", out)

        long_out = san("x" * 500, max_len=120)
        self.assertLessEqual(len(long_out), 120)
        self.assertTrue(long_out.endswith("…"))

    def test_retry_backoff_doubles_and_caps_from_last_attempt_completion(self):
        state = {
            "consecutive_failures": 0,
            "last_error": None,
            "last_error_at": None,
            "last_ok_at": None,
            "last_attempt_at": None,
            "last_step": None,
        }
        ns = _load_funcs(
            (
                "_sanitize_hf_error",
                "_hf_retry_backoff_s",
                "_record_hf_upload_success",
                "_record_hf_upload_failure",
                "_hf_upload_status",
                "_hf_upload_steps",
                "_should_periodic_hf_upload",
            ),
            {
                "MODEL_VERSION": "v1.7",
                "HF_ENABLED": True,
                "round_state": {"is_aggregating": False},
                "hf_upload_lock": threading.Lock(),
                "global_step": 5950,
                "hf_revision_global_step": 5782,
                "last_hf_upload_time": 1000.0,
                "_last_periodic_hf_attempt": 0.0,
                "HF_UPLOAD_MAX_STEPS": 20,
                "HF_UPLOAD_MIN_INTERVAL_S": 1500.0,
                "HF_UPLOAD_INTERVAL_HOURS": 2.0,
                "HF_RETRY_BASE_S": 300.0,
                "HF_RETRY_MAX_S": 1800.0,
                "_HF_UPLOAD_STATE": state,
            },
        )
        backoff = ns["_hf_retry_backoff_s"]
        due = ns["_should_periodic_hf_upload"]

        self.assertEqual(backoff(0), 300.0)
        self.assertEqual(backoff(1), 300.0)
        self.assertEqual(backoff(2), 600.0)
        self.assertEqual(backoff(3), 1200.0)
        self.assertEqual(backoff(4), 1800.0)
        self.assertEqual(backoff(10), 1800.0)

        # Simulate attempt starting at t=3000 and finishing with failure at t=3400 (400s later).
        ns["_last_periodic_hf_attempt"] = 3000.0
        ns["_record_hf_upload_failure"](OSError("No space left on device"), step=5950, ts=3400.0)
        # At t=3500: even though 500s passed since start (3000), only 100s passed since completion (3400) < 300s!
        self.assertFalse(due(3500.0))
        self.assertTrue(due(3701.0))

        # Second failure doubles backoff to 600s from completion.
        ns["_record_hf_upload_failure"](RuntimeError("403 Forbidden"), step=5950, ts=4000.0)
        self.assertFalse(due(4599.0))
        self.assertTrue(due(4601.0))
        st = ns["_hf_upload_status"](now_ts=4100.0)
        self.assertEqual(st["consecutiveFailures"], 2)
        self.assertEqual(st["backoffSeconds"], 600)
        self.assertEqual(st["nextAttemptInSeconds"], 500)
        self.assertIn("403 Forbidden", st["lastError"])

        # Success resets failure count and error cleanly.
        ns["_record_hf_upload_success"](5950, ts=4700.0)
        st_ok = ns["_hf_upload_status"](now_ts=4705.0)
        self.assertEqual(st_ok["consecutiveFailures"], 0)
        self.assertIsNone(st_ok["lastError"])
        self.assertEqual(st_ok["lastOkAt"], 4700.0)
        self.assertEqual(st_ok["nextAttemptInSeconds"], 0)

    def test_bg_hf_upload_skips_redundant_hf_status_push_on_failed_periodic_sync(self):
        state = {
            "consecutive_failures": 0,
            "last_error": None,
            "last_error_at": None,
            "last_ok_at": None,
            "last_attempt_at": None,
            "last_step": None,
        }
        status_calls = []
        mem_ok = [True]
        upload_ok = [False]
        ns = _load_funcs(
            (
                "_sanitize_hf_error",
                "_record_hf_upload_failure",
                "_bg_hf_upload_and_status",
            ),
            {
                "global_step": 5960,
                "_HF_UPLOAD_STATE": state,
                "_mem_guard": lambda *_a: mem_ok[0],
                "_avail_mem_gb": lambda: 1.2,
                "upload_to_huggingface": lambda retries=3, intermediate=False: upload_ok[0],
                "update_and_save_status": lambda push_hf=True: status_calls.append(push_hf),
            },
        )
        bg = ns["_bg_hf_upload_and_status"]

        # Failed periodic sync: saves local status only (no redundant HF status commit spam)
        bg(intermediate=True)
        self.assertEqual(status_calls, [False])

        # Failed round-end sync: still pushes round-end status to HF
        bg(intermediate=False)
        self.assertEqual(status_calls, [False, True])

        # Successful periodic sync: pushes updated hfRevision to HF immediately
        upload_ok[0] = True
        bg(intermediate=True)
        self.assertEqual(status_calls, [False, True, True])

        # Memory guard skip records diagnostic error cleanly
        mem_ok[0] = False
        bg(intermediate=True)
        self.assertEqual(state["consecutive_failures"], 1)
        self.assertIn("memory guard skipped", state["last_error"])

    def test_disk_report_includes_mounts_hf_system_cache_and_hf_upload(self):
        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            ckpt = tpath / "checkpoints"
            delta = ckpt / "deltas"
            upl = tpath / "uploads"
            wtmp = tpath / "work_tmp"
            hf_sys = tpath / "sys_hf_cache"
            for d in (ckpt, delta, upl, wtmp, hf_sys):
                d.mkdir(parents=True, exist_ok=True)
            (hf_sys / "blob.bin").write_bytes(b"x" * 4096)

            state = {
                "consecutive_failures": 3,
                "last_error": "HfHubHTTPError: 403 Forbidden",
                "last_error_at": 1234.0,
                "last_ok_at": 1000.0,
                "last_attempt_at": 1234.0,
                "last_step": 5964,
            }
            ns = _load_funcs(
                (
                    "_hf_retry_backoff_s",
                    "_hf_upload_status",
                    "_mount_usage",
                    "_hf_system_cache_dir",
                    "_disk_report",
                ),
                {
                    "CHECKPOINT_DIR": ckpt,
                    "DELTA_TEMP_DIR": delta,
                    "UPLOAD_DIR": upl,
                    "WORK_TMP": wtmp,
                    "BASE_DIR": tpath,
                    "uploads_lock": threading.Lock(),
                    "_active_uploads": {},
                    "pool_lock": threading.Lock(),
                    "pools": {},
                    "ready_pools": [],
                    "HARDEN": {
                        "MAX_OPEN_UPLOADS": 0,
                        "MIN_FREE_DISK_UPLOAD_BYTES": 4 * 1024**3,
                        "MIN_FREE_DISK_TASK_BYTES": 10 * 1024**3,
                    },
                    "FL_CONFIG": {"MAX_CHECKPOINTS": 2},
                    "_HF_UPLOAD_STATE": state,
                    "_dir_size": lambda p: sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file()) if Path(p).exists() else 0,
                },
            )
            with mock.patch.dict(os.environ, {"HF_XET_CACHE": str(hf_sys)}, clear=False):
                rep = ns["_disk_report"]()

            self.assertIn("mounts", rep)
            for key in ("checkpoints", "tmp", "hf_system_cache", "root"):
                self.assertIn(key, rep["mounts"])
                self.assertGreater(rep["mounts"][key]["totalGB"], 0.0)
            self.assertIn("hfSystemCacheGB", rep)
            self.assertEqual(rep["hfUpload"]["consecutiveFailures"], 3)
            self.assertEqual(rep["hfUpload"]["lastError"], "HfHubHTTPError: 403 Forbidden")

    def test_upload_to_huggingface_records_exception_and_silent_false_and_exposes_via_push_hf(self):
        try:
            import torch
            from crowdgpt_server import server as srv
        except ImportError as exc:
            self.skipTest(f"needs torch and server: {exc}")

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            events = []
            saved_state = dict(srv._HF_UPLOAD_STATE)
            try:
                srv._HF_UPLOAD_STATE.update({
                    "consecutive_failures": 0,
                    "last_error": None,
                    "last_error_at": None,
                    "last_ok_at": None,
                    "last_attempt_at": None,
                    "last_step": None,
                })
                with contextlib.ExitStack() as stack:
                    fake_diff = SimpleNamespace(
                        mode="off",
                        prepare=lambda *_a, **_kw: None,
                        remember=lambda *_a, **_kw: None,
                    )
                    for attr, val in (
                        ("HF_ENABLED", True),
                        ("HF_TOKEN", "hf_SecretTokenForUnitTest12345"),
                        ("HF_REPO_ID", "test/repo"),
                        ("CHECKPOINT_DIR", tpath),
                        ("DATA_DIR", tpath),
                        ("MODEL_SIZE", 8),
                        ("ENG_PARAMS", 4),
                        ("global_weights", torch.zeros(8)),
                        ("global_engram_weights", torch.zeros(4)),
                        ("global_step", 5970),
                        ("HF_FP32_UPLOAD_HOURS", -1.0),
                        ("WEIGHT_EMA_UPLOAD_HOURS", -1.0),
                        ("_HF_DIFF", fake_diff),
                        ("HfApi", lambda **_kw: object()),
                        ("_save_flat_safetensors_torch", lambda *_a: None),
                        ("_drop_page_cache", lambda *_a, **_kw: None),
                        ("_free_disk_bytes", lambda: 10**12),
                        ("_avail_mem_gb", lambda: 16.0),
                        ("_admin_ok", lambda *_a: True),
                        ("update_and_save_status", lambda push_hf=True: None),
                        ("PUB", SimpleNamespace(event=lambda *a, **k: events.append((a, k)))),
                    ):
                        stack.enter_context(mock.patch.object(srv, attr, val))
                    stack.enter_context(mock.patch.object(srv.time, "sleep", lambda *_a: None))

                    # 1. Exception containing HF_TOKEN is sanitized, recorded, and returned by force_hf_push
                    def _boom(*_a, **_kw):
                        raise RuntimeError("403 Forbidden with hf_SecretTokenForUnitTest12345 from 203.0.113.9")

                    with mock.patch.object(srv.checkpoint_diff, "publish", _boom):
                        res = srv.force_hf_push(secret="ok")
                    self.assertEqual(res["status"], "failed")
                    self.assertEqual(res["step"], 5970)
                    self.assertEqual(res["hfUpload"]["consecutiveFailures"], 1)
                    self.assertIn("403 Forbidden", res["hfUpload"]["lastError"])
                    self.assertNotIn("hf_SecretTokenForUnitTest12345", res["hfUpload"]["lastError"])
                    self.assertNotIn("203.0.113.9", res["hfUpload"]["lastError"])
                    self.assertEqual(events[-1][0][0], "hf_upload_failed")
                    self.assertNotIn("hf_SecretTokenForUnitTest12345", events[-1][1]["error"])

                    # 1b. Public /fl/round_status exposes hfUpload without leaking token or IP
                    from starlette.requests import Request
                    req = Request({
                        "type": "http", "method": "GET", "path": "/fl/round_status",
                        "headers": [], "query_string": b"", "client": ("198.51.100.1", 40000),
                        "server": ("testserver", 80), "scheme": "http",
                    })
                    rs = srv.get_round_status(req)
                    self.assertEqual(rs["hfUpload"]["consecutiveFailures"], 1)
                    self.assertIn("403 Forbidden", rs["hfUpload"]["lastError"])
                    self.assertNotIn("hf_SecretTokenForUnitTest12345", rs["hfUpload"]["lastError"])
                    self.assertNotIn("203.0.113.9", rs["hfUpload"]["lastError"])

                    # 2. Silent failure (_set_hf_revision returns False) also records an explicit reason
                    with mock.patch.object(srv.checkpoint_diff, "publish", lambda *_a, **_kw: SimpleNamespace(oid="deadbeef1234")), \
                         mock.patch.object(srv, "_set_hf_revision", lambda *_a, **_kw: False):
                        self.assertFalse(srv.upload_to_huggingface(retries=1, intermediate=True))
                    self.assertEqual(srv._HF_UPLOAD_STATE["consecutive_failures"], 2)
                    self.assertIn("HF file verification failed", srv._HF_UPLOAD_STATE["last_error"])

                    # 3. Successful upload clears error and resets consecutive_failures
                    with mock.patch.object(srv.checkpoint_diff, "publish", lambda *_a, **_kw: SimpleNamespace(oid="abcdef123456")), \
                         mock.patch.object(srv, "_set_hf_revision", lambda *_a, **_kw: True):
                        self.assertTrue(srv.upload_to_huggingface(retries=1, intermediate=True))
                    self.assertEqual(srv._HF_UPLOAD_STATE["consecutive_failures"], 0)
                    self.assertIsNone(srv._HF_UPLOAD_STATE["last_error"])
            finally:
                srv._HF_UPLOAD_STATE.clear()
                srv._HF_UPLOAD_STATE.update(saved_state)


if __name__ == "__main__":
    unittest.main()
