"""Regression tests for Crowd-v1.7 parameter layout, embShared projection gate, and X-Pool-Size."""
from __future__ import annotations

import ast
import json
import logging
import threading
import time
import unittest
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from server_source import SERVER_PY
SOURCE = SERVER_PY.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=str(SERVER_PY))


def _load_funcs(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            cloned = ast.copy_location(node, node)
            cloned.decorator_list = []
            body.append(cloned)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


def _base_v17_cfg(**overrides):
    cfg = {
        "architecture": "CrowdV17",
        "vocabSize": 65536,
        "dim": 1536,
        "mlpHidden": 4352,
        "headDim": 96,
        "nHeads": 16,
        "nKvHeads": 4,
        "numEntryLayers": 6,
        "numCoreLayers": 8,
        "numExitLayers": 6,
        "maxLoops": 3,
        "useLoopFilm": True,
        "useValueResidual": True,
        "qkNorm": True,
        "useDeltanet": True,
        "deltanetFullEvery": 4,
        "engramBuckets": 683593,
        "engramDim": 512,
        "mtpWeight": 0.2,
        "weightTying": True,
    }
    cfg.update(overrides)
    return cfg


class V17ParamLayoutContractTests(unittest.TestCase):
    def setUp(self):
        self.ns = _load_funcs(("_v17_param_layout",), {})
        self.layout = self.ns["_v17_param_layout"]

    def test_default_v17_layout_keeps_exact_285_tensors_and_661m_params(self):
        entries = self.layout(_base_v17_cfg())
        self.assertEqual(len(entries), 285)
        total = entries[-1][0] + entries[-1][1]
        self.assertEqual(total, 661_049_233)

    def test_untied_lm_head_precedes_mtp_head_and_engram(self):
        tied = self.layout(_base_v17_cfg(weightTying=True))
        untied = self.layout(_base_v17_cfg(weightTying=False))
        # Tied tail: norm.weight (d), 4 mtp_head tensors, 3 engram tensors => 7 tensors after norm.
        self.assertEqual(len(untied), len(tied) + 1)
        lm_idx = len(tied) - 7  # immediately after norm.weight, before mtp_head & engram
        self.assertEqual(untied[lm_idx][1], 65536 * 1536)
        self.assertEqual(untied[lm_idx][2], "rand")
        # Everything after lm_head matches the tied tail shapes/kinds, shifted by vocab*dim.
        shift = 65536 * 1536
        for (o0, n0, k0, v0), (o1, n1, k1, v1) in zip(tied[lm_idx:], untied[lm_idx + 1:]):
            self.assertEqual((o1 - o0, n1, k1, v1), (shift, n0, k0, v0))

    def test_zero_mtp_weight_omits_four_mtp_tensors(self):
        with_mtp = self.layout(_base_v17_cfg(mtpWeight=0.2))
        no_mtp = self.layout(_base_v17_cfg(mtpWeight=0.0))
        d = 1536
        mtp_params = d + d + d * (2 * d) + d
        self.assertEqual(len(no_mtp), len(with_mtp) - 4)
        total_with = with_mtp[-1][0] + with_mtp[-1][1]
        total_no = no_mtp[-1][0] + no_mtp[-1][1]
        self.assertEqual(total_with - total_no, mtp_params)


class ProjectionRequiredTests(unittest.TestCase):
    def _call(self, emb_shared, anchor="2020-01-01T00:00:00Z"):
        ns = _load_funcs(
            ("_projection_required",),
            {
                "datetime": datetime,
                "timezone": timezone,
                "_EMB_SHARED_AT": anchor,
                "MODEL_CONFIG": {"embShared": emb_shared},
            },
        )
        return ns["_projection_required"]()

    def test_disabled_when_emb_shared_is_one(self):
        self.assertFalse(self._call(1.0))
        self.assertFalse(self._call("1.0"))

    def test_enabled_after_anchor_when_emb_shared_below_one(self):
        self.assertTrue(self._call(0.1))

    def test_disabled_before_anchor(self):
        self.assertFalse(self._call(0.1, anchor="2099-01-01T00:00:00Z"))


class GetTaskPoolSizeAndLockTests(unittest.TestCase):
    def _make_get_task_ns(self, pool):
        class _Resp:
            def __init__(self, content=b"", media_type="", headers=None):
                self.content = content
                self.media_type = media_type
                self.headers = dict(headers or {})

        class _JsonResp(_Resp):
            def __init__(self, data, headers=None):
                super().__init__(json.dumps(data).encode(), "application/json", headers)
                self.data = data

        class _TrackLock:
            def __init__(self):
                self.held = False
                self.seen_held_in_build = []

            def __enter__(self):
                self.held = True
                return self

            def __exit__(self, *args):
                self.held = False

        plock = _TrackLock()
        log = logging.getLogger("test_get_task_headers")
        log.addHandler(logging.NullHandler())

        def _build_payload(p, ck):
            plock.seen_held_in_build.append(plock.held)
            return {"taskId": p["task_id"], "globalStep": 7}

        ns = {
            "json": json,
            "time": time,
            "log": log,
            "Request": object,
            "Response": _Resp,
            "JSONResponse": _JsonResp,
            "StreamingResponse": _Resp,
            "HTTPException": RuntimeError,
            "pool_lock": plock,
            "shard_lock": threading.RLock(),
            "MATCHMAKING": {"POOL_SIZE": 3},
            "ROUND_CONFIG": {"AGGREGATION_COOLDOWN_SEC": 0},
            "HARDEN": {"MIN_FREE_DISK_TASK_BYTES": 0},
            "ROUND_END_MIN_TRAIN_S": 0,
            "ROUND_END_MARGIN_S": 0,
            "HF_ENABLED": False,
            "BLOCK_COORDINATOR_WEIGHT_STREAMS": False,
            "global_step": 7,
            "round_state": {"current_round": 2, "last_aggregation_time": 0, "participating_clients": {}},
            "dataset_info": {"initialized": True},
            "active_clients": {},
            "client_hardware": {},
            "_TASK_FLOW": {"metadata_only": 0, "streams": 0},
            "_STREAM_STEP": {},
            "USE_SPK3": False,
            "spk3": SimpleNamespace(TAG="SPK3"),
            "_banned_reason": lambda _r: None,
            "_version_gate": lambda _r: None,
            "_delta_codec_gate": lambda _r: None,
            "_engram_codec_gate": lambda _r: None,
            "_model_version_gate": lambda _r: None,
            "get_client_ip": lambda _r: "127.0.0.1",
            "get_client_key": lambda _r: "user:u1",
            "_capture_client_key": lambda *_a: None,
            "_note_task_ask": lambda _ck: None,
            "_parse_client_batch_sizes": lambda _h, _mv: (2, 2),
            "_parse_nonneg_int_header": lambda _v: 0,
            "_parse_nonneg_float_header": lambda _v: 16.0,
            "_parse_tokens_per_sec": lambda _v: None,
            "_parse_bool_header": lambda _v: None,
            "_infer_compute_cap": lambda *_a: "",
            "_parse_client_engine": lambda _v: "pytorch",
            "_parse_client_model_versions": lambda _v: ["v1.7"],
            "_backend_forces_fp32": lambda _b: False,
            "_force_fp32_arch": lambda _g: False,
            "_gpu_arch_class": lambda _g: "ampere",
            "_gpu_card_class": lambda _g: "rtx",
            "_free_disk_bytes": lambda: 10**12,
            "_reconcile_training_assignment": lambda *_a: True,
            "_round_time_left_s": lambda: 3600.0,
            "_ensure_dataset_initialized": lambda: True,
            "_is_power_client": lambda _ck: False,
            "_custom_dataset_for_key": lambda _ck: None,
            "_matchmake": lambda _ck, **_kw: pool,
            "_note_task_issued": lambda *_a: None,
            "_issue_ticket": lambda *_a: None,
            "_ticket_info": lambda *_a: None,
            "_build_task_payload": _build_payload,
            "_persist_round_state": lambda: None,
            "_stream_task_weights": lambda *_a, **_kw: iter(()),
        }
        _load_funcs(("get_task",), ns)
        return ns, plock

    def test_forming_response_sends_x_pool_size_header(self):
        pool = {"pool_id": "p1", "status": "forming", "clients": ["user:u1"]}
        ns, _ = self._make_get_task_ns(pool)
        req = SimpleNamespace(headers={})
        resp = ns["get_task"](req, format="bf16", skip_weights=True)
        self.assertEqual(resp.headers.get("X-Status"), "wait")
        self.assertEqual(resp.headers.get("X-Pool-Fill"), "1")
        self.assertEqual(resp.headers.get("X-Pool-Size"), "3")

    def test_training_response_holds_pool_lock_and_sends_x_pool_size(self):
        pool = {"pool_id": "p2", "status": "training", "task_id": "t2",
                "clients": ["user:u1", "user:u2"], "base_step": 7}
        ns, plock = self._make_get_task_ns(pool)
        req = SimpleNamespace(headers={})
        resp = ns["get_task"](req, format="bf16", skip_weights=True)
        self.assertEqual(plock.seen_held_in_build, [True])
        self.assertEqual(resp.headers.get("X-Pool-Size"), "2")
        self.assertEqual(resp.headers.get("X-Pool-Id"), "p2")

    def test_evicted_client_returns_wait_instead_of_value_error(self):
        pool = {"pool_id": "p3", "status": "training", "task_id": "t3",
                "clients": ["user:u2"], "base_step": 7}
        ns, _ = self._make_get_task_ns(pool)
        req = SimpleNamespace(headers={})
        resp = ns["get_task"](req, format="bf16", skip_weights=True)
        self.assertEqual(resp.headers.get("X-Status"), "wait")


if __name__ == "__main__":
    unittest.main()
