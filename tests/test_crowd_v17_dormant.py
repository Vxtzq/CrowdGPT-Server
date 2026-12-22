"""Unit tests for dormant Crowd-v1.7 server support behind CROWDGPT_MODEL_VERSION."""

import ast
import io
import json
import logging
import math
import os
import struct
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

SERVER = Path(__file__).resolve().parents[1] / "server.py"
SOURCE = SERVER.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def _load(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            node.decorator_list = []
            body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER), "exec"), ns)
    return ns


def _extract_model_presets():
    for node in TREE.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "MODEL_PRESETS":
                    ns = {"os": os}
                    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SERVER), "exec"), ns)
                    return ns["MODEL_PRESETS"]
    raise AssertionError("MODEL_PRESETS not found in server.py")


class _FakeResponse:
    def __init__(self, content=b"", status_code=200, media_type="application/json", headers=None):
        self.body = content
        self.status_code = status_code
        self.media_type = media_type
        self.headers = headers or {}


class _FakeRequest:
    def __init__(self, headers=None):
        self.headers = headers or {}


class CrowdV17ConfigAndInitTests(unittest.TestCase):
    def setUp(self):
        self.presets = _extract_model_presets()
        self.ns = {
            "os": os, "math": math, "torch": torch, "Optional": Optional,
            "INIT_MODE": "ln_identity",
            "MODEL_CONFIG": dict(self.presets["v1.6"]),
        }
        _load((
            "_normalize_model_version", "_is_v17_config", "_v17_effective_layers",
            "_v17_param_layout", "calculate_model_size", "flat_ln_slices",
            "flat_residual_out_slices", "flat_extra_scaled_slices",
            "residual_init_gain", "expected_init_norm", "flat_norm", "build_init_weights",
        ), self.ns)

    def test_normalize_model_version(self):
        norm = self.ns["_normalize_model_version"]
        self.assertEqual(norm(None), "v1.7")
        self.assertEqual(norm(""), "v1.7")
        self.assertEqual(norm("  "), "v1.7")
        self.assertEqual(norm("1.6"), "v1.6")
        self.assertEqual(norm("V1.6"), "v1.6")
        self.assertEqual(norm("1.7"), "v1.7")
        self.assertEqual(norm("v1.7"), "v1.7")
        with self.assertRaises(ValueError):
            norm("v1.8")

    def test_missing_model_flag_selects_v17_repos_and_explicit_v16_still_works(self):
        names = {"_DG_MODEL_VERSION", "_DG_IS_V17", "MODEL_VERSION", "HF_REPO_ID", "DATASET_REPO_ID"}
        assignments = [n for n in TREE.body if isinstance(n, ast.Assign)
                       and isinstance(n.targets[0], ast.Name) and n.targets[0].id in names]
        code = compile(ast.Module(body=assignments, type_ignores=[]), str(SERVER), "exec")
        for flag in (None, "", "  ", "v1.7", "v1.6"):
            env = {} if flag is None else {"CROWDGPT_MODEL_VERSION": flag}
            fake_os = SimpleNamespace(getenv=env.get)
            ns = {"os": fake_os, "_dg_os": fake_os, "_normalize_model_version": self.ns["_normalize_model_version"]}
            exec(code, ns)
            legacy = flag == "v1.6"
            self.assertEqual(ns["MODEL_VERSION"], "v1.6" if legacy else "v1.7")
            self.assertEqual(ns["_DG_IS_V17"], not legacy)
            self.assertEqual(ns["HF_REPO_ID"], "Vxtzq/Crowd-v1.6" if legacy else "CrowdGPT/Crowd-v1.7")
            self.assertEqual(ns["DATASET_REPO_ID"], "Vxtzq/CrowdGPT" if legacy else "CrowdGPT/CrowdGPT-v2-600B")

    def test_v16_preset_untouched(self):
        v16 = self.presets["v1.6"]
        self.assertEqual(v16["architecture"], "SotaGPT")
        self.assertEqual(v16["vocabSize"], 151669)
        self.assertEqual(v16["dim"], 1536)
        self.assertEqual(v16["nLayers"], 24)
        self.assertEqual(v16["mlpHidden"], 2560)
        self.assertEqual(v16["maxSeqLen"], 2048)
        self.assertEqual(self.ns["calculate_model_size"](v16), 657_787_392)
        self.assertAlmostEqual(self.ns["residual_init_gain"](v16), 1.0 / math.sqrt(48.0), places=12)

    def test_v17_preset_exact_spec_and_param_count(self):
        v17 = self.presets["v1.7"]
        self.assertEqual(v17["architecture"], "CrowdV17")
        self.assertEqual(v17["vocabSize"], 65536)
        self.assertEqual(v17["dim"], 1536)
        self.assertEqual((v17["numEntryLayers"], v17["numCoreLayers"], v17["numExitLayers"]), (6, 8, 6))
        self.assertEqual((v17["numLoops"], v17["maxLoops"], v17["effectiveLayers"]), (2, 3, 28))
        self.assertEqual(v17["mlpHidden"], 4352)
        self.assertEqual(v17["maxSeqLen"], 4096)
        self.assertEqual(v17["engramBuckets"], 683593)
        self.assertEqual(v17["engramDim"], 512)
        self.assertEqual(v17["engramLayer"], 2)
        self.assertAlmostEqual(v17["mtpWeight"], 0.2)
        self.assertAlmostEqual(v17["zLossWeight"], 1e-4)
        self.assertAlmostEqual(v17["embShared"], 0.1)

        layout = self.ns["_v17_param_layout"](v17)
        self.assertEqual(len(layout), 285)
        self.assertEqual(self.ns["calculate_model_size"](v17), 661_049_233)
        self.assertEqual(v17["engramBuckets"] * v17["engramDim"], 349_999_616)
        self.assertAlmostEqual(self.ns["residual_init_gain"](v17), 1.0 / math.sqrt(56.0), places=12)

    def test_v17_init_weights_exact_slices_and_g0_norm(self):
        # Scaled-down CrowdV17 config so full build_init_weights runs in milliseconds
        small_v17 = dict(self.presets["v1.7"])
        small_v17.update({
            "vocabSize": 2048, "dim": 128, "mlpHidden": 384,
            "nHeads": 4, "nKvHeads": 2, "headDim": 32,
            "numEntryLayers": 2, "numCoreLayers": 4, "numExitLayers": 2,
            "numLoops": 2, "maxLoops": 3, "effectiveLayers": 12,
            "engramBuckets": 1024, "engramDim": 64,
        })
        w = self.ns["build_init_weights"](small_v17, mode="ln_identity")
        self.assertEqual(w.numel(), self.ns["calculate_model_size"](small_v17))

        got_norm = self.ns["flat_norm"](w)
        exp_norm = self.ns["expected_init_norm"](small_v17, mode="ln_identity")
        self.assertLessEqual(abs(got_norm - exp_norm), 0.3,
                             f"G0 norm mismatch: got={got_norm:.3f} exp={exp_norm:.3f}")

        # Verify every constant slice has exact fill value
        const_fills = set()
        for off, n, fill in self.ns["flat_ln_slices"](small_v17):
            const_fills.add(fill)
            self.assertTrue(torch.equal(w[off:off + n], torch.full((n,), fill, dtype=torch.float32)))
        self.assertEqual(const_fills, {0.0, 0.5, 0.8, 1.0, 2.8, -1.6})

        # Verify engram.proj slice has std ~0.01 (not 0.02)
        eng_proj = self.ns["flat_extra_scaled_slices"](small_v17)
        self.assertEqual(len(eng_proj), 1)
        off, n, gain = eng_proj[0]
        self.assertEqual(gain, 0.5)
        self.assertLess(abs(float(w[off:off + n].std()) - 0.01), 0.002)

        # Verify flat mode expectation also matches
        w_flat = self.ns["build_init_weights"](small_v17, mode="flat")
        self.assertLessEqual(
            abs(self.ns["flat_norm"](w_flat) - self.ns["expected_init_norm"](small_v17, mode="flat")),
            0.3,
        )


class CrowdV17GateAndMatchmakingTests(unittest.TestCase):
    def _make_ns(self, model_version="v1.6"):
        log = logging.getLogger(f"test_v17_{model_version}")
        log.addHandler(logging.NullHandler())
        ns = {
            "json": json, "log": log, "Optional": Optional, "Dict": Dict,
            "Response": _FakeResponse,
            "Request": object,
            "MODEL_VERSION": model_version,
            "POOL_BF16": "arch",
            "client_hardware": {},
            "get_client_key": lambda req: "user:test",
        }
        _load((
            "_parse_client_model_versions", "_model_version_gate",
            "_gpu_arch_class", "_gpu_card_class",
            "_hw_signature", "_pools_compatible", "_pool_target_deltanet_kernel",
        ), ns)
        return ns

    def test_v16_gate_is_dormant_and_hw_sig_is_9_tuple(self):
        ns = self._make_ns("v1.6")
        self.assertIsNone(ns["_model_version_gate"](_FakeRequest({})))
        ns["client_hardware"]["user:a"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "gpu": "RTX 4090", "compute_cap": "sm_89", "engram": True,
            "compiled": True, "deltanet_kernel": "fla",
        }
        sig = ns["_hw_signature"]("user:a")
        self.assertEqual(len(sig), 9)
        self.assertIsNone(ns["_pool_target_deltanet_kernel"]({"clients": ["user:a"]}))

    def test_v17_gate_blocks_legacy_clients_with_426(self):
        ns = self._make_ns("v1.7")
        resp_missing = ns["_model_version_gate"](_FakeRequest({}))
        self.assertIsNotNone(resp_missing)
        self.assertEqual(resp_missing.status_code, 426)
        self.assertEqual(resp_missing.headers.get("X-Required-Model-Version"), "v1.7")
        self.assertEqual(json.loads(resp_missing.body)["reason"], "model_version_required")

        resp_v16_only = ns["_model_version_gate"](_FakeRequest({"X-Client-Model-Versions": "v1.6"}))
        self.assertIsNotNone(resp_v16_only)
        self.assertEqual(resp_v16_only.status_code, 426)

        self.assertIsNone(ns["_model_version_gate"](_FakeRequest({"X-Client-Model-Versions": "v1.6,v1.7"})))
        self.assertIsNone(ns["_model_version_gate"](_FakeRequest({"X-Client-Model-Versions": "1.7"})))

    def test_v17_deltanet_kernel_cohort_separation_and_fallback(self):
        ns = self._make_ns("v1.7")
        base = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "gpu": "RTX 4090", "compute_cap": "sm_89", "engram": True, "compiled": True,
        }
        ns["client_hardware"]["user:fla1"] = {**base, "deltanet_kernel": "fla"}
        ns["client_hardware"]["user:fla2"] = {**base, "deltanet_kernel": "fla"}
        ns["client_hardware"]["user:torch1"] = {**base, "deltanet_kernel": "torch"}

        sig_fla1 = ns["_hw_signature"]("user:fla1")
        sig_fla2 = ns["_hw_signature"]("user:fla2")
        sig_torch1 = ns["_hw_signature"]("user:torch1")
        self.assertEqual(len(sig_fla1), 10)
        self.assertEqual(sig_fla1[9], "fla")
        self.assertEqual(sig_torch1[9], "torch")

        # Strict matching keeps fla and torch in separate cohorts
        self.assertTrue(ns["_pools_compatible"](sig_fla1, sig_fla2, allow_fallback=False))
        self.assertFalse(ns["_pools_compatible"](sig_fla1, sig_torch1, allow_fallback=False))
        # Starvation fallback permits pairing and aligns both peers on deterministic 'torch'
        self.assertTrue(ns["_pools_compatible"](sig_fla1, sig_torch1, allow_fallback=True))

        self.assertEqual(ns["_pool_target_deltanet_kernel"]({"clients": ["user:fla1", "user:fla2"]}), "fla")
        self.assertEqual(ns["_pool_target_deltanet_kernel"]({"clients": ["user:fla1", "user:torch1"]}), "torch")
        self.assertEqual(ns["_pool_target_deltanet_kernel"]({"clients": ["user:torch1"]}), "torch")

    def test_v17_fp32_forces_torch_deltanet_even_when_all_clients_support_fla(self):
        ns = self._make_ns("v1.7")
        ns["CROSS_CHECK"] = {"TARGET_AUTOCAST": "any"}
        _load(("_compute_cap_for", "_pool_ccs", "_pool_archs", "_pool_cards", "_pool_target_autocast"), ns)
        ns["client_hardware"]["user:3090"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "gpu": "RTX 3090", "compute_cap": "sm_86", "engram": True, "compiled": True,
            "deltanet_kernel": "fla",
        }
        ns["client_hardware"]["user:4090"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "gpu": "RTX 4090", "compute_cap": "sm_89", "engram": True, "compiled": True,
            "deltanet_kernel": "fla",
        }
        ns["client_hardware"]["user:4090_b"] = dict(ns["client_hardware"]["user:4090"])

        # Mixed GPU compute capabilities (sm_86 + sm_89): autocast drops to fp32 -> MUST force 'torch'
        mixed_pool = {
            "clients": ["user:3090", "user:4090"],
            "hardware_sig": ns["_hw_signature"]("user:3090"),
        }
        self.assertEqual(ns["_pool_target_autocast"](mixed_pool), "fp32")
        self.assertEqual(ns["_pool_target_deltanet_kernel"](mixed_pool), "torch")
        self.assertEqual(ns["_pool_target_deltanet_kernel"](mixed_pool, "fp32"), "torch")

        # Homogeneous bf16 + fla peers stay on 'fla', unless explicitly forced to fp32
        homo_pool = {
            "clients": ["user:4090", "user:4090_b"],
            "hardware_sig": ns["_hw_signature"]("user:4090"),
        }
        self.assertEqual(ns["_pool_target_autocast"](homo_pool), "bf16")
        self.assertEqual(ns["_pool_target_deltanet_kernel"](homo_pool, "bf16"), "fla")
        self.assertEqual(ns["_pool_target_deltanet_kernel"](homo_pool, "fp32"), "torch")
        self.assertEqual(ns["_pool_target_deltanet_kernel"]({**homo_pool, "target_autocast": "fp32"}), "torch")


class CrowdV17Engram512PipelineTests(unittest.TestCase):
    def test_engram_q4_and_streaming_apply_at_dim_512(self):
        log = logging.getLogger("test_eng512")
        log.addHandler(logging.NullHandler())
        ns = {
            "os": os, "struct": struct, "math": math, "np": np, "torch": torch,
            "Optional": Optional, "Tuple": Tuple, "log": log,
            "ENGRAM_Q4_BLOCK": 128,
            "ENGRAM_Q4_LEVELS": 7,
            "_ENGRAM_IO_ROWS": 64,
            "_ENGRAM_BAND_BUCKETS": 128,
            "MODEL_SIZE": 16,
        }
        _load((
            "_engram_q4_row_bytes", "_encode_engram_q4_rows", "_decode_engram_q4_rows",
            "_read_engram_tail_header", "_accumulate_engram_band",
            "_merge_engram_tails_streaming", "_apply_engram_tails_streaming",
        ), ns)

        dim = 512
        num_buckets = 2048
        self.assertEqual(ns["_engram_q4_row_bytes"](dim), (dim // 2) + (dim // 128) * 2)  # 256 + 8 = 264 B

        torch.manual_seed(7)
        rows = torch.randn(32, dim, dtype=torch.float32) * 0.25
        encoded = ns["_encode_engram_q4_rows"](rows)
        self.assertEqual(len(encoded), 32 * 264)
        decoded = ns["_decode_engram_q4_rows"](encoded, 32, dim)
        self.assertEqual(tuple(decoded.shape), (32, dim))
        cos = float(torch.nn.functional.cosine_similarity(rows.reshape(-1), decoded.reshape(-1), dim=0))
        self.assertGreater(cos, 0.985)

        # Streaming apply into flat 512-dim engram table
        idx = np.array([5, 17, 1024, 2047], dtype=np.uint32)
        vals_bf16 = rows[:4].to(torch.bfloat16)
        with tempfile.NamedTemporaryFile(delete=False) as tf:
            tmp_path = tf.name
            # 16-param bf16 dummy base payload (32 bytes) followed by engram tail
            tf.write(b"\x00" * 32)
            tf.write(struct.pack("<I", len(idx)))
            tf.write(idx.tobytes())
            tf.write(vals_bf16.contiguous().view(torch.uint16).numpy().tobytes())
        try:
            target = torch.zeros(num_buckets * dim, dtype=torch.float32)
            df = SimpleNamespace(base_offset=0, base_bytes=32)
            updated = ns["_apply_engram_tails_streaming"](
                [(tmp_path, df, 1.0, 1.0)], dim, num_buckets, 8.0, 0.5, 0.2, target,
            )
            self.assertEqual(updated, 4)
            target_2d = target.view(num_buckets, dim)
            for k, b in enumerate(idx):
                expected = vals_bf16[k].float() * 0.5
                self.assertTrue(torch.allclose(target_2d[int(b)], expected, atol=1e-5))
            # Untouched row remains zero
            self.assertEqual(float(target_2d[0].abs().sum()), 0.0)
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


class CrowdV17StateIsolationAndGrowingDatasetTests(unittest.TestCase):
    def test_state_dir_isolates_v17_while_keeping_v16_unchanged(self):
        ns = {"Path": Path}
        _load(("_resolve_state_dir", "_resolve_orchestrator_db_path", "_resolve_object_dir"), ns)
        resolve_state = ns["_resolve_state_dir"]
        resolve_db = ns["_resolve_orchestrator_db_path"]
        resolve_obj = ns["_resolve_object_dir"]
        base = Path("/srv/crowdgpt")

        # Native deployment (no CROWDGPT_DATA_ROOT)
        s16_native = resolve_state(base, "v1.6", "", "")
        self.assertEqual(s16_native, base)
        self.assertEqual(resolve_db(s16_native, "v1.6", "", ""), base / "orchestrator_state.sqlite3")
        self.assertEqual(resolve_obj(s16_native / "data", "v1.6", "", ""), base / "data" / "objects")

        s17_native = resolve_state(base, "v1.7", "", "")
        self.assertEqual(s17_native, base / "runs" / "v1.7")
        self.assertEqual(resolve_db(s17_native, "v1.7", "", ""), base / "runs" / "v1.7" / "orchestrator_state.sqlite3")
        self.assertEqual(resolve_obj(s17_native / "data", "v1.7", "", ""), base / "runs" / "v1.7" / "data" / "objects")

        # Docker deployment (CROWDGPT_DATA_ROOT=/data mounted on crowdgpt-data volume)
        s16_docker = resolve_state(base, "v1.6", "", "/data")
        self.assertEqual(s16_docker, base)
        self.assertEqual(resolve_db(s16_docker, "v1.6", "", "/data"), Path("/data/orchestrator_state.sqlite3"))
        self.assertEqual(resolve_obj(s16_docker / "data", "v1.6", "", "/data"), Path("/data/objects"))

        s17_docker = resolve_state(base, "v1.7", "", "/data")
        self.assertEqual(s17_docker, Path("/data/runs/v1.7"))
        self.assertEqual(resolve_db(s17_docker, "v1.7", "", "/data"), Path("/data/runs/v1.7/orchestrator_state.sqlite3"))
        self.assertEqual(resolve_obj(s17_docker / "data", "v1.7", "", "/data"), Path("/data/runs/v1.7/data/objects"))

        # Explicit operator overrides always win
        self.assertEqual(resolve_state(base, "v1.7", "/custom/v17", "/data"), Path("/custom/v17"))
        self.assertEqual(resolve_db(s17_docker, "v1.7", "/custom/db.sqlite3", "/data"), Path("/custom/db.sqlite3"))
        self.assertEqual(resolve_obj(s17_docker / "data", "v1.7", "/custom/objs", "/data"), Path("/custom/objs"))

        # Verify Dockerfile uses CROWDGPT_DATA_ROOT instead of hardcoding v1.6 DB/object paths
        dockerfile = (SERVER.parent / "Dockerfile").read_text(encoding="utf-8")
        compose = (SERVER.parent / "docker-compose.yml").read_text(encoding="utf-8")
        self.assertIn("CROWDGPT_DATA_ROOT=/data", dockerfile)
        self.assertNotIn("CROWDGPT_ORCHESTRATOR_DB=/data/orchestrator_state.sqlite3", dockerfile)
        self.assertNotIn("CROWDGPT_OBJECT_DIR=/data/objects", dockerfile)
        self.assertIn("${CROWDGPT_MODEL_VERSION:-v1.7}", compose)

    def test_offline_v17_never_fabricates_fake_chunks_and_recovers_when_hf_returns(self):
        import random
        from datetime import datetime, timezone
        log = logging.getLogger("test_offline_v17")
        log.addHandler(logging.NullHandler())
        discovered = {"hf": None}
        ns = {
            "log": log, "random": random, "datetime": datetime, "timezone": timezone,
            "FL_CONFIG": {"SHUFFLE_CHUNKS": False},
            "DATASET_CONFIG": {"totalChunks": 0},
            "dataset_info": {"validChunkIndices": [], "totalChunks": 0, "initialized": False},
            "data_position": {
                "epoch": 0, "permutation": [], "permutationPos": 0,
                "consumed_through_pos": -1, "currentChunkIdx": 0,
            },
            "_discover_hf_chunk_indices": lambda: discovered["hf"],
            "_discover_local_chunk_indices": lambda: None,
            "save_dataset_state": lambda: None,
        }
        _load(("_reconcile_chunk_indices",), ns)

        # Offline startup with no cache & fallback=0: must NOT fabricate chunk indices or crash
        ns["_reconcile_chunk_indices"]()
        self.assertEqual(ns["dataset_info"]["validChunkIndices"], [])
        self.assertEqual(ns["dataset_info"]["totalChunks"], 0)
        self.assertFalse(ns["dataset_info"]["initialized"])

        # HF recovers with 12 live chunks -> initializes cleanly without restart
        discovered["hf"] = list(range(12))
        ns["_reconcile_chunk_indices"]()
        self.assertEqual(ns["dataset_info"]["validChunkIndices"], list(range(12)))
        self.assertEqual(ns["dataset_info"]["totalChunks"], 12)
        self.assertTrue(ns["dataset_info"]["initialized"])
        self.assertEqual(ns["data_position"]["currentChunkIdx"], 0)

    def test_growing_dataset_preserves_progress_and_splices_new_chunks(self):
        import random
        from datetime import datetime, timezone
        log = logging.getLogger("test_grow")
        log.addHandler(logging.NullHandler())
        discovered = {"hf": [0, 1, 2, 3, 4]}
        saved = []
        ns = {
            "log": log, "random": random, "datetime": datetime, "timezone": timezone,
            "FL_CONFIG": {"SHUFFLE_CHUNKS": False},
            "DATASET_CONFIG": {"totalChunks": 0},
            "dataset_info": {"validChunkIndices": [], "totalChunks": 0, "initialized": False},
            "data_position": {
                "epoch": 0, "permutation": [], "permutationPos": 0,
                "consumed_through_pos": -1, "currentChunkIdx": 0,
            },
            "_discover_hf_chunk_indices": lambda: discovered["hf"],
            "_discover_local_chunk_indices": lambda: None,
            "save_dataset_state": lambda: saved.append(True),
        }
        _load(("_reconcile_chunk_indices",), ns)

        # Initial discovery: 5 chunks, establish permutation at pos=2 (chunks 4, 2, 0 already read)
        ns["_reconcile_chunk_indices"]()
        self.assertEqual(ns["dataset_info"]["validChunkIndices"], [0, 1, 2, 3, 4])
        ns["data_position"]["permutation"] = [4, 2, 0, 1, 3]
        ns["data_position"]["permutationPos"] = 2
        ns["data_position"]["consumed_through_pos"] = 1
        ns["data_position"]["currentChunkIdx"] = 0

        # Dataset grows on HF: +3 new chunks (5, 6, 7)
        discovered["hf"] = [0, 1, 2, 3, 4, 5, 6, 7]
        ns["_reconcile_chunk_indices"]()
        self.assertEqual(ns["dataset_info"]["totalChunks"], 8)
        self.assertEqual(ns["data_position"]["permutationPos"], 2)
        self.assertEqual(ns["data_position"]["consumed_through_pos"], 1)
        self.assertEqual(ns["data_position"]["currentChunkIdx"], 0)
        # Prefix [4, 2, 0] preserved untouched; tail has [1, 3, 5, 6, 7]
        self.assertEqual(ns["data_position"]["permutation"][:3], [4, 2, 0])
        self.assertEqual(sorted(ns["data_position"]["permutation"][3:]), [1, 3, 5, 6, 7])

        # HF becomes temporarily unreachable -> preserves cached 8 indices instead of fabricating 389!
        discovered["hf"] = None
        ns["_reconcile_chunk_indices"]()
        self.assertEqual(ns["dataset_info"]["totalChunks"], 8)
        self.assertEqual(ns["data_position"]["permutationPos"], 2)
        self.assertEqual(ns["data_position"]["permutation"][:3], [4, 2, 0])

    def test_local_chunks_dir_is_version_scoped_so_v16_chunks_never_override_v17_cache(self):
        import random
        import re
        from datetime import datetime, timezone
        log = logging.getLogger("test_local_chunks_isolation")
        log.addHandler(logging.NullHandler())

        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp)
            v16_chunks = base_dir / "chunks"
            v16_chunks.mkdir(parents=True)
            for i in range(5):
                (v16_chunks / f"chunk_{i}.bin").write_bytes(b"\x00")
            v17_state = base_dir / "runs" / "v1.7"
            v17_state.mkdir(parents=True)

            # v1.6 (STATE_DIR == BASE_DIR) still discovers BASE_DIR/chunks
            ns_v16 = {"re": re, "Optional": Optional, "List": List, "BASE_DIR": base_dir, "STATE_DIR": base_dir}
            _load(("_discover_local_chunk_indices",), ns_v16)
            self.assertEqual(ns_v16["_discover_local_chunk_indices"](), [0, 1, 2, 3, 4])

            # v1.7 (STATE_DIR == BASE_DIR/runs/v1.7) ignores shared v1.6 BASE_DIR/chunks
            # and preserves its valid cached chunk list during an HF outage
            ns_v17 = {
                "re": re, "Optional": Optional, "List": List, "log": log,
                "random": random, "datetime": datetime, "timezone": timezone,
                "BASE_DIR": base_dir, "STATE_DIR": v17_state,
                "FL_CONFIG": {"SHUFFLE_CHUNKS": False},
                "DATASET_CONFIG": {"totalChunks": 0},
                "dataset_info": {
                    "validChunkIndices": list(range(20)), "totalChunks": 20, "initialized": True,
                },
                "data_position": {
                    "epoch": 0, "permutation": list(range(20)), "permutationPos": 3,
                    "consumed_through_pos": 2, "currentChunkIdx": 3,
                },
                "_discover_hf_chunk_indices": lambda: None,
                "save_dataset_state": lambda: None,
            }
            _load(("_discover_local_chunk_indices", "_reconcile_chunk_indices"), ns_v17)
            self.assertIsNone(ns_v17["_discover_local_chunk_indices"]())
            ns_v17["_reconcile_chunk_indices"]()
            self.assertEqual(ns_v17["dataset_info"]["validChunkIndices"], list(range(20)))
            self.assertEqual(ns_v17["dataset_info"]["totalChunks"], 20)
            self.assertEqual(ns_v17["data_position"]["permutationPos"], 3)

            # If operator explicitly places v1.7 chunks under STATE_DIR/chunks, they ARE discovered
            v17_chunks = v17_state / "chunks"
            v17_chunks.mkdir(parents=True)
            for i in (10, 11, 12):
                (v17_chunks / f"chunk_{i}.bin").write_bytes(b"\x00")
            self.assertEqual(ns_v17["_discover_local_chunk_indices"](), [10, 11, 12])

    def test_deltanet_kernel_persists_across_restart_and_legacy_db_migrates(self):
        import importlib.util
        import sqlite3
        import sys
        import threading
        import time
        import types

        def _load_orch_scheduling():
            try:
                from orchestrator.scheduling import SchedulingService
                from orchestrator.state import StateStore
                return StateStore, SchedulingService
            except ModuleNotFoundError:
                orch_dir = SERVER.parent / "orchestrator"
                pkg_name = "_orch_v17_test"
                if pkg_name not in sys.modules:
                    pkg = types.ModuleType(pkg_name)
                    pkg.__path__ = [str(orch_dir)]
                    sys.modules[pkg_name] = pkg
                loaded = {}
                for mod in ("domain", "state", "scheduling"):
                    full = f"{pkg_name}.{mod}"
                    if full in sys.modules:
                        loaded[mod] = sys.modules[full]
                        continue
                    spec = importlib.util.spec_from_file_location(full, orch_dir / f"{mod}.py")
                    module = importlib.util.module_from_spec(spec)
                    sys.modules[full] = module
                    spec.loader.exec_module(module)
                    loaded[mod] = module
                return loaded["state"].StateStore, loaded["scheduling"].SchedulingService

        StateStore, SchedulingService = _load_orch_scheduling()
        log = logging.getLogger("test_dn_persist")
        log.addHandler(logging.NullHandler())

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Verify legacy SQLite DB without target_deltanet_kernel migrates cleanly
            legacy_db = Path(tmp) / "legacy.db"
            conn = sqlite3.connect(str(legacy_db))
            conn.executescript(
                """
                CREATE TABLE pools (
                    pool_id TEXT PRIMARY KEY, round INTEGER NOT NULL, status TEXT NOT NULL,
                    hardware_sig TEXT NOT NULL DEFAULT '[]', created_at REAL NOT NULL,
                    last_activity REAL NOT NULL, activated_at REAL, chunk_idx INTEGER,
                    task_id TEXT, target_seed INTEGER, target_autocast TEXT,
                    target_optimizer TEXT, target_steps INTEGER, power INTEGER NOT NULL DEFAULT 0,
                    updated_at REAL NOT NULL
                );
                """
            )
            conn.commit()
            conn.close()
            migrated = StateStore(legacy_db)
            try:
                cols = {r["name"] for r in migrated.query("PRAGMA table_info(pools)")}
                self.assertIn("target_deltanet_kernel", cols)
            finally:
                migrated.close()

            # 2. Verify full persist -> restart (empty client_hardware) -> restore preserves 'fla'
            db_path = Path(tmp) / "orch.db"
            store = StateStore(db_path)
            try:
                sched = SchedulingService(store)
                sig10 = ("CUDA", 2, "bf16", "adamw8bit", "ada", "4090", True, True, "v1.7", "fla")
                sched.save_round(7, state="open", global_step=10, started_at=time.time(),
                                 duration_hours=6.0, last_aggregation_at=time.time(),
                                 force_end_at=None, participating={})
                sched.create_pool("p_fla", 7, "user:a", sig10)
                sched.join_pool("p_fla", "user:b", 1)

                orch_stub = SimpleNamespace(
                    scheduling=sched,
                    admission=SimpleNamespace(load_all=lambda r: {}),
                    submission=SimpleNamespace(load_submissions=lambda round_no: []),
                )
                persist_ns = {"ORCH": orch_stub, "log": log}
                _load(("_persist_pool_activated",), persist_ns)
                persist_ns["_persist_pool_activated"]({
                    "pool_id": "p_fla", "status": "training", "chunk_idx": 4,
                    "task_id": "round_7_p_fla", "target_seed": 42,
                    "target_autocast": "bf16", "target_optimizer": "adamw8bit",
                    "target_steps": 500, "target_lr": 1e-4, "target_warmup_steps": 0,
                    "target_deltanet_kernel": "fla", "base_step": 10,
                })

                # Simulate fresh server process after restart: client_hardware is EMPTY
                restore_ns = {
                    "os": os, "time": time, "log": log, "Optional": Optional,
                    "ORCH": orch_stub, "MODEL_VERSION": "v1.7",
                    "global_step": 10, "LEGACY_CLIENT_LR": 1e-4,
                    "CROSS_CHECK": {
                        "TARGET_LOCAL_STEPS": 500, "TARGET_BATCH_SIZE": 2,
                        "TARGET_ACCUM_STEPS": 8, "TARGET_AUTOCAST": "bf16",
                        "TARGET_OPTIMIZER": "adamw8bit",
                    },
                    "pool_lock": threading.RLock(), "shard_lock": threading.RLock(),
                    "pools": {}, "client_pool_map": {}, "ready_pools": [],
                    "active_clients": {}, "client_hardware": {}, "task_tickets": {},
                    "db": {"tasks": {}}, "round_state": {},
                }
                _load(("_restore_orchestrator_state", "_pool_target_deltanet_kernel"), restore_ns)
                self.assertTrue(restore_ns["_restore_orchestrator_state"]())

                p = restore_ns["pools"]["p_fla"]
                self.assertEqual(p["target_deltanet_kernel"], "fla")
                self.assertEqual(restore_ns["db"]["tasks"]["round_7_p_fla"]["targetDeltaNetKernel"], "fla")

                # Even for a restored forming pool before member 1 re-polls, hardware_sig[9] keeps 'fla'
                forming_pool = {"clients": ["user:a", "user:b"], "hardware_sig": sig10}
                restore_ns["client_hardware"]["user:b"] = {"deltanet_kernel": "fla"}
                self.assertEqual(restore_ns["_pool_target_deltanet_kernel"](forming_pool, "bf16"), "fla")
                self.assertEqual(restore_ns["_pool_target_deltanet_kernel"](forming_pool, "fp32"), "torch")
            finally:
                store.close()

    def test_dataset_refresh_loop_is_v17_only_and_fetches_outside_shard_lock(self):
        log = logging.getLogger("test_refresh_lock")
        log.addHandler(logging.NullHandler())

        class _TrackingLock:
            def __init__(self):
                self.held = False
                self.enter_count = 0
            def __enter__(self):
                self.held = True
                self.enter_count += 1
            def __exit__(self, *a):
                self.held = False

        # 1. v1.6 must return immediately without sleeping or hitting HF
        slept_v16 = []
        hf_calls_v16 = []
        ns16 = {
            "MODEL_VERSION": "v1.6", "DATASET_REFRESH_INTERVAL_S": 60,
            "time": SimpleNamespace(sleep=lambda s: slept_v16.append(s)),
            "shard_lock": _TrackingLock(), "log": log,
            "_discover_hf_chunk_indices": lambda: hf_calls_v16.append(True),
            "_discover_local_chunk_indices": lambda: None,
            "_reconcile_chunk_indices": lambda **kw: None,
        }
        _load(("dataset_refresh_loop",), ns16)
        ns16["dataset_refresh_loop"]()
        self.assertEqual(slept_v16, [])
        self.assertEqual(hf_calls_v16, [])

        # 2. v1.7 must fetch HF & local indices OUTSIDE shard_lock, then acquire lock to reconcile
        lock = _TrackingLock()
        events = []

        class _StopLoop(BaseException):
            pass

        ticks = {"n": 0}
        def _fake_sleep(s):
            ticks["n"] += 1
            if ticks["n"] > 1:
                raise _StopLoop()

        def _fake_hf():
            events.append(("hf", lock.held))
            return [0, 1, 2]

        def _fake_local():
            events.append(("local", lock.held))
            return None

        def _fake_reconcile(hf_indices=None, local_indices=None, *, pre_fetched=False):
            events.append(("reconcile", lock.held, hf_indices, local_indices, pre_fetched))

        ns17 = {
            "MODEL_VERSION": "v1.7", "DATASET_REFRESH_INTERVAL_S": 60,
            "time": SimpleNamespace(sleep=_fake_sleep),
            "shard_lock": lock, "log": log,
            "_discover_hf_chunk_indices": _fake_hf,
            "_discover_local_chunk_indices": _fake_local,
            "_reconcile_chunk_indices": _fake_reconcile,
        }
        _load(("dataset_refresh_loop",), ns17)
        with self.assertRaises(_StopLoop):
            ns17["dataset_refresh_loop"]()
        self.assertEqual(events, [
            ("hf", False),
            ("local", False),
            ("reconcile", True, [0, 1, 2], None, True),
        ])
        self.assertFalse(lock.held)
        self.assertEqual(lock.enter_count, 1)

    def test_v17_batch_size_headers_override_v16_sizing_only_on_v17(self):
        ns = {"Tuple": Tuple}
        _load(("_parse_client_batch_sizes",), ns)
        parse_bs = ns["_parse_client_batch_sizes"]

        hdrs = {
            "X-Client-Batch-Size": "4",
            "X-Client-Batch-Size-Declared": "4",
            "X-Client-Batch-Size-V17": "2",
            "X-Client-Batch-Size-Declared-V17": "2",
        }
        self.assertEqual(parse_bs(hdrs, "v1.6"), (4, 4))
        self.assertEqual(parse_bs(hdrs, "v1.7"), (2, 2))
        # Falls back to standard headers if v1.7 headers are absent
        self.assertEqual(parse_bs({"X-Client-Batch-Size": "2", "X-Client-Batch-Size-Declared": "2"}, "v1.7"), (2, 2))

    def test_cold_start_and_offline_retry_discover_outside_both_locks(self):
        log = logging.getLogger("test_cold_start_lock")
        log.addHandler(logging.NullHandler())

        class _TrackingLock:
            def __init__(self):
                self.held = False
            def __enter__(self):
                self.held = True
            def __exit__(self, *a):
                self.held = False

        lock, pool_lock = _TrackingLock(), _TrackingLock()
        hf_results = iter([None, [0, 1]])
        events = []
        dataset_info = {"initialized": False, "totalChunks": 0, "validChunkIndices": [], "lastChecked": None}
        data_position = {"currentChunkIdx": 0, "epoch": 0, "permutation": [], "permutationPos": 0, "consumed_through_pos": -1}

        def _fake_hf():
            events.append(("hf", lock.held, pool_lock.held))
            return next(hf_results)

        def _fake_local():
            events.append(("local", lock.held, pool_lock.held))
            return None

        ns = {
            "time": time, "log": log, "random": __import__("random"),
            "datetime": __import__("datetime").datetime,
            "timezone": __import__("datetime").timezone,
            "Optional": Optional, "Tuple": Tuple, "List": List, "Dict": Dict,
            "shard_lock": lock,
            "dataset_info": dataset_info,
            "data_position": data_position,
            "DATASET_CONFIG": {"totalChunks": 0},
            "FL_CONFIG": {"SHUFFLE_CHUNKS": False},
            "MODEL_VERSION": "v1.7",
            "POOL_BF16": "strict",
            "MODEL_CONFIG": {"maxSeqLen": 4096},
            "CROSS_CHECK": {"TARGET_LOCAL_STEPS": 100, "TARGET_BATCH_SIZE": 2, "TARGET_ACCUM_STEPS": 8},
            "MATCHMAKING": {"POOL_COMPLETE_S": 3600},
            "round_state": {"current_round": 1},
            "client_hardware": {"u1": {"vram_gb": 24.0, "bs": 2, "deltanet_kernel": "fla"}},
            "db": {"tasks": {}},
            "current_data_shard": {},
            "PUB": SimpleNamespace(event=lambda *a, **kw: None),
            "_discover_hf_chunk_indices": _fake_hf,
            "_discover_local_chunk_indices": _fake_local,
            "save_dataset_state": lambda: None,
            "_ensure_permutation": lambda: data_position.update({"permutation": [0, 1], "currentChunkIdx": 0}),
            "_advance_chunk_pointer": lambda: None,
            "_cohort_seed": lambda pid: 42,
            "_pool_target_autocast": lambda pool: "bf16",
            "_pool_target_optimizer": lambda pool: "adamw8bit",
            "_pool_target_warmup_steps": lambda pool: 0,
            "_pool_target_lr": lambda pool: 3e-4,
            "_pool_target_deltanet_kernel": lambda pool, ac=None: "fla",
            "_throughput_step_cap": lambda pid, clients, steps, precision=None: (steps, 4000.0, False, ""),
            "_round_step_cap": lambda pid, clients, steps, precision=None: (steps, ""),
            "_round_time_left_s": lambda: 3600.0,
            "_persist_pool_activated": lambda pool: None,
            "_WAITERS": {"u1": {"since": 1}},
        }
        _load(("_reconcile_chunk_indices", "_ensure_dataset_initialized", "_clear_waiting", "_activate_pool"), ns)
        pool = {"pool_id": "p_cold", "clients": ["u1"], "status": "forming", "deltas": {}}
        # A failed preflight must not cause another lookup during activation,
        # even when the cleanup loop tries to activate an existing pool.
        self.assertFalse(ns["_ensure_dataset_initialized"]())
        with pool_lock:
            self.assertFalse(ns["_activate_pool"](pool))
        self.assertEqual(pool["status"], "forming")
        self.assertIn("u1", ns["_WAITERS"])
        self.assertEqual(ns["db"]["tasks"], {})
        self.assertTrue(ns["_ensure_dataset_initialized"]())
        with pool_lock:
            self.assertTrue(ns["_activate_pool"](pool))
        self.assertNotIn("u1", ns["_WAITERS"])
        self.assertTrue(dataset_info["initialized"])
        self.assertEqual(pool["status"], "training")
        self.assertEqual(events, [("hf", False, False), ("local", False, False)] * 2)
        self.assertFalse(lock.held)

    def test_torch_poll_recovers_lost_fla_release_only_for_unsubmitted_work(self):
        import threading
        pool = dict(pool_id="p", task_id="t", round=1, status="training",
                    target_autocast="bf16", target_deltanet_kernel="fla",
                    clients=["a", "b"], deltas={"b": "delivered"})
        completed = []
        ns = dict(time=time, log=logging.getLogger(__name__), Optional=Optional, Tuple=Tuple,
                  MODEL_VERSION="v1.7", ORCH=None, pool_lock=threading.RLock(),
                  client_pool_map={"a": "p", "b": "p"}, pools={"p": pool},
                  round_state={"current_round": 1}, db={"tasks": {"t": {"poolId": "p", "round": 1}}},
                  _after_member_left=lambda *a: True, _spawn_pool_completion=completed.append)
        _load(("_release_task", "_reconcile_training_assignment"), ns)
        active = ns["_reconcile_training_assignment"]
        self.assertTrue(active("a", "fla"))
        self.assertTrue(active("a", ""))
        self.assertTrue(active("b", "torch"))
        ns["MODEL_VERSION"] = "v1.6"
        self.assertTrue(active("a", "torch"))
        ns["MODEL_VERSION"] = "v1.7"
        pool["target_autocast"] = "fp32"  # already served as torch
        self.assertTrue(active("a", "torch"))
        pool["target_autocast"] = "bf16"
        self.assertFalse(active("a", "torch"))
        self.assertFalse(active("a", "torch"))
        self.assertEqual(ns["client_pool_map"], {"b": "p"})
        self.assertEqual(pool["clients"], ["b"])
        self.assertEqual(pool["deltas"], {"b": "delivered"})
        self.assertEqual(completed, [pool])

    def test_v17_fla_release_allows_rejoin_as_torch_without_removing_peer(self):
        import threading
        log = logging.getLogger("test_fla_release")
        log.addHandler(logging.NullHandler())

        pools = {
            "p_fla": {
                "pool_id": "p_fla",
                "clients": ["user:a", "user:b"],
                "hardware_sig": ("ROCM", 32, "bf16", "adamw8bit", "rdna4", "r9700", "gfx1201", True, False, "fla"),
                "status": "training",
                "round": 1,
                "task_id": "round_1_p_fla",
                "activated_at": time.time(),
                "target_autocast": "bf16",
                "target_optimizer": "adamw8bit",
                "target_deltanet_kernel": "fla",
                "target_steps": 64,
                "base_step": 10,
                "deltas": {},
                "rescue": {"open": True, "deadline": time.time() + 1800},
            }
        }
        client_pool_map = {"user:a": "p_fla", "user:b": "p_fla"}
        client_hardware = {
            "user:a": {"backend": "ROCM", "autocast": "bf16", "optim": "adamw8bit",
                       "optim_can_fp32": True, "optim_can_8bit": True,
                       "gpu": "Radeon AI PRO R9700", "compute_cap": "gfx1201",
                       "vram_gb": 32.0, "bs": 2, "deltanet_kernel": "torch", "engram": True, "compiled": False},
            "user:b": {"backend": "ROCM", "autocast": "bf16", "optim": "adamw8bit",
                       "optim_can_fp32": True, "optim_can_8bit": True,
                       "gpu": "Radeon AI PRO R9700", "compute_cap": "gfx1201",
                       "vram_gb": 32.0, "bs": 2, "deltanet_kernel": "fla", "engram": True, "compiled": False},
            "user:c": {"backend": "ROCM", "autocast": "bf16", "optim": "adamw8bit",
                       "optim_can_fp32": True, "optim_can_8bit": True,
                       "gpu": "Radeon AI PRO R9700", "compute_cap": "gfx1201",
                       "vram_gb": 32.0, "bs": 2, "deltanet_kernel": "torch", "engram": True, "compiled": False},
        }
        ns = {
            "time": time, "log": log,
            "Optional": Optional, "Tuple": Tuple, "List": List, "Dict": Dict,
            "MODEL_VERSION": "v1.7",
            "POOL_BF16": "strict",
            "MODEL_CONFIG": {"maxSeqLen": 4096},
            "CROSS_CHECK": {"TARGET_BATCH_SIZE": 2},
            "MATCHMAKING": {"RESCUE_DL_MARGIN_S": 300},
            "_round_time_left_s": lambda: 7200, "ROUND_END_MARGIN_S": 300,
            "CROWDGPT_MAX_STALE_STEPS": 10,
            "LEGACY_CLIENT_LR": 1e-4,
            "global_step": 10,
            "pool_lock": threading.RLock(),
            "pools": pools,
            "client_pool_map": client_pool_map,
            "client_hardware": client_hardware,
            "round_state": {"current_round": 1},
            "db": {"tasks": {"round_1_p_fla": {"poolId": "p_fla", "round": 1}}},
            "ORCH": None,
            "_note_pool_end": lambda *a, **kw: None,
            "_persist_pool_removed": lambda *a, **kw: None,
            "_after_member_left": lambda pool, why, now: False,
            "_client_opt_caps": lambda ck: (True, True),
            "_norm_opt": lambda s: s,
            "_pool_contains_same_actor": lambda pool, ck: False,
            "_measured_tok_s": lambda hw, ac=None: 4000.0,
        }
        _load(("_pools_compatible", "_release_task", "_rescue_seat_fits"), ns)

        # 1. user:a releases the incompatible fla task after CohortKernelAbort
        status, to_complete = ns["_release_task"]("round_1_p_fla", "user:a", time.time())
        self.assertEqual(status, "released")
        self.assertIsNone(to_complete)
        # user:a is detached; peer user:b stays intact in p_fla
        self.assertNotIn("user:a", client_pool_map)
        self.assertEqual(client_pool_map.get("user:b"), "p_fla")
        self.assertEqual(pools["p_fla"]["clients"], ["user:b"])
        self.assertIn("user:a", pools["p_fla"]["left"])

        # 2. Neither user:a (left) nor another torch peer (user:c) may rescue-rejoin the fla pool
        torch_sig = ("ROCM", 32, "bf16", "adamw8bit", "rdna4", "r9700", "gfx1201", True, False, "torch")
        self.assertFalse(ns["_rescue_seat_fits"](pools["p_fla"], "user:a", torch_sig, time.time()))
        self.assertFalse(ns["_rescue_seat_fits"](pools["p_fla"], "user:c", torch_sig, time.time()))
        # A fla peer (user:d) CAN rescue it
        client_hardware["user:d"] = dict(client_hardware["user:b"])
        fla_sig = ("ROCM", 32, "bf16", "adamw8bit", "rdna4", "r9700", "gfx1201", True, False, "fla")
        self.assertTrue(ns["_rescue_seat_fits"](pools["p_fla"], "user:d", fla_sig, time.time()))


if __name__ == "__main__":
    unittest.main()
