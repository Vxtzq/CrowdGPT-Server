"""Contract tests for Crowd-v1.8 server preset, parameter layout, trunk-only MLA, and SVD init."""
from __future__ import annotations

import ast
import json
import logging
import math
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch

from server_source import SERVER_PY

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(ROOT / "tools") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools"))

from crowdgpt_server import checkpoint_diff, outer_step  # noqa: E402
import svd_init_v18  # noqa: E402

SOURCE = SERVER_PY.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=str(SERVER_PY))


def _load(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            cloned = ast.copy_location(node, node)
            cloned.decorator_list = []
            body.append(cloned)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER_PY), "exec"), ns)
    return ns


def _extract_model_presets():
    for node in TREE.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "MODEL_PRESETS":
                    ns = {"os": os}
                    exec(compile(ast.Module(body=[node], type_ignores=[]), str(SERVER_PY), "exec"), ns)
                    return ns["MODEL_PRESETS"]
    raise AssertionError("MODEL_PRESETS not found in server.py")


class CrowdV18ServerContractTests(unittest.TestCase):
    def setUp(self):
        self.presets = _extract_model_presets()
        self.ns = {
            "os": os, "math": math, "json": json, "np": np, "torch": torch,
            "Path": Path, "Optional": Optional, "Tuple": Tuple,
            "log": logging.getLogger("test_crowd_v18_contract"),
            "INIT_MODE": "ln_identity",
            "MODEL_CONFIG": dict(self.presets["v1.8"]),
            "_AGG_BAND_PARAMS": 4_194_304,
            "_OUTER": {"grad": None, "momentum": None, "rounds": 0, "wte_zeroed": False},
        }
        _load((
            "_normalize_model_version", "_is_v17_config", "_is_v18_config", "_is_v17_family_config",
            "_v17_effective_layers", "_v17_param_layout",
            "_v18_beta_bias_for_scale", "_v18_resolve_widths", "_v18_param_layout",
            "calculate_model_size", "flat_ln_slices", "flat_residual_out_slices",
            "flat_extra_scaled_slices", "residual_init_gain", "expected_init_norm",
            "flat_norm", "build_init_weights", "_apply_base_deltas_banded",
            "_parse_client_model_versions", "_parse_client_batch_sizes",
            "_close_outer_mla_memmap", "_reset_outer_mla",
            "_outer_mla_prev_buffer", "_commit_outer_mla_staged",
        ), self.ns)

    def test_v18_preset_and_exact_657m_param_count(self):
        v18 = self.presets["v1.8"]
        self.assertEqual(v18["modelVersion"], "v1.8")
        self.assertEqual(v18["architecture"], "CrowdV18")
        self.assertEqual(v18["innerOptimizer"], "normuon")
        self.assertEqual(v18["mlpAct"], "relu2")
        self.assertEqual(v18["mtpWeight"], 0.0)
        self.assertEqual(v18["loopDistillWeight"], 0.25)
        self.assertEqual(v18["engramMode"], "2only")
        self.assertTrue(v18["v0RmsNorm"])
        self.assertTrue(v18["muddBoundaries"])
        self.assertEqual(self.ns["calculate_model_size"](v18), 657_959_004)
        # Canonical v1.7 preset and size must remain completely unchanged.
        self.assertEqual(self.ns["calculate_model_size"](self.presets["v1.7"]), 661_049_233)
        self.assertEqual(self.ns["_normalize_model_version"](None), "v1.7")
        self.assertEqual(self.ns["_normalize_model_version"]("v1.8"), "v1.8")
        self.assertEqual(self.ns["_normalize_model_version"]("1.8"), "v1.8")

    def test_v18_build_init_weights_matches_expected_norm_and_zero_s0_product(self):
        tiny = {
            "modelVersion": "v1.8", "architecture": "CrowdV18",
            "vocabSize": 128, "dim": 32,
            "numEntryLayers": 2, "numCoreLayers": 4, "numExitLayers": 2,
            "numLoops": 2, "maxLoops": 2, "effectiveLayers": 12,
            "nHeads": 4, "nKvHeads": 2, "headDim": 8,
            "mlpAct": "relu2", "mlpHidden": 64,
            "mlpEntryWidths": [64, 48], "mlpCoreWidths": [80, 80, 80, 80], "mlpExitWidths": [48, 64],
            "engramBuckets": 64, "engramDim": 16, "mtpWeight": 0.0, "weightTying": True,
        }
        w = self.ns["build_init_weights"](tiny, mode="ln_identity")
        self.assertEqual(w.numel(), self.ns["calculate_model_size"](tiny))
        self.assertTrue(bool(torch.isfinite(w).all()))
        # Norm should be close to analytical expected_init_norm
        wn = self.ns["flat_norm"](w)
        exp = self.ns["expected_init_norm"](tiny, mode="ln_identity")
        self.assertAlmostEqual(wn, exp, delta=max(0.5, 0.05 * exp))

        # Cross-check exact slice offsets & S_0 == 0 against client CrowdV18 when available in workspace.
        client_root = ROOT.parent / "CrowdGPT-v18"
        if (client_root / "crowdgpt" / "client" / "model" / "crowd_v18.py").is_file():
            import contextlib, io
            if str(client_root) not in sys.path:
                sys.path.insert(0, str(client_root))
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                import client as _c  # noqa: F401
            from crowdgpt.client.model import crowd_v18
            m = crowd_v18.CrowdV18("CPU", torch.device("cpu"), model_cfg=tiny, gpu_layers=0, bs=1, sl=32)
            m.load_base_weights(w)
            for blk in m.core_blocks:
                if blk.use_deltanet:
                    for lp in range(2):
                        s0 = blk.deltanet._select_s0(lp)
                        self.assertLess(float(s0.abs().max().item()), 1e-7)
            for gen in list(m.mudd_loop_gens) + [m.mudd_post_core]:
                self.assertEqual(float(gen.w2.weight.abs().max().item()), 0.0)
                self.assertEqual(float(gen.a.abs().max().item()), 0.0)

    def test_outer_mla_alpha_resolve_and_trunk_only_banded_math(self):
        self.assertEqual(outer_step.resolve_mla_alpha(None, default=0.0), 0.0)
        self.assertEqual(outer_step.resolve_mla_alpha("0.9"), 0.9)
        self.assertEqual(outer_step.resolve_mla_alpha("5.0"), 2.0)
        self.assertEqual(outer_step.resolve_mla_alpha("nan", default=0.0), 0.0)

        # Verify banded trunk-only MLA matches exact formula & leaves wte [:wte_end] untouched.
        class _MemReader:
            def __init__(self, vec):
                self.vec = vec
            def accumulate_band(self, b0, b1, acc, eff):
                acc.add_(self.vec[b0:b1], alpha=eff)
            def close(self):
                pass

        class _FakeDF:
            def __init__(self, vec):
                self.vec = vec
                self.tokens = 100

        self.ns["_open_base_delta_band_reader"] = lambda df: _MemReader(df.vec)

        n = 16
        wte_end = 6
        lr = 0.7
        mom = 0.5
        alpha = 0.9
        w = torch.zeros(n, dtype=torch.float32)
        g_buf = torch.zeros(n, dtype=torch.float32)
        mla_prev = torch.zeros(n, dtype=torch.float32)

        d1 = torch.arange(1, n + 1, dtype=torch.float32) * 0.1
        d2 = torch.arange(1, n + 1, dtype=torch.float32) * 0.25

        # Step 1 (dt=0.5, mla_has_prev=False): MLA stores normalized d1 without distorting update.
        os1 = outer_step.streaming_scales(lr=lr, momentum=mom, step_fraction=0.5)
        ws1 = outer_step.streaming_scales(lr=lr, momentum=0.0, step_fraction=0.5)
        self.ns["_apply_base_deltas_banded"](
            w, g_buf, [("p1", "p1", 1.0, _FakeDF(d1), 0.5, 0.5)], n, lr, 0.0, 0.5,
            mom, 0.0, wte_end, os1, ws1, band_params=4,
            mla_prev_buf=mla_prev, mla_alpha=alpha, mla_has_prev=False,
        )
        # wte slice of mla_prev stays zero; trunk slice equals normalized d1!
        self.assertTrue(torch.equal(mla_prev[:wte_end], torch.zeros(wte_end)))
        self.assertTrue(torch.allclose(mla_prev[wte_end:], d1[wte_end:], atol=1e-6))

        # Step 2 (dt=0.25, mla_has_prev=True): trunk receives d2 + 0.9*(d2 - d1); wte receives plain d2!
        w_before = w.clone()
        g_before = g_buf.clone()
        os2 = outer_step.streaming_scales(lr=lr, momentum=mom, step_fraction=0.25)
        ws2 = outer_step.streaming_scales(lr=lr, momentum=0.0, step_fraction=0.25)
        self.ns["_apply_base_deltas_banded"](
            w, g_buf, [("p2", "p2", 1.0, _FakeDF(d2), 0.25, 0.25)], n, lr, 0.0, 0.25,
            mom, 0.0, wte_end, os2, ws2, band_params=4,
            mla_prev_buf=mla_prev, mla_alpha=alpha, mla_has_prev=True,
        )
        # Check wte exact plain update (no MLA, no momentum):
        expected_wte = w_before[:wte_end] + ws2["weight"] * (0.25 * d2[:wte_end])
        self.assertTrue(torch.allclose(w[:wte_end], expected_wte, atol=1e-6))
        # Check trunk exact MLA + Nesterov update:
        d_eff_tr = d2[wte_end:] + alpha * (d2[wte_end:] - d1[wte_end:])
        expected_tr = w_before[wte_end:] + os2["carry"] * g_before[wte_end:] + os2["weight"] * (0.25 * d_eff_tr)
        self.assertTrue(torch.allclose(w[wte_end:], expected_tr, atol=1e-5))
        self.assertTrue(torch.allclose(mla_prev[wte_end:], d2[wte_end:], atol=1e-6))

    def test_svd_init_v18_produces_finite_matched_rms_embeddings_and_patches_bin(self):
        rng = np.random.default_rng(123)
        toks = rng.integers(0, 128, size=20000, dtype=np.int64)
        emb = svd_init_v18.compute_nystrom_bigram_ppmi_embed(
            toks, vocab_size=128, dim=16, anchors=32, std=0.02, seed=42,
        )
        self.assertEqual(tuple(emb.shape), (128, 16))
        self.assertTrue(bool(torch.isfinite(emb).all()))
        rms = float(emb.pow(2).mean().sqrt().item())
        self.assertAlmostEqual(rms, 0.02, delta=0.003)

        with tempfile.TemporaryDirectory() as td:
            ckpt = Path(td) / "model_latest.bin"
            tail = np.full(64, 7.5, dtype="<f4")
            base = np.concatenate([np.zeros(128 * 16, dtype="<f4"), tail])
            ckpt.write_bytes(base.tobytes())
            svd_init_v18.patch_checkpoint_embeddings(ckpt, emb, expected_params=128 * 16 + 64)
            raw = np.frombuffer(ckpt.read_bytes(), dtype="<f4")
            self.assertTrue(np.allclose(raw[:128 * 16], emb.numpy().reshape(-1), atol=1e-7))
            self.assertTrue(np.array_equal(raw[128 * 16:], tail))
            # Streaming shard path produces identical result to in-memory path
            shard_p = Path(td) / "chunk_00000.bin"
            toks.astype("<u2").tofile(shard_p)
            emb_stream = svd_init_v18.compute_nystrom_bigram_ppmi_embed_from_shards(
                [str(shard_p)], max_tokens=20000, vocab_size=128, dim=16, anchors=32, std=0.02, seed=42,
            )
            self.assertTrue(torch.allclose(emb, emb_stream, atol=1e-6))
            # Safety checks: mismatched expected_params & NaN embedding rejected without touching file
            with self.assertRaises(ValueError):
                svd_init_v18.patch_checkpoint_embeddings(ckpt, emb, expected_params=999)
            bad = emb.clone()
            bad[0, 0] = float("nan")
            with self.assertRaises(ValueError):
                svd_init_v18.patch_checkpoint_embeddings(ckpt, bad)

    def test_v18_config_predicates_validation_and_v18_infra_hooks(self):
        # Architecture takes precedence over version label (Canary PR #195 compatibility)
        self.assertTrue(self.ns["_is_v17_config"]({"architecture": "CrowdV17", "modelVersion": "v1.8-cand0"}))
        self.assertFalse(self.ns["_is_v18_config"]({"architecture": "CrowdV17", "modelVersion": "v1.8-cand0"}))
        self.assertTrue(self.ns["_is_v18_config"]({"architecture": "CrowdV18", "modelVersion": "v1.8-cand1"}))
        self.assertFalse(self.ns["_is_v17_config"]({"architecture": "CrowdV18", "modelVersion": "v1.8-cand1"}))
        self.assertTrue(self.ns["_is_v18_config"]({"modelVersion": "v1.8-cand1"}))
        # Layout / width / s0_rank validation & effectiveLayers clamp
        with self.assertRaises(ValueError):
            self.ns["_v18_resolve_widths"]([64], 2, 64, ())
        with self.assertRaises(ValueError):
            self.ns["_v18_resolve_widths"]([64, 0], 2, 64, ())
        bad_s0 = dict(self.presets["v1.8"], deltanetS0Rank=7)
        with self.assertRaises(ValueError):
            self.ns["_v18_param_layout"](bad_s0)
        self.assertEqual(
            self.ns["_v17_effective_layers"]({"numEntryLayers": 2, "numCoreLayers": 4, "numExitLayers": 2, "numLoops": 5, "maxLoops": 2}),
            12,
        )
        # Model version header normalization, 4096-ctx batch size headers, and HF diff publisher
        self.assertEqual(self.ns["_parse_client_model_versions"]("1.6, 1.7, 1.8"), {"v1.6", "v1.7", "v1.8"})
        self.assertEqual(
            self.ns["_parse_client_batch_sizes"](
                {"X-Client-Batch-Size": "4", "X-Client-Batch-Size-V17": "2", "X-Client-Batch-Size-Declared-V17": "2"},
                "v1.8",
            ),
            (2, 2),
        )
        pub = checkpoint_diff.Publisher.from_env("v1.8", True)
        self.assertEqual(pub.mode, "paired")

    def test_mla_atomic_staging_restart_safety_and_empty_reader_guard(self):
        with tempfile.TemporaryDirectory() as td:
            mla_file = Path(td) / "outer_mla_prev.f32"
            ns = dict(self.ns)
            ns.update({
                "MODEL_SIZE": 16,
                "OUTER_MLA_PREV_FILE": mla_file,
                "HARDEN": {"MIN_FREE_DISK_UPLOAD_BYTES": 0},
                "outer_mla_alpha": lambda: 0.9,
                "_mem_guard": lambda *_a, **_k: True,
                "_free_disk_bytes": lambda: 10**10,
                "_outer_momentum_config_sig": lambda: {"model_size": 16, "mom": 0.5, "wte_mom": 0.0, "lr": 0.7},
                "_OUTER": {"grad": None, "rounds": 0, "wte_zeroed": False},
            })
            # Re-bind MLA helpers to this scratch namespace
            _load((
                "_close_outer_mla_memmap", "_reset_outer_mla",
                "_outer_mla_prev_buffer", "_commit_outer_mla_staged",
            ), ns)

            # Cold start: has_prev=False, staging file created, OUTER_MLA_PREV_FILE not created yet
            prev_buf, stage_buf, has_prev, stage_path, sig = ns["_outer_mla_prev_buffer"]()
            self.assertIsNone(prev_buf)
            self.assertFalse(has_prev)
            self.assertIsNotNone(stage_buf)
            self.assertFalse(mla_file.exists())

            # Simulate crash before commit -> restart sees has_prev=False (no 1.9x overshoot!)
            ns["_close_outer_mla_memmap"](stage_buf)
            stage_path.unlink()
            prev2, stage2, has_prev2, stage_path2, sig2 = ns["_outer_mla_prev_buffer"]()
            self.assertFalse(has_prev2)
            self.assertIsNone(prev2)

            # Write normalized delta to stage2 and commit atomically
            stage2[6:].fill_(2.5)
            self.assertTrue(ns["_commit_outer_mla_staged"](prev2, stage2, stage_path2, sig2))
            self.assertTrue(mla_file.exists())

            # Next step loads committed read-only prev_buf with has_prev=True
            prev3, stage3, has_prev3, stage_path3, _sig3 = ns["_outer_mla_prev_buffer"]()
            self.assertTrue(has_prev3)
            self.assertTrue(torch.allclose(prev3[6:], torch.full((10,), 2.5)))

            # Empty active_readers (all readers fail to open) must NOT apply phantom negative MLA step!
            def _boom(_df):
                raise RuntimeError("corrupt delta")

            ns["_open_base_delta_band_reader"] = _boom
            _load(("_apply_base_deltas_banded",), ns)
            w = torch.ones(16, dtype=torch.float32)
            w_orig = w.clone()
            g_buf = torch.zeros(16, dtype=torch.float32)
            os_map = outer_step.streaming_scales(lr=0.7, momentum=0.5, step_fraction=0.5)
            ws_map = outer_step.streaming_scales(lr=0.7, momentum=0.0, step_fraction=0.5)
            mla_st = {}
            ns["_apply_base_deltas_banded"](
                w, g_buf, [("p1", "p1", 1.0, type("DF", (), {"tokens": 10})(), 0.5, 0.5)],
                16, 0.7, 0.0, 0.5, 0.5, 0.0, 6, os_map, ws_map, band_params=4,
                mla_prev_buf=prev3, mla_alpha=0.9, mla_has_prev=True,
                mla_next_buf=stage3, mla_status=mla_st,
            )
            self.assertFalse(mla_st["wrote"])
            self.assertTrue(torch.equal(w, w_orig))

            # Cleanup via _reset_outer_mla removes files and keeps _OUTER keys clean
            ns["_close_outer_mla_memmap"](stage3)
            ns["_close_outer_mla_memmap"](prev3)
            if stage_path3.exists():
                stage_path3.unlink()
            ns["_reset_outer_mla"]("test")
            self.assertFalse(mla_file.exists())
            self.assertFalse(mla_file.with_suffix(".meta.json").exists())
            self.assertNotIn("mla_prev", ns["_OUTER"])
            self.assertNotIn("mla_has_prev", ns["_OUTER"])
            self.assertEqual(set(ns["_OUTER"].keys()), {"grad", "rounds", "wte_zeroed"})


if __name__ == "__main__":
    unittest.main()
