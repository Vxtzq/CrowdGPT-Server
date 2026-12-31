"""End-to-end Torch + FastAPI integration tests for single-process Canary Server Mode."""
from __future__ import annotations

import gzip
import hashlib
import importlib
import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from crowdgpt_server import canary as CANARY
from crowdgpt_server import canary_runtime as CR
from crowdgpt_server import krum_stream, outer_step


def _write_dense_delta_file(path: Path, delta_f32: torch.Tensor, meta: dict,
                            engram_idx=None, engram_vals_f32=None) -> None:
    bf16_bytes = delta_f32.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
    mb = json.dumps(meta).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(mb)))
        f.write(mb)
        f.write(bf16_bytes)
        if engram_idx is not None and engram_vals_f32 is not None and len(engram_idx) > 0:
            idx_u32 = np.asarray(engram_idx, dtype="<u4")
            f.write(struct.pack("<I", len(idx_u32)))
            f.write(idx_u32.tobytes())
            f.write(engram_vals_f32.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())


def _encode_spk1(idx: torch.Tensor, vals: torch.Tensor, model_size: int) -> bytes:
    idx_u32 = idx.to(torch.int64).numpy().astype("<u4")
    vals_bf16 = vals.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
    return b"SPK1" + struct.pack("<II", len(idx_u32), int(model_size)) + idx_u32.tobytes() + vals_bf16


def _build_upload_blob(meta: dict, delta_f32: torch.Tensor, *, sparse: bool = False,
                       engram_idx=None, engram_vals_f32=None) -> bytes:
    body = dict(meta)
    if sparse:
        nz = torch.nonzero(delta_f32 != 0, as_tuple=False).reshape(-1)
        block = _encode_spk1(nz, delta_f32[nz], delta_f32.numel())
        body.update({"deltaCodec": "sparse", "baseCodec": "sparse", "baseBytes": len(block)})
        base_raw = block
    else:
        body.update({"deltaCodec": "off", "baseCodec": "dense"})
        base_raw = delta_f32.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
    engram_raw = b""
    if engram_idx is not None and engram_vals_f32 is not None and len(engram_idx) > 0:
        idx_u32 = np.asarray(engram_idx, dtype="<u4")
        body["hasEngram"] = True
        body["engramSparseCount"] = int(len(idx_u32))
        body["engramCodec"] = "bf16"
        engram_raw = idx_u32.tobytes() + engram_vals_f32.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
    else:
        body["hasEngram"] = False
        body["engramSparseCount"] = 0
    mb = json.dumps(body).encode("utf-8")
    raw = struct.pack("<I", len(mb)) + mb + base_raw + engram_raw
    return gzip.compress(raw)


class DiskBandedAggregationMathTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_disk_banded_matches_exact_nesterov_with_decoupled_wte_and_sparse(self):
        torch.manual_seed(123)
        model_size = 3000
        wte_end = 1300  # Deliberately crosses a band boundary when band_elems=1024!
        w_init = torch.randn(model_size, dtype=torch.float32) * 0.5
        mpath = self.root / "model_latest.bin"
        vpath = self.root / "outer_momentum.f32"
        w_init.numpy().astype("<f4").tofile(mpath)

        w_ref = w_init.clone()
        v_ref = torch.zeros_like(w_ref)
        lr = 0.7
        mom = 0.5
        wte_mom = 0.0
        wd = 0.01

        for step in range(4):
            d1 = torch.randn(model_size, dtype=torch.float32) * 0.02
            d2_full = torch.zeros(model_size, dtype=torch.float32)
            sel = torch.arange(0, model_size, 5, dtype=torch.int64)
            d2_vals = torch.randn(sel.numel(), dtype=torch.float32) * 0.03
            d2_full[sel] = d2_vals

            # Quantize to bf16 to match wire precision identically.
            d1_q = d1.to(torch.bfloat16).float()
            d2_q = torch.zeros(model_size, dtype=torch.float32)
            d2_q[sel] = d2_vals.to(torch.bfloat16).float()

            p1 = self.root / f"d1_{step}.bin"
            _write_dense_delta_file(p1, d1_q, {"tokensProcessed": 1000, "delta_norm": float(d1_q.norm())})
            p2 = self.root / f"d2_{step}.bin"
            blk = _encode_spk1(sel, d2_vals, model_size)
            m2 = {"tokensProcessed": 2000, "delta_norm": float(d2_q.norm()), "baseCodec": "sparse", "baseBytes": len(blk)}
            with open(p2, "wb") as f:
                mb = json.dumps(m2).encode("utf-8")
                f.write(struct.pack("<I", len(mb)))
                f.write(mb)
                f.write(blk)

            eff1, eff2 = 0.15, 0.35
            applied_pw = eff1 + eff2
            dt = min(1.0, applied_pw)
            df1 = krum_stream.open_delta(str(p1), model_size)
            df2 = krum_stream.open_delta(str(p2), model_size)

            ok, pre_n, post_n, reason = CR.apply_deltas_disk_banded(
                mpath, vpath, [(str(p1), df1, eff1), (str(p2), df2, eff2)],
                model_size=model_size, lr=lr, wd=wd, applied_pw=applied_pw,
                mom=mom, wte_mom=wte_mom, wte_end=wte_end, step_fraction=dt,
                max_weight_norm=2000.0, band_elems=1024,
            )
            self.assertTrue(ok, reason)

            # Exact in-memory reference using outer_step.streaming_scales.
            sc = outer_step.streaming_scales(lr=lr, momentum=mom, step_fraction=dt)
            s = eff1 * d1_q + eff2 * d2_q
            w_ref[wte_end:].add_(v_ref[wte_end:], alpha=sc["carry"])
            v_ref[wte_end:].mul_(sc["decay"])
            v_ref[:wte_end].zero_()
            w_ref.mul_(1.0 - lr * wd * applied_pw)
            w_ref[:wte_end].add_(s[:wte_end], alpha=lr)
            w_ref[wte_end:].add_(s[wte_end:], alpha=sc["weight"])
            v_ref[wte_end:].add_(s[wte_end:], alpha=sc["buffer"])

            got_w = torch.from_numpy(np.fromfile(mpath, dtype="<f4").copy())
            got_v = torch.from_numpy(np.fromfile(vpath, dtype="<f4").copy())
            self.assertTrue(torch.allclose(got_w, w_ref, atol=1e-5, rtol=1e-5),
                            f"step {step} weight max diff={(got_w - w_ref).abs().max().item()}")
            self.assertTrue(torch.allclose(got_v, v_ref, atol=1e-5, rtol=1e-5),
                            f"step {step} velocity max diff={(got_v - v_ref).abs().max().item()}")
            self.assertAlmostEqual(post_n, float(w_ref.norm().item()), places=3)

    def test_disk_banded_trunk_only_mla_matches_reference_and_survives_revert_and_sig_change(self):
        torch.manual_seed(456)
        model_size = 3000
        wte_end = 1300  # Crosses band_elems=1024 boundary!
        w_init = torch.randn(model_size, dtype=torch.float32) * 0.5
        mpath = self.root / "model_latest.bin"
        vpath = self.root / "outer_momentum.f32"
        mla_path = self.root / "outer_mla_prev.f32"
        w_init.numpy().astype("<f4").tofile(mpath)

        w_ref = w_init.clone()
        v_ref = torch.zeros_like(w_ref)
        mla_prev_ref = None
        lr = 0.7
        mom = 0.5
        wte_mom = 0.0
        alpha = 0.9
        sig = {"momentum": 0.5, "target_lr": 4e-4, "online_step_tokens": 75_000_000, "wte_momentum": 0.0, "mla_alpha": 0.9}

        for step in range(3):
            d_raw = torch.randn(model_size, dtype=torch.float32) * 0.015
            d_q = d_raw.to(torch.bfloat16).float()
            dp = self.root / f"mla_d_{step}.bin"
            _write_dense_delta_file(dp, d_q, {"tokensProcessed": 1000, "delta_norm": float(d_q.norm())})
            eff = 0.25 if step != 1 else 0.5
            applied_pw = eff
            dt = min(1.0, applied_pw)
            df = krum_stream.open_delta(str(dp), model_size)

            ok, _pre, post_n, reason = CR.apply_deltas_disk_banded(
                mpath, vpath, [(str(dp), df, eff)],
                model_size=model_size, lr=lr, wd=0.0, applied_pw=applied_pw,
                mom=mom, wte_mom=wte_mom, wte_end=wte_end, step_fraction=dt,
                max_weight_norm=2000.0, mom_sig=sig,
                mla_path=mla_path, mla_alpha=alpha, mla_sig=sig, band_elems=1024,
            )
            self.assertTrue(ok, reason)

            d_bar = d_q.clone()
            d_bar[:wte_end].zero_()
            s = eff * d_q.clone()
            if mla_prev_ref is not None:
                s[wte_end:] = eff * (d_bar[wte_end:] + alpha * (d_bar[wte_end:] - mla_prev_ref[wte_end:]))
            mla_prev_ref = d_bar.clone()

            sc = outer_step.streaming_scales(lr=lr, momentum=mom, step_fraction=dt)
            w_ref[wte_end:].add_(v_ref[wte_end:], alpha=sc["carry"])
            v_ref[wte_end:].mul_(sc["decay"])
            v_ref[:wte_end].zero_()
            w_ref[:wte_end].add_(s[:wte_end], alpha=lr)
            w_ref[wte_end:].add_(s[wte_end:], alpha=sc["weight"])
            v_ref[wte_end:].add_(s[wte_end:], alpha=sc["buffer"])

            got_w = torch.from_numpy(np.fromfile(mpath, dtype="<f4").copy())
            got_v = torch.from_numpy(np.fromfile(vpath, dtype="<f4").copy())
            got_m = torch.from_numpy(np.fromfile(mla_path, dtype="<f4").copy())
            self.assertTrue(torch.allclose(got_w, w_ref, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.allclose(got_v, v_ref, atol=1e-5, rtol=1e-5))
            self.assertTrue(torch.equal(got_m[:wte_end], torch.zeros(wte_end)))
            self.assertTrue(torch.allclose(got_m[wte_end:], mla_prev_ref[wte_end:], atol=1e-6))
            meta = json.loads(mla_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertIs(meta.get("populated"), True)

        # Norm-sanity failure must leave model, momentum, and MLA prev files bit-for-bit intact!
        m_before, v_before, mla_before = mpath.read_bytes(), vpath.read_bytes(), mla_path.read_bytes()
        huge = torch.ones(model_size, dtype=torch.float32) * 50.0
        dp_bad = self.root / "mla_bad.bin"
        _write_dense_delta_file(dp_bad, huge, {"tokensProcessed": 1000, "delta_norm": float(huge.norm())})
        df_bad = krum_stream.open_delta(str(dp_bad), model_size)
        ok_bad, _p, _q, reason_bad = CR.apply_deltas_disk_banded(
            mpath, vpath, [(str(dp_bad), df_bad, 1.0)],
            model_size=model_size, lr=lr, wd=0.0, applied_pw=1.0,
            mom=mom, wte_mom=wte_mom, wte_end=wte_end, step_fraction=1.0,
            max_weight_norm=2000.0, mom_sig=sig,
            mla_path=mla_path, mla_alpha=alpha, mla_sig=sig, band_elems=1024,
        )
        self.assertFalse(ok_bad)
        self.assertIn("norm_sanity_ratio", reason_bad)
        self.assertEqual(mpath.read_bytes(), m_before)
        self.assertEqual(vpath.read_bytes(), v_before)
        self.assertEqual(mla_path.read_bytes(), mla_before)

        # Unpopulated crash artifact or changed alpha sig must reset prev (no 1.9x overshoot).
        mla_path.with_suffix(".meta.json").write_text(json.dumps({**sig, "populated": False}), encoding="utf-8")
        d_next = (torch.randn(model_size, dtype=torch.float32) * 0.01).to(torch.bfloat16).float()
        dp_n = self.root / "mla_next.bin"
        _write_dense_delta_file(dp_n, d_next, {"tokensProcessed": 1000, "delta_norm": float(d_next.norm())})
        df_n = krum_stream.open_delta(str(dp_n), model_size)
        ok_n, _pn, _qn, rn = CR.apply_deltas_disk_banded(
            mpath, vpath, [(str(dp_n), df_n, 0.5)],
            model_size=model_size, lr=lr, wd=0.0, applied_pw=0.5,
            mom=mom, wte_mom=wte_mom, wte_end=wte_end, step_fraction=0.5,
            max_weight_norm=2000.0, mom_sig=sig,
            mla_path=mla_path, mla_alpha=alpha, mla_sig=sig, band_elems=1024,
        )
        self.assertTrue(ok_n, rn)
        # Because populated was False, trunk update must use plain d_next (not 1.9*d_next - 0.9*old).
        sc_n = outer_step.streaming_scales(lr=lr, momentum=mom, step_fraction=0.5)
        w_ref[wte_end:].add_(v_ref[wte_end:], alpha=sc_n["carry"])
        v_ref[wte_end:].mul_(sc_n["decay"])
        v_ref[:wte_end].zero_()
        w_ref[:wte_end].add_(0.5 * d_next[:wte_end], alpha=lr)
        w_ref[wte_end:].add_(0.5 * d_next[wte_end:], alpha=sc_n["weight"])
        got_w_n = torch.from_numpy(np.fromfile(mpath, dtype="<f4").copy())
        self.assertTrue(torch.allclose(got_w_n, w_ref, atol=1e-5, rtol=1e-5))

    def test_norm_sanity_revert_leaves_disk_files_untouched(self):
        model_size = 512
        w_init = torch.ones(model_size, dtype=torch.float32) * 0.1
        mpath = self.root / "model_latest.bin"
        vpath = self.root / "outer_momentum.f32"
        w_init.numpy().astype("<f4").tofile(mpath)
        before_bytes = mpath.read_bytes()

        # Huge delta that blows post_norm / pre_norm way past 1.50!
        huge = torch.ones(model_size, dtype=torch.float32) * 5.0
        dp = self.root / "huge.bin"
        _write_dense_delta_file(dp, huge, {"tokensProcessed": 1000, "delta_norm": float(huge.norm())})
        df = krum_stream.open_delta(str(dp), model_size)

        ok, pre_n, post_n, reason = CR.apply_deltas_disk_banded(
            mpath, vpath, [(str(dp), df, 1.0)],
            model_size=model_size, lr=0.7, wd=0.0, applied_pw=1.0,
            mom=0.5, wte_mom=0.0, wte_end=0, step_fraction=1.0,
            max_weight_norm=2000.0, band_elems=256,
        )
        self.assertFalse(ok)
        self.assertIn("norm_sanity_ratio", reason)
        self.assertEqual(mpath.read_bytes(), before_bytes)
        self.assertFalse(vpath.exists())

        # Exact-zero collapse (post_norm == 0.0) MUST also trigger norm_sanity_ratio_0.000 and revert!
        cancel = -w_init / 0.7
        dp_zero = self.root / "cancel.bin"
        _write_dense_delta_file(dp_zero, cancel, {"tokensProcessed": 1000, "delta_norm": float(cancel.norm())})
        df_z = krum_stream.open_delta(str(dp_zero), model_size)
        ok_z, _pre_z, post_z, reason_z = CR.apply_deltas_disk_banded(
            mpath, vpath, [(str(dp_zero), df_z, 1.0)],
            model_size=model_size, lr=0.7, wd=0.0, applied_pw=1.0,
            mom=0.0, wte_mom=0.0, wte_end=0, step_fraction=1.0,
            max_weight_norm=2000.0, band_elems=256,
        )
        self.assertFalse(ok_z)
        self.assertIn("norm_sanity_ratio", reason_z)
        self.assertLess(post_z, 0.05)
        self.assertEqual(mpath.read_bytes(), before_bytes)

    def test_disk_engram_update_only_touches_indexed_rows_and_clips_delta_with_canonical_trust(self):
        buckets, dim = 64, 16
        epath = self.root / "engram_latest.bin"
        # Non-zero base row 3 with norm 4.0 (> row_lim=2.0): existing weights MUST NOT be truncated!
        base = torch.zeros(buckets, dim, dtype=torch.float32)
        base[3] = torch.full((dim,), 1.0)  # norm = sqrt(16) = 4.0
        base.reshape(-1).numpy().astype("<f4").tofile(epath)

        dp = self.root / "eng_d.bin"
        idx = [3, 19, 63]
        vals = torch.tensor([[100.0] * dim, [0.5] * dim, [-0.25] * dim], dtype=torch.float32)
        _write_dense_delta_file(dp, torch.zeros(32, dtype=torch.float32), {"tokensProcessed": 100}, idx, vals)
        df = krum_stream.open_delta(str(dp), 32)
        # Canonical ftw=0.2 with weight=1.0 => trust = min(1.0, 1.0/0.2) = 1.0 (NOT 0.2!).
        # Row 3 delta clips to norm 2.0 -> each element = 2.0/4 = 0.5, added to base 1.0 with lr=0.7, eff=0.5 => 1.0 + 0.35*0.5 = 1.175.
        updated = CR.apply_engram_tails_disk(
            epath, [(str(dp), df, 1.0, 0.5)],
            engram_dim=dim, engram_buckets=buckets, row_lim=2.0, lr=0.7, ftw=0.2, band_buckets=16,
        )
        self.assertEqual(updated, 3)
        after = torch.from_numpy(np.fromfile(epath, dtype="<f4").copy()).reshape(buckets, dim)
        self.assertTrue(torch.allclose(after[3], torch.full((dim,), 1.0 + 0.7 * 0.5 * 0.5), atol=1e-3),
                        f"row 3 mismatch: {after[3][0].item()}")
        self.assertTrue(torch.allclose(after[19], torch.full((dim,), 0.7 * 0.5 * 0.5), atol=1e-3))
        self.assertTrue(torch.allclose(after[63], torch.full((dim,), 0.7 * 0.5 * -0.25), atol=1e-3))
        self.assertEqual(float(after[0].abs().sum().item()), 0.0)

        # Partial trust when weight=0.1 < ftw=0.2 => trust = 0.5!
        base0 = torch.zeros(buckets, dim, dtype=torch.float32)
        base0.reshape(-1).numpy().astype("<f4").tofile(epath)
        CR.apply_engram_tails_disk(
            epath, [(str(dp), df, 0.1, 1.0)],
            engram_dim=dim, engram_buckets=buckets, row_lim=2.0, lr=1.0, ftw=0.2, band_buckets=16,
        )
        after_half = torch.from_numpy(np.fromfile(epath, dtype="<f4").copy()).reshape(buckets, dim)
        self.assertTrue(torch.allclose(after_half[19], torch.full((dim,), 0.25), atol=1e-3))


class CanaryServerFullE2ETests(unittest.TestCase):
    """Runs an isolated server.py instance in a subprocess so module globals stay clean."""

    def test_full_canary_lifecycle_isolation_rejection_and_promotion(self):
        script = r'''
import hashlib, json, os, shutil, struct, sys, tempfile
from pathlib import Path
import numpy as np
import torch

tmp = Path(tempfile.mkdtemp(prefix="canary_e2e_"))
try:
    os.environ["CROWDGPT_HOME"] = str(tmp)
    os.environ["CROWDGPT_ADMIN_SECRET"] = "test-admin-secret"
    os.environ["CROWDGPT_MODEL_VERSION"] = "v1.7"
    os.environ["CROWDGPT_FALLBACK_CHUNKS"] = "8"
    os.environ.pop("CROWDGPT_CANARY_ENABLED", None)
    os.environ["CROWDGPT_ADAPTIVE_MIN_STREAK"] = "5"
    os.environ["CROWDGPT_ADAPTIVE_MIN_RATE"] = "0.25"
    os.environ["CROWDGPT_DATASET_REFRESH_S"] = "0"
    os.environ["HF_TOKEN"] = ""

    from fastapi.testclient import TestClient
    from crowdgpt_server import server as srv
    from crowdgpt_server import canary as CANARY
    from crowdgpt_server import canary_runtime as CR

    # Shrink canonical model to tiny dimensions so E2E runs in < 2 seconds with zero RAM pressure!
    tiny_v17 = dict(srv.MODEL_PRESETS["v1.7"])
    tiny_v17.update({
        "vocabSize": 256, "dim": 32, "mlpHidden": 64,
        "nHeads": 2, "nKvHeads": 1, "headDim": 16,
        "numEntryLayers": 1, "numCoreLayers": 2, "numExitLayers": 1,
        "numLoops": 2, "maxLoops": 2, "effectiveLayers": 6,
        "maxSeqLen": 64, "engramBuckets": 32, "engramDim": 16,
    })
    srv.MODEL_PRESETS["v1.7"] = dict(tiny_v17)
    srv.MODEL_CONFIG = dict(tiny_v17)
    srv.MODEL_SIZE = srv.calculate_model_size(tiny_v17)
    srv.ENG_NUM_BUCKETS = 32
    srv.ENG_DIM = 16
    srv.ENG_PARAMS = 32 * 16
    srv.USE_SPK3 = False
    srv.CLIENT_CODEC = "off"
    srv.HARDEN["MIN_TRAIN_TIME_S"] = 0
    srv.HARDEN["MIN_SUBMIT_INTERVAL_S"] = 0
    srv.ROUND_CONFIG["AGGREGATION_COOLDOWN_SEC"] = 0
    srv.dataset_info.update({"initialized": True, "totalChunks": 8, "validChunkIndices": list(range(8))})
    srv.data_position.update({"permutation": list(range(8)), "permutationPos": 0, "currentChunkIdx": 0, "epoch": 0})
    srv.initialize_model()
    srv.save_latest_checkpoint()

    # Seed 4 accounts:
    #   u_v17: solo-graduated veteran running legacy v1.7-only client
    #   u_new: authenticated v1.8 client with streak=1 (NOT solo-eligible)
    #   u_vet1, u_vet2, u_bad: solo-graduated veterans running v1.8-capable clients
    tokens = {}
    def _seed_user(uid, name, streak, *, power=False):
        tok = f"tok_{uid}"
        tokens[uid] = tok
        with srv.users_lock:
            srv.users_db["users"][uid] = {
                "uuid": uid, "username": name, "username_lower": name.lower(),
                "power": power,
                "stats": {
                    "contributions": streak, "consecutive_valid": streak,
                    "byzantine_flags": 0, "totalTokens": 0, "totalSteps": 0,
                },
            }
            srv.users_db["tokens"][srv._session_key(tok)] = uid
            srv.save_users_db()

    _seed_user("u_v17", "legacyvet", 20)
    _seed_user("u_new", "newcomer", 1)
    _seed_user("u_vet1", "vet1", 20)
    _seed_user("u_vet2", "vet2", 20)
    _seed_user("u_bad", "badvet", 20)

    client = TestClient(srv.app)
    admin_hdr = {"X-Admin-Secret": "test-admin-secret"}

    # 0. Canary mode MUST start disabled by default when CROWDGPT_CANARY_ENABLED is unset!
    assert srv.CANARY_RT.registry.enabled is False, "Canary mode must start disabled by default"
    st_boot = client.get("/api/canary/status")
    assert st_boot.status_code == 200 and st_boot.json()["enabled"] is False, st_boot.text

    # 1. Admin auth required on canary creation, and SSRF evalUrl is rejected.
    r_unauth = client.post("/api/admin/canary/tracks", json={"trackId": "v1.8-cand1"})
    assert r_unauth.status_code == 403, r_unauth.text
    r_ssrf = client.post("/api/admin/canary/tracks", headers=admin_hdr, json={
        "trackId": "v1.8-ssrf",
        "modelVersion": "v1.8",
        "basePreset": "v1.7",
        "evalUrl": "http://169.254.169.254/latest/meta-data/",
    })
    assert r_ssrf.status_code == 400, r_ssrf.text

    # 2. Create a v1.8 candidate track with mini-round batching minAggDeltas=2 and 10% share.
    tiny_v18_override = {"architecture": "CrowdV18", "innerOptimizer": "normuon", "zpdWindow": 6}
    r_create = client.post("/api/admin/canary/tracks", headers=admin_hdr, json={
        "trackId": "v1.8-cand1",
        "label": "Crowd-v1.8 NorMuon+ZPD",
        "modelVersion": "v1.8",
        "basePreset": "v1.7",
        "modelConfig": tiny_v18_override,
        "hfRepoId": "CrowdGPT/Crowd-v1.8-cand1",
        "trafficShare": 0.10,
        "leaseTasks": 4,
        "targetLocalSteps": 32,
        "targetBatchSize": 2,
        "targetAccumSteps": 8,
        "serverLr": 0.55,
        "outerMomentum": 0.65,
        "minAggDeltas": 2,
        "onlineStepTokens": 4096,
    })
    assert r_create.status_code == 200, r_create.text
    t_info = r_create.json()
    assert t_info["trackId"] == "v1.8-cand1"
    assert t_info["modelVersion"] == "v1.8"
    assert t_info["currentRound"] == 100001
    assert t_info["globalStep"] == 0

    canon_w_before = srv.global_weights.clone()
    canon_step_before = srv.global_step

    def _hdr(uid, mvs):
        return {
            "Authorization": f"Bearer {tokens[uid]}",
            "X-Client-Device": f"dev_{uid}",
            "X-Client-Model-Versions": mvs,
            "X-Client-Backend": "CUDA",
            "X-Client-Autocast": "bf16",
            "X-Client-Optim": "adamw8bit",
            "X-Client-Optim-Can-Fp32": "1",
            "X-Client-Optim-Can-8bit": "1",
            "X-Client-Batch-Size": "2",
            "X-Client-Batch-Size-V17": "2",
            "X-Client-Vram-Gb": "24",
            "X-Client-DeltaNet-Kernel": "fla",
            "X-Client-Version": "4.60",
        }

    # 3. Legacy v1.7-only veteran & ungraduated v1.8 newcomer stay on canonical.
    for uid, mvs in (("u_v17", "v1.6,v1.7"), ("u_new", "v1.6,v1.7,v1.8")):
        rs = client.get("/fl/round_status", headers=_hdr(uid, mvs))
        assert rs.status_code == 200
        assert not rs.json().get("canary"), f"{uid} unexpectedly routed to canary: {rs.json()}"

    # 4. Pin vet1, vet2, badvet to v1.8-cand1 for deterministic E2E upload & batch verification.
    for uid in ("u_vet1", "u_vet2", "u_bad"):
        rp = client.post(f"/api/admin/canary/pin?target=user:{uid}&track_id=v1.8-cand1", headers=admin_hdr)
        assert rp.status_code == 200, rp.text

    # While Canary mode is disabled, even pinned v1.8 accounts stay on canonical!
    rs_off = client.get("/fl/round_status", headers=_hdr("u_vet1", "v1.6,v1.7,v1.8"))
    assert rs_off.status_code == 200 and not rs_off.json().get("canary"), rs_off.json()

    # Enable Canary mode explicitly via admin API.
    r_en = client.post("/api/admin/canary/enabled?enabled=true", headers=admin_hdr)
    assert r_en.status_code == 200 and r_en.json()["enabled"] is True, r_en.text
    assert srv.CANARY_RT.registry.enabled is True

    # Calling /fl/task BEFORE /fl/round_status must NOT flip a client onto canary mid-round (allow_new_lease=False)!
    tk_no_rs = client.get("/fl/task?format=bf16&skip_weights=true", headers=_hdr("u_vet1", "v1.6,v1.7,v1.8"))
    assert tk_no_rs.status_code == 200
    assert not tk_no_rs.headers.get("X-Canary-Track"), "must not grant new canary lease inside /fl/task!"
    # Release any canonical forming pool for u_vet1 so canonical_locked is False.
    with srv.pool_lock:
        srv.pools.clear()
        srv.client_pool_map.clear()

    def _build_gz(md, delta_vec, loss_val=3.2, sparse=False, engram_idx=None, engram_vals=None,
                  delta_schema="embproj1", ticket_override=None, opt_steps_override=None):
        import gzip as _gz
        tid = md["taskId"]
        submit_meta = {
            "taskId": tid,
            "ticketId": md["ticket"]["ticketId"] if ticket_override is None else ticket_override,
            "deltaSchema": delta_schema,
            "weightFormat": "bf16",
            "localSteps": md["crossCheck"]["targetLocalSteps"],
            "optimizerSteps": max(1, md["crossCheck"]["targetLocalSteps"] // 8) if opt_steps_override is None else opt_steps_override,
            "accum": 8,
            "tokensProcessed": md["crossCheck"]["targetLocalSteps"] * 2 * 64,
            "loss": loss_val,
        }
        if sparse:
            nz = torch.nonzero(delta_vec != 0, as_tuple=False).reshape(-1)
            idx_u32 = nz.numpy().astype("<u4")
            vals_bf16 = delta_vec[nz].to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
            block = b"SPK1" + struct.pack("<II", len(idx_u32), delta_vec.numel()) + idx_u32.tobytes() + vals_bf16
            submit_meta.update({"deltaCodec": "sparse", "baseCodec": "sparse", "baseBytes": len(block)})
            base_raw = block
        else:
            submit_meta.update({"deltaCodec": "off", "baseCodec": "dense"})
            base_raw = delta_vec.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
        eng_raw = b""
        if engram_idx is not None and engram_vals is not None:
            eidx = np.asarray(engram_idx, dtype="<u4")
            submit_meta.update({"hasEngram": True, "engramSparseCount": len(eidx), "engramCodec": "bf16"})
            eng_raw = eidx.tobytes() + engram_vals.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
        else:
            submit_meta.update({"hasEngram": False, "engramSparseCount": 0})
        mb = json.dumps(submit_meta).encode("utf-8")
        gz_bytes = _gz.compress(struct.pack("<I", len(mb)) + mb + base_raw + eng_raw)
        return submit_meta, gz_bytes, hashlib.sha256(gz_bytes).hexdigest()

    def _acquire_canary_task(uid, expected_round=100001):
        h = _hdr(uid, "v1.6,v1.7,v1.8")
        rs = client.get("/fl/round_status", headers=h)
        assert rs.status_code == 200
        rsj = rs.json()
        assert rsj.get("canary") is True
        assert rsj.get("canaryTrackId") == "v1.8-cand1"
        assert rsj.get("current_round") == expected_round
        tk = client.get("/fl/task?format=bf16&skip_weights=true", headers=h)
        assert tk.status_code == 200, tk.text
        assert tk.headers.get("X-Canary-Track") == "v1.8-cand1"
        assert tk.headers.get("X-Pool-Size") == "1"
        md = tk.json()
        assert CANARY.is_canary_task_id(md["taskId"])
        assert md["modelVersion"] == "v1.8"
        assert md["modelConfig"]["innerOptimizer"] == "normuon"
        assert md["currentRound"] == expected_round
        hb = client.get(f"/fl/heartbeat?taskId={md['taskId']}", headers=h)
        assert hb.status_code == 200 and hb.json()["task"] == "active"
        rs2 = client.get("/fl/round_status", headers=h)
        assert rs2.json()["current_round"] == expected_round
        return h, md

    def _upload_and_finalize(h, md, submit_meta, gz_bytes, sha, *, async_mode=False, expect_status=200):
        tid = md["taskId"]
        init_r = client.post("/fl/submit/init", headers=h, json={
            "taskId": tid,
            "ticketId": submit_meta["ticketId"],
            "totalBytes": len(gz_bytes),
            "chunkSize": len(gz_bytes),
            "chunks": 1,
            "checksum": sha,
            "weightFormat": "bf16",
            "hasEngram": submit_meta["hasEngram"],
            "engramSparseCount": submit_meta["engramSparseCount"],
            "engramCodec": "bf16",
            "loss": submit_meta["loss"],
        })
        assert init_r.status_code == 200, init_r.text
        upload_id = init_r.json()["uploadId"]
        ch_r = client.post(
            f"/fl/submit/chunk?uploadId={upload_id}&index=0",
            headers={**h, "Content-Type": "application/octet-stream", "X-Chunk-Sha256": sha},
            content=gz_bytes,
        )
        assert ch_r.status_code == 200, ch_r.text
        fin_r = client.post("/fl/submit/finalize", headers=h, json={
            "uploadId": upload_id, "taskId": tid, **({"async": True} if async_mode else {}),
        })
        if async_mode:
            assert fin_r.status_code in (200, 202), fin_r.text
            import time as _t
            for _ in range(100):
                sr = client.get(f"/fl/submit/status?uploadId={upload_id}&taskId={tid}", headers=h)
                if sr.status_code != 202:
                    assert sr.status_code == expect_status, sr.text
                    return sr.json(), upload_id
                _t.sleep(0.02)
            raise AssertionError("async finalize timed out")
        assert fin_r.status_code == expect_status, fin_r.text
        return fin_r.json(), upload_id

    # 5a. Wire security checks: wrong ticket -> 403, missing deltaSchema -> 426, MIN_TRAIN_TIME_S -> 429,
    #     and canonical is_aggregating=True must NOT block leased canary tasks or uploads!
    torch.manual_seed(7)
    track_model_size = int(t_info["modelSize"])
    d_good_1 = torch.randn(track_model_size, dtype=torch.float32) * 0.005
    h1, md1 = _acquire_canary_task("u_vet1")
    srv.round_state["is_aggregating"] = True
    try:
        # Canonical aggregation does NOT block leased canary task fetch or upload!
        tk_during_agg = client.get("/fl/task?format=bf16&skip_weights=true", headers=h1)
        assert tk_during_agg.status_code == 200 and tk_during_agg.json()["taskId"] == md1["taskId"]

        sm_bad_tk, gz_bt, sha_bt = _build_gz(md1, d_good_1, ticket_override="wrong_ticket")
        _upload_and_finalize(h1, md1, sm_bad_tk, gz_bt, sha_bt, expect_status=403)

        sm_no_proj, gz_np, sha_np = _build_gz(md1, d_good_1, delta_schema="")
        _upload_and_finalize(h1, md1, sm_no_proj, gz_np, sha_np, expect_status=426)

        srv.HARDEN["MIN_TRAIN_TIME_S"] = 60
        try:
            sm_fast, gz_f, sha_f = _build_gz(md1, d_good_1)
            _upload_and_finalize(h1, md1, sm_fast, gz_f, sha_f, expect_status=429)
        finally:
            srv.HARDEN["MIN_TRAIN_TIME_S"] = 0

        # Valid async finalize + status poll + replay after completion!
        sm1, gz1, sha1 = _build_gz(
            md1, d_good_1, loss_val=3.40, sparse=False,
            engram_idx=[2, 5], engram_vals=torch.ones(2, 16, dtype=torch.float32) * 0.1,
        )
        res1, up1 = _upload_and_finalize(h1, md1, sm1, gz1, sha1, async_mode=True)
        assert res1["status"] == "success"
        assert res1["globalStep"] == 0  # queued until minAggDeltas=2!
        # Retry status check replays canary outcome cleanly via _already_submitted!
        replay_st = client.get(f"/fl/submit/status?uploadId=deadbeefdeadbeefdeadbeefdeadbeef&taskId={md1['taskId']}", headers=h1)
        assert replay_st.status_code == 200 and replay_st.json().get("duplicate") is True
    finally:
        srv.round_state["is_aggregating"] = False

    # 5b. Concurrent double-submit race on the same canary taskId from u_vet2:
    #     Only ONE submission is accepted, triggering background banded aggregation -> globalStep becomes 1!
    d_good_2 = torch.randn(track_model_size, dtype=torch.float32) * 0.005
    h2, md2 = _acquire_canary_task("u_vet2")
    sm2, gz2, sha2 = _build_gz(md2, d_good_2, loss_val=3.25, sparse=True)
    # Prepare two uploadIds for the same taskId before finalizing concurrently.
    import concurrent.futures as _cf
    def _prep_upload():
        ir = client.post("/fl/submit/init", headers=h2, json={
            "taskId": md2["taskId"], "ticketId": sm2["ticketId"],
            "totalBytes": len(gz2), "chunkSize": len(gz2), "chunks": 1, "checksum": sha2,
            "weightFormat": "bf16", "hasEngram": False, "engramSparseCount": 0, "engramCodec": "bf16", "loss": 3.25,
        })
        assert ir.status_code == 200, ir.text
        uid_up = ir.json()["uploadId"]
        cr = client.post(
            f"/fl/submit/chunk?uploadId={uid_up}&index=0",
            headers={**h2, "Content-Type": "application/octet-stream", "X-Chunk-Sha256": sha2},
            content=gz2,
        )
        assert cr.status_code == 200, cr.text
        return uid_up
    up2a, up2b = _prep_upload(), _prep_upload()
    with _cf.ThreadPoolExecutor(max_workers=2) as ex:
        fa = ex.submit(client.post, "/fl/submit/finalize", headers=h2, json={"uploadId": up2a, "taskId": md2["taskId"]})
        fb = ex.submit(client.post, "/fl/submit/finalize", headers=h2, json={"uploadId": up2b, "taskId": md2["taskId"]})
        ra, rb = fa.result(), fb.result()
    assert ra.status_code == 200 and rb.status_code == 200, (ra.text, rb.text)
    dups = [bool(ra.json().get("duplicate")), bool(rb.json().get("duplicate"))]
    assert dups.count(False) == 1 and dups.count(True) == 1, (ra.json(), rb.json())

    # Wait for background aggregation executor to finish -> globalStep == 1!
    srv.CANARY_RT.wait_for_aggregations("v1.8-cand1")
    assert srv.CANARY_RT.registry.get_track("v1.8-cand1").global_step == 1
    assert srv.CANARY_RT.registry.get_track("v1.8-cand1").accepted_submissions == 2

    # Verify leaderboard credited WITHOUT inflating paired consecutive_valid!
    with srv.users_lock:
        s1 = srv.users_db["users"]["u_vet1"]["stats"]
        assert s1["canary_contributions"] == 1
        assert s1["totalTokens"] > 0
        assert s1["consecutive_valid"] == 20  # NOT inflated by solo canary!

    # Verify ZERO canonical contamination!
    assert srv.global_step == canon_step_before
    assert torch.equal(srv.global_weights, canon_w_before)

    # 6. Poisoned solo delta from u_bad (100x norm spike + inflated optimizerSteps attempt -> clamped & rejected!).
    d_bad = torch.randn(track_model_size, dtype=torch.float32) * 0.8
    h_bad, md_bad = _acquire_canary_task("u_bad")
    sm_bad, gz_bad, sha_bad = _build_gz(md_bad, d_bad, loss_val=3.10, sparse=False, opt_steps_override=9999)
    res_bad, _ = _upload_and_finalize(h_bad, md_bad, sm_bad, gz_bad, sha_bad)
    assert res_bad["status"] == "rejected" and res_bad.get("duplicate") is True, res_bad
    assert "norm_envelope" in res_bad["reason"]
    with srv.users_lock:
        sb = srv.users_db["users"]["u_bad"]["stats"]
        assert sb["consecutive_valid"] == 0
        assert sb["adaptive_must_pair"] is True

    # 6b. maintenance_tick round rollover exercises pub.end_round() + pub.export_static() cleanly!
    mt = srv.CANARY_RT.maintenance_tick(now=srv.CANARY_RT.registry.get_track("v1.8-cand1").round_start_time + 7 * 3600)
    assert mt["rolledRounds"] == 1, mt
    assert srv.CANARY_RT.registry.get_track("v1.8-cand1").local_round == 2
    loss_json_file = srv.CANARY_RT.track_dir("v1.8-cand1") / "loss_history.json"
    assert loss_json_file.exists()
    lj = json.loads(loss_json_file.read_text(encoding="utf-8"))
    assert len(lj["rounds"]) == 1 and lj["rounds"][0]["round"] == 100001

    # 6c. Banning u_vet2 purges their canary pin, lease, and SoloRefStats entry!
    r_ban = client.post("/api/admin/ban_user", headers=admin_hdr, params={"user_id": "u_vet2", "reason": "test_ban"})
    assert r_ban.status_code == 200, r_ban.text
    assert "user:u_vet2" not in srv.CANARY_RT.registry.pins
    assert srv.CANARY_RT._track_refs["v1.8-cand1"].count == 1  # only u_vet1 remains

    # 7. Public status & loss history reflect the canary cleanly.
    st = client.get("/api/canary/status").json()
    assert len(st["tracks"]) == 1
    assert st["tracks"][0]["globalStep"] == 1
    assert st["tracks"][0]["acceptedSubmissions"] == 2
    assert st["tracks"][0]["rejectedSubmissions"] == 1
    lh = client.get("/api/canary/tracks/v1.8-cand1/loss_history").json()
    assert len(lh["pools"]) == 2
    assert len(lh["rounds"]) == 1

    # 7b. Promotion refuses with 409 while hf_upload_lock is held (prevents cross-repo upload race)!
    assert srv.hf_upload_lock.acquire(blocking=False)
    try:
        r_hf_busy = client.post("/api/admin/canary/promote", headers=admin_hdr, json={"trackId": "v1.8-cand1"})
        assert r_hf_busy.status_code == 409, r_hf_busy.text
    finally:
        srv.hf_upload_lock.release()
    assert srv.CANARY_RT.registry.get_track("v1.8-cand1").status == "active"

    # 7c. Concurrent /fl/round_status + /fl/task stress check (AB-BA deadlock regression test).
    with _cf.ThreadPoolExecutor(max_workers=4) as ex:
        futs = []
        for _ in range(8):
            futs.append(ex.submit(client.get, "/fl/round_status", headers=_hdr("u_vet1", "v1.6,v1.7,v1.8")))
            futs.append(ex.submit(client.get, "/fl/task?format=bf16&skip_weights=true", headers=_hdr("u_vet1", "v1.6,v1.7,v1.8")))
        for fut in futs:
            assert fut.result(timeout=10.0).status_code == 200

    # 7d. Promotion failure rolls back canonical globals & reloads outgoing weights cleanly!
    orig_load = srv.load_model_weights
    cand_dir = srv.CANARY_RT.track_dir("v1.8-cand1").resolve()
    def _boom_on_canary_only():
        if srv.STATE_DIR.resolve() == cand_dir:
            return False
        return orig_load()
    srv.load_model_weights = _boom_on_canary_only
    try:
        r_fail = client.post("/api/admin/canary/promote", headers=admin_hdr, json={"trackId": "v1.8-cand1"})
        assert r_fail.status_code == 500, r_fail.text
    finally:
        srv.load_model_weights = orig_load
    assert srv.MODEL_VERSION == "v1.7"
    assert srv.global_step == canon_step_before
    assert torch.equal(srv.global_weights, canon_w_before)
    assert srv.CANARY_RT.registry.get_track("v1.8-cand1").status == "active"

    # Record expected canary weights on disk before promotion.
    promoted_expected_w = torch.from_numpy(np.fromfile(srv.CANARY_RT.model_file("v1.8-cand1"), dtype="<f4").copy())

    # 8. Promote v1.8-cand1 -> CANONICAL!
    r_prom = client.post("/api/admin/canary/promote", headers=admin_hdr, json={
        "trackId": "v1.8-cand1", "pushHf": False, "retireOtherCanaries": True,
    })
    assert r_prom.status_code == 200, r_prom.text
    pj = r_prom.json()
    assert pj["status"] == "promoted"
    assert pj["modelVersion"] == "v1.8"
    assert srv.MODEL_VERSION == "v1.8"
    assert srv.global_step == 1
    assert abs(srv.FL_CONFIG["SERVER_LR"] - 0.55) < 1e-9
    assert abs(srv.CROWDGPT_OUTER_MOMENTUM - 0.65) < 1e-9
    assert srv.PUB.resolver is not None
    assert torch.equal(srv.global_weights, promoted_expected_w)

    # canonical_override.json persisted on disk so restarts boot straight into v1.8!
    ov = CANARY.load_canonical_override(srv.CANARY_ROOT)
    assert ov is not None and ov.track_id == "v1.8-cand1" and ov.model_version == "v1.8"
    assert abs(ov.server_lr - 0.55) < 1e-9
    assert abs(ov.outer_momentum - 0.65) < 1e-9

    # Legacy v1.7-only client now gets HTTP 426 requiring v1.8!
    r_426 = client.get("/fl/task?format=bf16&skip_weights=true", headers=_hdr("u_v17", "v1.6,v1.7"))
    assert r_426.status_code == 426, f"expected 426, got {r_426.status_code}: {r_426.text}"
    assert r_426.headers.get("X-Required-Model-Version") == "v1.8"

    # v1.8 client now lands directly on canonical v1.8!
    r_v18_rs = client.get("/fl/round_status", headers=_hdr("u_vet1", "v1.6,v1.7,v1.8"))
    assert r_v18_rs.status_code == 200
    assert r_v18_rs.json()["modelVersion"] == "v1.8"
    assert not r_v18_rs.json().get("canary")

    print("E2E_CANARY_OK")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
'''
        env = dict(os.environ)
        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"Subprocess E2E failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("E2E_CANARY_OK", proc.stdout)

    def test_promoted_canonical_override_survives_process_restart_with_wsd_and_zero_engram(self):
        script = r'''
import importlib.util, json, os, shutil, tempfile
from pathlib import Path
import numpy as np
import torch

tmp = Path(tempfile.mkdtemp(prefix="canary_restart_"))
try:
    canary_root = tmp / "runs" / "canary"
    track_dir = canary_root / "tracks" / "v1.8-win"
    ckpt_dir = track_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True)
    (track_dir / "data").mkdir(parents=True)

    from crowdgpt_server import canary as CANARY
    from crowdgpt_server import token_wsd
    cfg = {
        "modelVersion": "v1.8", "architecture": "CrowdV18",
        "vocabSize": 256, "dim": 32, "nLayers": 4,
        "numEntryLayers": 1, "numCoreLayers": 2, "numExitLayers": 1,
        "numLoops": 2, "maxLoops": 2, "effectiveLayers": 6,
        "nHeads": 2, "nKvHeads": 1, "headDim": 16,
        "maxSeqLen": 64, "mlpHidden": 64,
        "qkNorm": True, "useLoopFilm": True, "useValueResidual": True,
        "useDeltanet": True, "deltanetFullEvery": 4,
        "mtpWeight": 0.2, "weightTying": True,
        "engramBuckets": 0, "engramDim": 0,
    }
    ov = CANARY.CanonicalOverride(
        track_id="v1.8-win",
        model_version="v1.8",
        model_config=cfg,
        state_dir=str(track_dir),
        hf_repo_id="CrowdGPT/Crowd-v1.8-win",
        dataset_repo_id="CrowdGPT/CrowdGPT-v2-600B",
        target_lr=0.0005,
        target_warmup_steps=12,
        target_local_steps=400,
        target_batch_size=4,
        target_accum_steps=16,
        server_lr=0.6,
        outer_momentum=0.7,
        wte_outer_momentum=0.1,
        online_step_tokens=50_000_000,
    )
    CANARY.save_canonical_override(canary_root, ov)

    os.environ["CROWDGPT_HOME"] = str(tmp)
    os.environ["CROWDGPT_ADMIN_SECRET"] = "secret"
    os.environ["CROWDGPT_MODEL_VERSION"] = "v1.7"  # stale env var must be overridden by persisted promotion!
    os.environ["CROWDGPT_WSD"] = "1"
    os.environ["CROWDGPT_DATASET_REFRESH_S"] = "0"
    os.environ["HF_TOKEN"] = ""

    from crowdgpt_server import server as srv
    assert srv.MODEL_VERSION == "v1.8", srv.MODEL_VERSION
    assert srv.HF_REPO_ID == "CrowdGPT/Crowd-v1.8-win", srv.HF_REPO_ID
    assert srv.STATE_DIR.resolve() == track_dir.resolve(), srv.STATE_DIR
    assert abs(srv.CROSS_CHECK["TARGET_LR"] - 0.0005) < 1e-9
    assert srv.CROSS_CHECK["TARGET_WARMUP_STEPS"] == 12
    assert srv.CROSS_CHECK["TARGET_LOCAL_STEPS"] == 400
    assert srv.CROSS_CHECK["TARGET_BATCH_SIZE"] == 4
    assert srv.CROSS_CHECK["TARGET_ACCUM_STEPS"] == 16
    assert abs(srv.FL_CONFIG["SERVER_LR"] - 0.6) < 1e-9
    assert abs(srv.CROWDGPT_OUTER_MOMENTUM - 0.7) < 1e-9
    assert abs(srv.CROWDGPT_WTE_OUTER_MOMENTUM - 0.1) < 1e-9
    assert srv.ONLINE_STEP_TOKENS == 50_000_000
    assert srv.UNIFIED_POOL is True
    assert srv.ENG_PARAMS == 0
    assert srv.CANARY_RT.registry.enabled is False
    assert srv.WSD is not None and srv.WSD.enabled is True

    # Write model_latest.bin (NO engram_latest.bin because ENG_PARAMS==0!) and verify WSD + engram load succeed!
    mpath = ckpt_dir / "model_latest.bin"
    torch.ones(srv.MODEL_SIZE, dtype=torch.float32).numpy().astype("<f4").tofile(mpath)
    srv.global_step = 5
    srv._wsd_progress = token_wsd.Progress(tokens=1_234_567, since_step=0)
    srv._record_wsd_checkpoint()
    srv._wsd_progress = token_wsd.Progress()
    srv._load_wsd_checkpoint()
    assert srv._wsd_progress == token_wsd.Progress(tokens=1_234_567, since_step=0)
    assert srv.load_engram_weights() is True
    assert srv.global_engram_weights.numel() == 0
    assert srv._required_hf_weight_files() == ["model_bf16.safetensors"]

    # Verify tools/eval_service.py allows canary/promoted checkpoint paths while rejecting registry.json!
    repo_root = Path(srv.__file__).resolve().parents[2]
    spec = importlib.util.spec_from_file_location("eval_svc_canary_test", repo_root / "tools" / "eval_service.py")
    ev_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ev_mod)
    resolved = ev_mod._resolve_checkpoint_path(str(mpath))
    assert os.path.normcase(resolved) == os.path.normcase(os.path.realpath(str(mpath)))
    reg_path = canary_root / "registry.json"
    reg_path.write_text("{}", encoding="utf-8")
    try:
        ev_mod._resolve_checkpoint_path(str(reg_path))
        raise AssertionError("eval_service must reject canary registry.json!")
    except ev_mod.HTTPException as exc:
        assert exc.status_code == 400

    print("RESTART_OVERRIDE_OK")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
'''
        env = dict(os.environ)
        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"Restart override test failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("RESTART_OVERRIDE_OK", proc.stdout)

    def test_review_hardening_invariants_in_isolated_server(self):
        """Regression suite for H1/H2/H3/H4/M1/M2/L3/L5/L6 invariants in a fresh isolated server."""
        script = r'''
import os, shutil, tempfile, time
from pathlib import Path
from unittest import mock

tmp = Path(tempfile.mkdtemp(prefix="canary_hardening_"))
try:
    os.environ["CROWDGPT_HOME"] = str(tmp)
    os.environ["CROWDGPT_ADMIN_SECRET"] = "test-admin-secret"
    os.environ["CROWDGPT_MODEL_VERSION"] = "v1.7"
    os.environ["CROWDGPT_FALLBACK_CHUNKS"] = "8"
    os.environ["CROWDGPT_DATASET_REFRESH_S"] = "0"
    os.environ["HF_TOKEN"] = ""
    os.environ.pop("CROWDGPT_CANARY_ENABLED", None)

    from fastapi.testclient import TestClient
    from crowdgpt_server import server as srv

    tiny_v17 = dict(srv.MODEL_PRESETS["v1.7"])
    tiny_v17.update({
        "vocabSize": 256, "dim": 32, "mlpHidden": 64,
        "nHeads": 2, "nKvHeads": 1, "headDim": 16,
        "numEntryLayers": 1, "numCoreLayers": 2, "numExitLayers": 1,
        "numLoops": 2, "maxLoops": 2, "effectiveLayers": 6,
        "maxSeqLen": 64, "engramBuckets": 32, "engramDim": 16,
    })
    srv.MODEL_PRESETS["v1.7"] = dict(tiny_v17)
    srv.MODEL_CONFIG = dict(tiny_v17)
    srv.MODEL_SIZE = srv.calculate_model_size(tiny_v17)
    srv.ENG_NUM_BUCKETS = 32
    srv.ENG_DIM = 16
    srv.ENG_PARAMS = 32 * 16
    srv.USE_SPK3 = False
    srv.dataset_info.update({"initialized": True, "totalChunks": 8, "validChunkIndices": list(range(8))})
    srv.data_position.update({"permutation": list(range(8)), "permutationPos": 0, "currentChunkIdx": 0, "epoch": 0})
    srv.initialize_model()
    srv.save_latest_checkpoint()

    client = TestClient(srv.app)
    admin_hdr = {"X-Admin-Secret": "test-admin-secret"}

    # H1: Newly registered user (no consecutive_valid key) must NOT graduate canonical effective_streak from canary solo work.
    uid_new = "new-canary-user"
    with srv.users_lock:
        srv.users_db["users"][uid_new] = {
            "uuid": uid_new, "username": "newbie", "username_lower": "newbie",
            "stats": {"contributions": 0, "totalTokens": 0, "totalSteps": 0},
        }
    host = srv._CanaryHost()
    for _ in range(6):
        host.credit_user_submission(uid_new, f"user:{uid_new}", 1_000_000, 10, True)
    with srv.users_lock:
        st_new = dict(srv.users_db["users"][uid_new]["stats"])
    assert st_new["contributions"] == 6, st_new
    assert st_new["canary_contributions"] == 6, st_new
    assert st_new["consecutive_valid"] == 0, st_new
    assert srv.ADAPTIVE_POLICY.effective_streak(st_new) == 0

    # M1/L6: Reject engramBuckets > 0 with engramDim <= 0 and useSpk3 with wrong sparse frac.
    r_bad_eng = client.post("/api/admin/canary/tracks", headers=admin_hdr, json={
        "trackId": "v1.8-badeng",
        "modelVersion": "v1.8",
        "basePreset": "v1.7",
        "modelConfig": {"architecture": "CrowdV18", "engramBuckets": 100, "engramDim": 0},
        "hfRepoId": "CrowdGPT/Crowd-v1.8-badeng",
    })
    assert r_bad_eng.status_code == 400, r_bad_eng.text
    with mock.patch.object(srv, "CLIENT_SPARSE_FRAC", 0.125):
        r_bad_spk3 = client.post("/api/admin/canary/tracks", headers=admin_hdr, json={
            "trackId": "v1.8-badspk3",
            "modelVersion": "v1.8",
            "basePreset": "v1.7",
            "modelSize": srv.spk3.MODEL,
            "useSpk3": True,
            "hfRepoId": "CrowdGPT/Crowd-v1.8-badspk3",
        })
        assert r_bad_spk3.status_code == 400, r_bad_spk3.text

    # Create valid v1.8 track and verify modelConfig.modelVersion was updated from v1.7 preset -> v1.8.
    srv.CANARY_RT.registry.set_enabled(True)
    r_tr = client.post("/api/admin/canary/tracks", headers=admin_hdr, json={
        "trackId": "v1.8-fence",
        "modelVersion": "v1.8",
        "basePreset": "v1.7",
        "modelConfig": {"architecture": "CrowdV18"},
        "hfRepoId": "CrowdGPT/Crowd-v1.8-fence",
        "trafficShare": 0.1,
        "status": "active",
    })
    assert r_tr.status_code == 200, r_tr.text
    tr_obj = srv.CANARY_RT.registry.get_track("v1.8-fence")
    assert tr_obj.model_config.get("modelVersion") == "v1.8", tr_obj.model_config

    # L5: Non-dict JSON bodies on PATCH/promote must return HTTP 400 (not 500).
    assert client.patch("/api/admin/canary/tracks/v1.8-fence", headers=admin_hdr, json=["bad"]).status_code == 400
    assert client.post("/api/admin/canary/promote", headers=admin_hdr, json=["bad"]).status_code == 400

    # M2: Expired cached canary task must be replaced rather than re-served before maintenance_tick.
    uid_vet = "vet-exp"
    tok_vet = "tok_vet_exp"
    with srv.users_lock:
        srv.users_db["users"][uid_vet] = {
            "uuid": uid_vet, "username": "vetexp", "username_lower": "vetexp",
            "stats": {"contributions": 20, "consecutive_valid": 20, "byzantine_flags": 0, "totalTokens": 0, "totalSteps": 0},
        }
        srv.users_db["tokens"][srv._session_key(tok_vet)] = uid_vet
    assert client.post(f"/api/admin/canary/pin?target={uid_vet}&track_id=v1.8-fence", headers=admin_hdr).status_code == 200
    hdrs = {
        "Authorization": f"Bearer {tok_vet}",
        "X-Client-Device": "gpu-exp",
        "X-Client-Version": "2.99.0",
        "X-Client-Model-Versions": "v1.6,v1.7,v1.8",
    }
    rs = client.get("/fl/round_status", headers=hdrs).json()
    assert rs.get("canary") is True and rs.get("canaryTrackId") == "v1.8-fence", rs
    import json, struct
    def _parse_task(resp):
        assert resp.status_code == 200, resp.text
        if "application/json" in (resp.headers.get("content-type") or ""):
            return resp.json()
        ml = struct.unpack("<I", resp.content[:4])[0]
        return json.loads(resp.content[4:4 + ml].decode("utf-8"))

    t1 = _parse_task(client.get("/fl/task?metadata_only=true", headers=hdrs))
    tid1 = t1["taskId"]
    with srv.CANARY_RT._lock:
        srv.CANARY_RT._active_tasks[tid1]["expiresAtS"] = time.time() - 5.0
    t2 = _parse_task(client.get("/fl/task?metadata_only=true", headers=hdrs))
    assert t2["taskId"] != tid1, f"Expired canary task {tid1} was re-served!"

    # H3: Held canary HF upload lock must block promote_track (409) and abort promotion cleanly.
    hf_lk = srv.CANARY_RT._hf_lock_for("v1.8-fence")
    hf_lk.acquire()
    try:
        r_busy = client.post("/api/admin/canary/promote", headers=admin_hdr, json={"trackId": "v1.8-fence", "pushHf": False})
        assert r_busy.status_code == 409, r_busy.text
        assert srv.CANARY_RT.registry.get_track("v1.8-fence").status == "active"
    finally:
        hf_lk.release()

    # H4: Outgoing flush failure must abort promotion (503) BEFORE dropping global_weights.
    with mock.patch.object(srv, "save_latest_checkpoint", return_value=False):
        r_flush_fail = client.post("/api/admin/canary/promote", headers=admin_hdr, json={"trackId": "v1.8-fence", "pushHf": False})
        assert r_flush_fail.status_code == 503, r_flush_fail.text
        assert srv.global_weights is not None

    # H2 & H4: Seed outgoing aux budget + HF failure backoff, promote, and verify clean reset + persisted dataset_info.json.
    srv.aux_dataset_stats.update({"totalTokensTrained": 10_000_000_000, "epochsCompleted": 1})
    srv._HF_UPLOAD_STATE.update({"consecutive_failures": 4, "last_error": "old-boom", "last_attempt_at": 12345.0})
    srv._last_periodic_hf_attempt = 12345.0
    r_ok = client.post("/api/admin/canary/promote", headers=admin_hdr, json={"trackId": "v1.8-fence", "pushHf": False})
    assert r_ok.status_code == 200, r_ok.text
    assert srv.aux_dataset_stats["totalTokensTrained"] == 0, srv.aux_dataset_stats
    assert srv._HF_UPLOAD_STATE["consecutive_failures"] == 0, srv._HF_UPLOAD_STATE
    assert srv._HF_UPLOAD_STATE["last_error"] is None
    assert srv._last_periodic_hf_attempt == 0.0
    assert srv.DATASET_CACHE_FILE.exists(), "dataset_info.json must be persisted on promotion"

    # L3: Public /api/canary/status must NOT expose previous.stateDir, while admin status retains it.
    pub = client.get("/api/canary/status").json()
    assert pub["promotionHistory"]
    assert "stateDir" not in pub["promotionHistory"][-1].get("previous", {}), pub["promotionHistory"][-1]
    adm = client.get("/api/admin/canary", headers=admin_hdr).json()
    assert "stateDir" in adm["promotionHistory"][-1].get("previous", {}), adm["promotionHistory"][-1]

    # L2: _disk_report exposes canaryGB.
    rep = srv._disk_report()
    assert "canaryGB" in rep

    print("HARDENING_OK")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
'''
        env = dict(os.environ)
        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"Hardening test failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("HARDENING_OK", proc.stdout)

    def test_v18_canary_track_e2e_preset_mla_and_promotion(self):
        """E2E: basePreset='v1.8' creation, engram std=0.01, per-track atomic MLA, PATCH, and promotion."""
        script = r'''
import json, os, shutil, struct, tempfile
from pathlib import Path
import numpy as np
import torch

tmp = Path(tempfile.mkdtemp(prefix="canary_v18_e2e_"))
try:
    os.environ["CROWDGPT_HOME"] = str(tmp)
    os.environ["CROWDGPT_ADMIN_SECRET"] = "test-admin-secret"
    os.environ["CROWDGPT_MODEL_VERSION"] = "v1.7"
    os.environ["CROWDGPT_FALLBACK_CHUNKS"] = "8"
    os.environ["CROWDGPT_DATASET_REFRESH_S"] = "0"
    os.environ["HF_TOKEN"] = ""
    os.environ["CROWDGPT_CANARY_ENABLED"] = "1"

    from fastapi.testclient import TestClient
    from crowdgpt_server import server as srv

    # Production v1.8 preset check BEFORE shrinking for fast E2E
    assert srv.calculate_model_size(srv.MODEL_PRESETS["v1.8"]) == 657_959_004
    host = srv._CanaryHost()
    assert host.is_v17_like_config(srv.MODEL_PRESETS["v1.8"]) is True

    tiny_v17 = dict(srv.MODEL_PRESETS["v1.7"])
    tiny_v17.update({
        "vocabSize": 128, "dim": 32, "mlpHidden": 64,
        "nHeads": 4, "nKvHeads": 2, "headDim": 8,
        "numEntryLayers": 2, "numCoreLayers": 4, "numExitLayers": 2,
        "numLoops": 2, "maxLoops": 2, "effectiveLayers": 12,
        "maxSeqLen": 64, "engramBuckets": 64, "engramDim": 16,
    })
    tiny_v18 = dict(srv.MODEL_PRESETS["v1.8"])
    tiny_v18.update({
        "vocabSize": 128, "dim": 32, "mlpHidden": 64,
        "mlpEntryWidths": [64, 48], "mlpCoreWidths": [80, 80, 80, 80], "mlpExitWidths": [48, 64],
        "nHeads": 4, "nKvHeads": 2, "headDim": 8,
        "numEntryLayers": 2, "numCoreLayers": 4, "numExitLayers": 2,
        "numLoops": 2, "maxLoops": 2, "effectiveLayers": 12,
        "maxSeqLen": 64, "engramBuckets": 64, "engramDim": 16,
    })
    srv.MODEL_PRESETS["v1.7"] = dict(tiny_v17)
    srv.MODEL_PRESETS["v1.8"] = dict(tiny_v18)
    srv.MODEL_CONFIG = dict(tiny_v17)
    srv.MODEL_SIZE = srv.calculate_model_size(tiny_v17)
    srv.ENG_NUM_BUCKETS = 64
    srv.ENG_DIM = 16
    srv.ENG_PARAMS = 64 * 16
    srv.USE_SPK3 = False
    srv.dataset_info.update({"initialized": True, "totalChunks": 8, "validChunkIndices": list(range(8))})
    srv.data_position.update({"permutation": list(range(8)), "permutationPos": 0, "currentChunkIdx": 0, "epoch": 0})
    srv.initialize_model()
    srv.save_latest_checkpoint()

    client = TestClient(srv.app)
    admin_hdr = {"X-Admin-Secret": "test-admin-secret"}

    r_tr = client.post("/api/admin/canary/tracks", headers=admin_hdr, json={
        "trackId": "v1.8-cand1",
        "modelVersion": "v1.8",
        "basePreset": "v1.8",
        "hfRepoId": "CrowdGPT/Crowd-v1.8-cand1-test",
        "trafficShare": 0.1,
        "status": "active",
    })
    assert r_tr.status_code == 200, r_tr.text
    summary = r_tr.json()
    assert summary["architecture"] == "CrowdV18", summary
    assert summary["outerMlaAlpha"] == 0.9, summary
    assert summary["modelSize"] == srv.calculate_model_size(tiny_v18), summary

    # Verify Engram initialized with std ~ 0.01 (not 0.02!) via _is_v17_family_config
    epath = srv.CANARY_RT.engram_file("v1.8-cand1")
    e_arr = np.fromfile(epath, dtype="<f4")
    e_std = float(np.std(e_arr))
    assert 0.007 < e_std < 0.013, f"Expected v1.8 engram std ~0.01, got {e_std:.5f}"

    # Verify two queued delta aggregations commit outer_mla_prev.f32 with populated=True
    tr = srv.CANARY_RT.registry.get_track("v1.8-cand1")
    msize = int(tr.model_size)
    for step in range(2):
        d = (torch.randn(msize, dtype=torch.float32) * 0.005).to(torch.bfloat16).float()
        dp = srv.CANARY_RT.pending_deltas_dir("v1.8-cand1") / f"d_{step}.bin"
        meta = {"tokensProcessed": 5000, "delta_norm": float(d.norm()), "targetSteps": 10, "targetAccumSteps": 2, "optimizerSteps": 5}
        mb = json.dumps(meta).encode("utf-8")
        with open(dp, "wb") as f:
            f.write(struct.pack("<I", len(mb)))
            f.write(mb)
            f.write(d.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
        with srv.CANARY_RT._lock:
            srv.CANARY_RT._queued_deltas["v1.8-cand1"].append({
                "path": str(dp), "meta": meta, "tokens": 5000, "opt_steps": 5, "base_step": step,
            })
        res = srv.CANARY_RT.apply_queued_deltas("v1.8-cand1", force=True)
        assert res["applied"] is True, res

    mla_path = srv.CANARY_RT.mla_file("v1.8-cand1")
    mom_path = srv.CANARY_RT.momentum_file("v1.8-cand1")
    assert mla_path.exists() and mla_path.stat().st_size == msize * 4
    assert mom_path.exists() and mom_path.stat().st_size == msize * 4
    mla_meta = json.loads(mla_path.with_suffix(".meta.json").read_text(encoding="utf-8"))
    assert mla_meta.get("populated") is True and abs(mla_meta.get("mla_alpha") - 0.9) < 1e-6

    # Validate bad inputs return HTTP 400 (never 500)
    for bad_payload in (
        {"trackId": "v1.8-bad1", "modelVersion": "v1.8", "basePreset": "v1.8", "outerMlaAlpha": []},
        {"trackId": "v1.8-bad2", "modelVersion": "v1.8", "basePreset": "v1.8", "outerMlaAlpha": True},
        {"trackId": "v1.8-bad3", "modelVersion": "v1.8", "basePreset": "v1.8", "modelConfig": {"deltanetBetaScale": 0.0}},
        {"trackId": "v1.8-bad4", "modelVersion": "v1.8", "basePreset": "v1.8", "modelConfig": {"deltanetConv": 3}},
    ):
        r_bad = client.post("/api/admin/canary/tracks", headers=admin_hdr, json=bad_payload)
        assert r_bad.status_code == 400, (bad_payload, r_bad.status_code, r_bad.text)

    # PATCH outerMlaAlpha clears stale outer_mla_prev.f32 while preserving outer_momentum.f32!
    r_patch = client.patch("/api/admin/canary/tracks/v1.8-cand1", headers=admin_hdr, json={"outerMlaAlpha": 0.75})
    assert r_patch.status_code == 200, r_patch.text
    assert r_patch.json()["outerMlaAlpha"] == 0.75
    assert not mla_path.exists(), "Changing outerMlaAlpha must unlink stale outer_mla_prev.f32"
    assert mom_path.exists(), "Changing outerMlaAlpha alone must preserve outer_momentum.f32"

    # Run one more canary step at alpha=0.75 so outer_mla_prev.f32 is freshly committed BEFORE promotion
    d2 = (torch.randn(msize, dtype=torch.float32) * 0.005).to(torch.bfloat16).float()
    dp2 = srv.CANARY_RT.pending_deltas_dir("v1.8-cand1") / "d_2.bin"
    meta2 = {"tokensProcessed": 5000, "delta_norm": float(d2.norm()), "targetSteps": 10, "targetAccumSteps": 2, "optimizerSteps": 5}
    mb2 = json.dumps(meta2).encode("utf-8")
    with open(dp2, "wb") as f:
        f.write(struct.pack("<I", len(mb2)))
        f.write(mb2)
        f.write(d2.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes())
    with srv.CANARY_RT._lock:
        srv.CANARY_RT._queued_deltas["v1.8-cand1"].append({
            "path": str(dp2), "meta": meta2, "tokens": 5000, "opt_steps": 5, "base_step": 2,
        })
    res2 = srv.CANARY_RT.apply_queued_deltas("v1.8-cand1", force=True)
    assert res2["applied"] is True, res2
    assert mla_path.exists()

    # Set stale env var CROWDGPT_OUTER_MLA_ALPHA=0 before promoting: promoted override MUST win!
    os.environ["CROWDGPT_OUTER_MLA_ALPHA"] = "0"
    r_prom = client.post("/api/admin/canary/promote", headers=admin_hdr, json={"trackId": "v1.8-cand1", "pushHf": False})
    assert r_prom.status_code == 200, r_prom.text
    assert srv.MODEL_VERSION == "v1.8"
    assert srv.MODEL_CONFIG["architecture"] == "CrowdV18"
    assert abs(float(srv.outer_mla_alpha()) - 0.75) < 1e-6, srv.outer_mla_alpha()
    assert srv.OUTER_MLA_PREV_FILE == srv.CHECKPOINT_DIR / "outer_mla_prev.f32"
    assert srv.weight_ema_power_gamma() == 16.97

    # Promoted canonical _outer_mla_prev_buffer() MUST seamlessly reuse canary's committed outer_mla_prev.f32!
    prev_b, stage_b, has_prev, stage_p, _sig = srv._outer_mla_prev_buffer()
    try:
        assert has_prev is True and prev_b is not None, "Promoted canonical failed to reuse canary MLA buffer!"
    finally:
        srv._close_outer_mla_memmap(stage_b)
        srv._close_outer_mla_memmap(prev_b)
        if stage_p is not None and stage_p.exists():
            stage_p.unlink()

    # Canonical /fl/round_status exposes outerMlaAlpha=0.75
    rs_canon = client.get("/fl/round_status").json()
    assert abs(float(rs_canon.get("outerMlaAlpha", -1.0)) - 0.75) < 1e-6, rs_canon

    # H2 check: weight_ema_power_gamma keys on architecture, not exact MODEL_VERSION == "v1.8"
    srv.MODEL_VERSION = "v1.8-cand1"
    assert srv.weight_ema_power_gamma() == 16.97
    srv.MODEL_CONFIG = dict(tiny_v17, modelVersion="v1.8")
    srv.MODEL_VERSION = "v1.8"
    assert srv.weight_ema_power_gamma() == 64.0

    print("V18_CANARY_E2E_OK")
finally:
    shutil.rmtree(tmp, ignore_errors=True)
'''
        env = dict(os.environ)
        repo_src = str(Path(__file__).resolve().parents[1] / "src")
        env["PYTHONPATH"] = repo_src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
        proc = subprocess.run(
            [sys.executable, "-c", script],
            env=env, capture_output=True, text=True, timeout=120,
        )
        self.assertEqual(
            proc.returncode, 0,
            f"v1.8 Canary E2E test failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
        )
        self.assertIn("V18_CANARY_E2E_OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
