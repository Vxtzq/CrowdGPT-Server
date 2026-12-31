"""Tests for BOINC-style adaptive replication, prior-work seeding, and CPU solo guardrails."""
from __future__ import annotations

import json
import math
import os
import sqlite3
import struct
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from crowdgpt_server import adaptive_replication as AR
from crowdgpt_server import krum_stream as K
from crowdgpt_server.orchestrator.scheduling import SchedulingService
from crowdgpt_server.orchestrator.state import StateStore
from crowdgpt_server.orchestrator.submission import SubmissionService
from crowdgpt_server.orchestrator.verification import VerificationService


def _write_dense_delta(path: Path, vec: torch.Tensor, meta: dict) -> Path:
    meta_bytes = json.dumps(meta).encode("utf-8")
    bf16_raw = vec.to(torch.bfloat16).contiguous().view(torch.uint16).numpy().tobytes()
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        f.write(bf16_raw)
    return path


def _write_spk1_delta(path: Path, indices: list[int], values: list[float],
                      model_size: int, meta: dict) -> Path:
    idx_arr = np.asarray(indices, dtype="<u4")
    val_arr = torch.tensor(values, dtype=torch.bfloat16).view(torch.uint16).numpy()
    block = (K.SPARSE_MAGIC
             + struct.pack("<II", int(idx_arr.size), int(model_size))
             + idx_arr.tobytes()
             + val_arr.tobytes())
    full_meta = {**meta, "baseCodec": "sparse", "baseBytes": len(block)}
    meta_bytes = json.dumps(full_meta).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        f.write(block)
    return path


class AdaptiveReplicationPolicyTests(unittest.TestCase):
    def test_pairing_rate_curve_and_flag_penalty(self):
        # Below min_streak -> always 100% paired.
        for k in range(5):
            self.assertEqual(AR.pairing_rate(k, min_streak=5, min_rate=0.10), 1.0)
        # Smooth harmonic decay once k >= min_streak.
        self.assertAlmostEqual(AR.pairing_rate(5, min_streak=5, min_rate=0.10), 5.0 / 6.0)
        self.assertAlmostEqual(AR.pairing_rate(9, min_streak=5, min_rate=0.10), 0.50)
        self.assertAlmostEqual(AR.pairing_rate(24, min_streak=5, min_rate=0.10), 0.20)
        # Hits the 10% spot-check floor at k=49 and stays there.
        self.assertAlmostEqual(AR.pairing_rate(49, min_streak=5, min_rate=0.10), 0.10)
        self.assertAlmostEqual(AR.pairing_rate(500, min_streak=5, min_rate=0.10), 0.10)
        # Historical Byzantine flag doubles required clean streak.
        self.assertEqual(AR.pairing_rate(9, min_streak=5, min_rate=0.10, byzantine_flags=1), 1.0)
        self.assertAlmostEqual(AR.pairing_rate(10, min_streak=5, min_rate=0.10, byzantine_flags=1), 10.0 / 11.0)

    def test_prior_work_seeding_accounts_for_verified_contributions_only(self):
        # Existing veteran in users.json (no consecutive_valid key yet) gets immediate credit.
        veteran = {"contributions": 20, "totalTokens": 500_000_000, "byzantine_flags": 0}
        self.assertEqual(AR.effective_streak(veteran), 20)
        self.assertAlmostEqual(AR.pairing_rate(AR.effective_streak(veteran), min_rate=0.10), 5.0 / 21.0)

        # Heavy veteran immediately reaches the 10% spot-check floor.
        heavy = {"contributions": 60, "byzantine_flags": 0}
        self.assertEqual(AR.effective_streak(heavy), 60)
        self.assertAlmostEqual(AR.pairing_rate(AR.effective_streak(heavy), min_rate=0.10), 0.10)

        # Verified orchestrator submissions can also seed when users.json has fewer.
        self.assertEqual(AR.effective_streak({"contributions": 2, "byzantine_flags": 0},
                                             verified_submissions=12), 12)

        # Unverified totalTokens alone MUST NOT grant streak credit.
        unverified = {"contributions": 0, "totalTokens": 999_999_999, "byzantine_flags": 0}
        self.assertEqual(AR.effective_streak(unverified), 0)

        # Account with any historical byzantine flag starts at 0 and must earn a fresh streak.
        flagged = {"contributions": 50, "byzantine_flags": 1}
        self.assertEqual(AR.effective_streak(flagged, verified_submissions=50), 0)

        # Once consecutive_valid is explicitly tracked, it overrides legacy contributions.
        tracked = {"contributions": 50, "consecutive_valid": 3, "byzantine_flags": 0}
        self.assertEqual(AR.effective_streak(tracked, verified_submissions=50), 3)

    def test_solo_pass_does_not_inflate_streak_for_seeded_veteran(self):
        stats = {"contributions": 10, "byzantine_flags": 0}
        streak = AR.record_solo_pass(stats)
        stats["contributions"] += 1
        self.assertEqual(streak, 10)
        self.assertEqual(stats["consecutive_valid"], 10)
        self.assertEqual(stats["adaptive_solo_accepted"], 1)
        # Subsequent effective_streak stays 10 despite contributions growing to 11.
        self.assertEqual(AR.effective_streak(stats), 10)

    def test_sticky_spot_check_cannot_be_dodged_by_repolling(self):
        cfg = AR.AdaptiveConfig(enabled=True, min_streak=5, min_rate=0.10)
        stats = {"contributions": 50, "byzantine_flags": 0}

        # Roll lands inside the 10% spot-check band (0.05 < 0.10).
        mode, info = AR.decide_assignment(stats, cfg, rand=lambda: 0.05)
        self.assertEqual(mode, "pair")
        self.assertEqual(info["reason"], "spot_check")
        self.assertTrue(info["changed"])
        self.assertTrue(stats["adaptive_must_pair"])

        # Re-polling even with high random draws stays stuck on "pair".
        for _ in range(5):
            mode2, info2 = AR.decide_assignment(stats, cfg, rand=lambda: 0.99)
            self.assertEqual(mode2, "pair")
            self.assertEqual(info2["reason"], "sticky_audit")
            self.assertFalse(info2["changed"])

        # Passing the paired cross-check clears the sticky audit and advances streak 50 -> 51.
        new_streak = AR.record_paired_pass(stats)
        self.assertEqual(new_streak, 51)
        self.assertFalse(stats["adaptive_must_pair"])

        # Now a high roll grants solo, and sticks until consumed on pool activation.
        mode3, info3 = AR.decide_assignment(stats, cfg, rand=lambda: 0.50)
        self.assertEqual(mode3, "solo")
        self.assertEqual(info3["reason"], "adaptive_solo")
        mode4, info4 = AR.decide_assignment(stats, cfg, rand=lambda: 0.01)
        self.assertEqual(mode4, "solo")
        self.assertEqual(info4["reason"], "sticky_solo")
        self.assertTrue(AR.consume_solo_grant(stats))
        self.assertFalse(AR.consume_solo_grant(stats))

    def test_n2_mismatch_anti_griefing_and_violation_reset(self):
        stats = {"contributions": 40, "byzantine_flags": 0}

        # First ambiguous n=2 mismatch: preserves streak, requires 1 paired re-check.
        r1 = AR.record_paired_n2_mismatch(stats)
        self.assertFalse(r1["reset"])
        self.assertEqual(r1["streak"], 40)
        self.assertTrue(stats["adaptive_must_pair"])
        self.assertTrue(stats["adaptive_n2_mismatch_pending"])

        # Passing that paired re-check preserves the streak and clears the warning.
        self.assertEqual(AR.record_paired_pass(stats), 41)
        self.assertFalse(stats["adaptive_n2_mismatch_pending"])
        self.assertFalse(stats["adaptive_must_pair"])

        # Two consecutive n=2 mismatches reset the streak to 0.
        AR.record_paired_n2_mismatch(stats)
        r2 = AR.record_paired_n2_mismatch(stats)
        self.assertTrue(r2["reset"])
        self.assertEqual(r2["streak"], 0)
        self.assertTrue(stats["adaptive_must_pair"])

        # Confirmed fault resets streak immediately.
        stats["consecutive_valid"] = 30
        AR.record_violation(stats, "adaptive_solo:fleet_cos_low")
        self.assertEqual(stats["consecutive_valid"], 0)
        self.assertTrue(stats["adaptive_must_pair"])

    def test_cold_reference_hands_out_pairs_only(self):
        cfg = AR.AdaptiveConfig(enabled=True, min_streak=5, min_rate=0.10, min_ref_pools=2)
        stats = {"consecutive_valid": 200, "byzantine_flags": 0}
        for count in (0, 1):
            mode, info = AR.decide_assignment(dict(stats), cfg, rand=lambda: 0.99, ref_count=count)
            self.assertEqual((mode, info["reason"]), ("pair", "cold_start"))
        granted = dict(stats, adaptive_solo_granted=True)
        self.assertEqual(AR.decide_assignment(granted, cfg, rand=lambda: 0.99, ref_count=0)[0], "pair")
        self.assertTrue(granted["adaptive_solo_granted"])
        self.assertEqual(AR.decide_assignment(dict(stats), cfg, rand=lambda: 0.99, ref_count=2)[0], "solo")

    def test_pinned_streak_is_not_seeded_from_contributions(self):
        former_power = {"contributions": 40, "byzantine_flags": 0, "consecutive_valid": 0}
        self.assertEqual(AR.effective_streak(former_power), 0)
        cfg = AR.AdaptiveConfig(enabled=True, min_streak=5, min_rate=0.10, min_ref_pools=2)
        self.assertEqual(AR.decide_assignment(former_power, cfg, rand=lambda: 0.99, ref_count=10)[0], "pair")

    def test_paired_ref_stats_and_evaluate_solo_stats(self):
        cfg = AR.AdaptiveConfig(
            enabled=True, min_ref_pools=2, max_norm_ratio=4.0,
            min_profile_cos=0.70, min_fleet_cos=-0.02, max_fleet_cos=0.95,
        )
        ref = AR.PairedRefStats(model_size=1024, max_entries=16, profile_bands=16)
        base_profile = [1.0 + 0.1 * (i % 4) for i in range(16)]

        # Cold start (< min_ref_pools): nothing to compare with, so the delta is dropped without
        # counting against the account. Anti-aligned and replay are still flagged as such.
        v_cold = AR.evaluate_solo_stats(norm=10.0, opt_steps=100, band_norms=base_profile,
                                        fleet_cos=0.05, ref_stats=ref, cfg=cfg)
        self.assertFalse(v_cold["accepted"])
        self.assertEqual(v_cold["reason"], "cold_start")
        self.assertFalse(v_cold["penalize"])
        v_nofleet = AR.evaluate_solo_stats(norm=10.0, opt_steps=100, band_norms=base_profile,
                                           fleet_cos=None, ref_stats=ref, cfg=cfg)
        self.assertFalse(v_nofleet["accepted"])

        v_inv = AR.evaluate_solo_stats(norm=10.0, opt_steps=100, band_norms=base_profile,
                                       fleet_cos=-0.25, ref_stats=ref, cfg=cfg)
        self.assertFalse(v_inv["accepted"])
        self.assertEqual(v_inv["reason"], "fleet_cos_low")

        v_rep = AR.evaluate_solo_stats(norm=10.0, opt_steps=100, band_norms=base_profile,
                                       fleet_cos=0.99, ref_stats=ref, cfg=cfg)
        self.assertFalse(v_rep["accepted"])
        self.assertEqual(v_rep["reason"], "fleet_cos_replay")

        # Populate 2 paired reference pools (rate = 10 / sqrt(100) = 1.0).
        self.assertTrue(ref.record(norm=10.0, opt_steps=100, band_norms=base_profile))
        self.assertTrue(ref.record(norm=10.5, opt_steps=100, band_norms=base_profile))

        # Step-normalized norm: 2x raw norm over 4x steps has identical rate -> accepted.
        v_ok = AR.evaluate_solo_stats(norm=20.0, opt_steps=400, band_norms=base_profile,
                                      fleet_cos=0.04, ref_stats=ref, cfg=cfg)
        self.assertTrue(v_ok["accepted"])
        self.assertEqual(v_ok["reason"], "ok")

        # Wild norm explosion (6x rate) -> rejected.
        v_big = AR.evaluate_solo_stats(norm=60.0, opt_steps=100, band_norms=base_profile,
                                       fleet_cos=0.04, ref_stats=ref, cfg=cfg)
        self.assertFalse(v_big["accepted"])
        self.assertEqual(v_big["reason"], "norm_envelope")

        # Corrupted band profile (all energy jammed into band 0) -> rejected.
        bad_profile = [100.0] + [0.0] * 15
        v_prof = AR.evaluate_solo_stats(norm=10.0, opt_steps=100, band_norms=bad_profile,
                                        fleet_cos=0.04, ref_stats=ref, cfg=cfg)
        self.assertFalse(v_prof["accepted"])
        self.assertEqual(v_prof["reason"], "band_profile")

        # Save/load round-trip and reset on model_size change.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ref.json"
            ref.save(p)
            loaded = AR.PairedRefStats.load(p, model_size=1024)
            self.assertEqual(loaded.count, 2)
            self.assertAlmostEqual(loaded.median_rate(), 1.025, places=4)
            wrong_size = AR.PairedRefStats.load(p, model_size=2048)
            self.assertEqual(wrong_size.count, 0)


class DeltaFingerprintTests(unittest.TestCase):
    def test_fingerprint_dense_and_sparse_with_fleet_ref(self):
        model_size = 64
        vec = torch.zeros(model_size, dtype=torch.float32)
        for b in range(16):
            vec[b * 4] = float(b + 1) * 0.25
        # Outer momentum grad_buf stores -ema(delta), so -ref aligns positively with vec.
        grad_buf = -vec.clone()

        with tempfile.TemporaryDirectory() as tmp:
            dense_path = _write_dense_delta(Path(tmp) / "dense.bin", vec, {"tokensProcessed": 100})
            df_dense = K.open_delta(str(dense_path), model_size)
            fp = K.delta_fingerprint(df_dense, n_bands=16, ref_vec=grad_buf, ref_start=0, ref_sign=-1.0)
            self.assertTrue(fp["finite"])
            self.assertAlmostEqual(fp["norm"], float(torch.linalg.norm(vec.to(torch.bfloat16).float()).item()), places=3)
            self.assertAlmostEqual(fp["fleet_cos"], 1.0, places=3)

            # Inverted delta gives fleet_cos ≈ -1.0.
            inv_path = _write_dense_delta(Path(tmp) / "inv.bin", -vec, {"tokensProcessed": 100})
            fp_inv = K.delta_fingerprint(K.open_delta(str(inv_path), model_size),
                                         n_bands=16, ref_vec=grad_buf, ref_start=0, ref_sign=-1.0)
            self.assertTrue(fp_inv["finite"])
            self.assertAlmostEqual(fp_inv["fleet_cos"], -1.0, places=3)

            # SPK1 sparse delta with decoupled WTE (ref_start=16) computes exact trunk cosine.
            nz = [i for i in range(model_size) if vec[i].item() != 0.0]
            spk_path = _write_spk1_delta(Path(tmp) / "spk1.bin", nz, [vec[i].item() for i in nz],
                                         model_size, {"tokensProcessed": 100})
            grad_buf_trunk = grad_buf.clone()
            grad_buf_trunk[:16] = 0.0
            fp_spk = K.delta_fingerprint(K.open_delta(str(spk_path), model_size),
                                         n_bands=16, ref_vec=grad_buf_trunk, ref_start=16, ref_sign=-1.0)
            self.assertTrue(fp_spk["finite"])
            self.assertAlmostEqual(fp_spk["fleet_cos"], 1.0, places=3)

            # NaN delta is flagged non-finite.
            bad_vec = vec.clone()
            bad_vec[10] = float("nan")
            nan_path = _write_dense_delta(Path(tmp) / "nan.bin", bad_vec, {"tokensProcessed": 100})
            fp_nan = K.delta_fingerprint(K.open_delta(str(nan_path), model_size), n_bands=16)
            self.assertFalse(fp_nan["finite"])


class OrchestratorAdaptivePersistenceTests(unittest.TestCase):
    def test_legacy_pools_migration_and_verified_count(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = Path(tmp) / "orch.sqlite3"
            # Create a legacy pools table without adaptive_solo.
            conn = sqlite3.connect(str(db_path))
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

            store = StateStore(db_path)
            try:
                cols = {r["name"] for r in store.query("PRAGMA table_info(pools)")}
                self.assertIn("adaptive_solo", cols)

                sched = SchedulingService(store)
                sched.create_pool("p_asolo", 1, "user:u1", ("CUDA", 2, "bf16", "adamw8bit"))
                sched.set_pool_status("p_asolo", "training", adaptive_solo=True)
                pv = sched.get_pool("p_asolo")
                self.assertIsNotNone(pv)
                self.assertTrue(pv.adaptive_solo)
                self.assertFalse(pv.power)

                subs = SubmissionService(store)
                ver = VerificationService(store)
                s1, _ = subs.record_submission(client_key="user:u1", round_no=1, content_sha256="sha1",
                                               pool_id="p_pair1", user_uuid="u1", tokens=100)
                s2, _ = subs.record_submission(client_key="user:u1", round_no=1, content_sha256="sha2",
                                               pool_id="p_pair2", user_uuid="u1", tokens=100)
                s3, _ = subs.record_submission(client_key="user:u1", round_no=1, content_sha256="sha3",
                                               pool_id="p_asolo", user_uuid="u1", tokens=100)
                s4, _ = subs.record_submission(client_key="user:u1", round_no=1, content_sha256="sha4",
                                               pool_id="p_bad", user_uuid="u1", tokens=100)
                ver.record(s1.submission_id, "accepted", reason="cross_check_passed")
                ver.record(s2.submission_id, "accepted", reason="cross_check_passed")
                ver.record(s3.submission_id, "accepted", reason="adaptive_solo_passed")
                ver.record(s4.submission_id, "rejected", reason="cross_check_outlier")

                # Only paired cross-check passes count toward verified_count_for_user.
                self.assertEqual(ver.verified_count_for_user("u1"), 2)
            finally:
                store.close()


class ServerAdaptiveIntegrationTests(unittest.TestCase):
    def test_adaptive_solo_check_and_user_streak_feedback(self):
        from crowdgpt_server import server

        model_size = 64
        vec = torch.zeros(model_size, dtype=torch.float32)
        for b in range(16):
            vec[b * 4] = 0.5 + 0.05 * b
        good_norm = float(torch.linalg.norm(vec.to(torch.bfloat16).float()).item())
        good_bands = [float(torch.linalg.norm(vec[b * 4:(b + 1) * 4].to(torch.bfloat16).float()).item())
                      for b in range(16)]
        grad_buf = -vec.clone()

        ref = AR.PairedRefStats(model_size=model_size, max_entries=16, profile_bands=16)
        ref.record(norm=good_norm, opt_steps=100, band_norms=good_bands)
        ref.record(norm=good_norm * 1.02, opt_steps=100, band_norms=good_bands)

        cfg = AR.AdaptiveConfig(
            enabled=True, min_streak=5, min_rate=0.10, solo_weight=0.8,
            max_norm_ratio=4.0, min_profile_cos=0.70, min_fleet_cos=-0.02,
            max_fleet_cos=0.95, min_ref_pools=2,
        )
        fake_users = {
            "users": {
                "vet-1": {
                    "uuid": "vet-1",
                    "username": "veteran",
                    "stats": {"contributions": 50, "byzantine_flags": 0, "totalTokens": 0, "totalSteps": 0},
                }
            },
            "tokens": {},
        }

        with tempfile.TemporaryDirectory() as tmp:
            # 1. Valid solo delta (similar profile + mild positive alignment with fleet velocity, not a replay).
            solo_vec = vec.clone()
            # Perturb slightly so cosine with -grad_buf is ~0.5 (well below 0.95 replay cap, well above -0.02).
            torch.manual_seed(7)
            noise = torch.randn(model_size) * 0.45
            solo_vec = vec * 0.6 + noise * 0.25
            good_path = _write_dense_delta(
                Path(tmp) / "good_solo.bin", solo_vec,
                {"nodeKey": "user:vet-1", "tokensProcessed": 8192, "optimizerSteps": 100},
            )
            pool_ok = {
                "pool_id": "p_solo_ok",
                "clients": ["user:vet-1"],
                "adaptive_solo": True,
                "target_steps": 100,
                "deltas": {"user:vet-1": str(good_path)},
            }

            # 2. Inverted / sign-flipped solo delta -> must be rejected and reset streak.
            bad_path = _write_dense_delta(
                Path(tmp) / "bad_solo.bin", -vec,
                {"nodeKey": "user:vet-1", "tokensProcessed": 8192, "optimizerSteps": 100},
            )
            pool_bad = {
                "pool_id": "p_solo_bad",
                "clients": ["user:vet-1"],
                "adaptive_solo": True,
                "target_steps": 100,
                "deltas": {"user:vet-1": str(bad_path)},
            }

            with (mock.patch.object(server, "MODEL_SIZE", model_size),
                  mock.patch.object(server, "ADAPTIVE_CFG", cfg),
                  mock.patch.object(server, "_ADAPTIVE_REF", ref),
                  mock.patch.object(server, "users_db", fake_users),
                  mock.patch.object(server, "save_users_db", lambda: None),
                  mock.patch.object(server, "_mem_guard", lambda *a, **k: True),
                  mock.patch.object(server, "_verified_orch_submissions", lambda uid: 0),
                  mock.patch.object(server, "_adaptive_fleet_ref", lambda: (grad_buf, 0, None))):
                # Verify solo_vec is accepted and preserves seeded streak=50 without inflating it.
                survivors = server._run_pool_cross_check(pool_ok)
                self.assertEqual(survivors, [(str(good_path), 0.8)])
                st = fake_users["users"]["vet-1"]["stats"]
                self.assertEqual(st["contributions"], 51)
                self.assertEqual(st["consecutive_valid"], 50)
                self.assertEqual(st["adaptive_solo_accepted"], 1)

                # Verify inverted delta is rejected, file removed, streak reset to 0, must_pair forced.
                survivors_bad = server._run_pool_cross_check(pool_bad)
                self.assertIsNone(survivors_bad)
                self.assertEqual(pool_bad["discard_reason"], "adaptive_solo:fleet_cos_low")
                self.assertFalse(bad_path.exists())
                self.assertEqual(st["consecutive_valid"], 0)
                self.assertTrue(st["adaptive_must_pair"])

                # Anonymous client is never eligible for adaptive solo.
                mode_anon, info_anon = server._adaptive_decide_for_client("ip:198.51.100.1")
                self.assertEqual(mode_anon, "pair")
                self.assertEqual(info_anon["reason"], "anonymous")

                # Native precision/optimizer preserved for adaptive_solo pools.
                with mock.patch.object(server, "client_hardware",
                                       {"user:vet-1": {"autocast": "bf16", "optim": "adamw8bit"}}):
                    self.assertEqual(server._pool_target_autocast(pool_ok), "bf16")
                    self.assertEqual(server._pool_target_optimizer(pool_ok), "adamw8bit")

    def test_paired_pass_updates_reference_and_n2_mismatch_anti_griefing(self):
        from crowdgpt_server import server

        model_size = 64
        vec_a = torch.zeros(model_size, dtype=torch.float32)
        for b in range(16):
            vec_a[b * 4] = 0.5 + 0.05 * b
        vec_b = vec_a * 1.01
        ref = AR.PairedRefStats(model_size=model_size, max_entries=16, profile_bands=16)
        cfg = AR.AdaptiveConfig(enabled=True, min_streak=5, min_rate=0.10, min_ref_pools=2)
        fake_users = {
            "users": {
                "vet": {"uuid": "vet", "username": "vet",
                        "stats": {"contributions": 30, "byzantine_flags": 0}},
                "new": {"uuid": "new", "username": "new",
                        "stats": {"contributions": 0, "byzantine_flags": 0}},
            },
            "tokens": {},
        }

        with tempfile.TemporaryDirectory() as tmp:
            p1 = _write_dense_delta(Path(tmp) / "a.bin", vec_a,
                                    {"nodeKey": "user:vet", "tokensProcessed": 8192, "optimizerSteps": 100})
            p2 = _write_dense_delta(Path(tmp) / "b.bin", vec_b,
                                    {"nodeKey": "user:new", "tokensProcessed": 8192, "optimizerSteps": 100})
            pool_pass = {
                "pool_id": "p_pair_pass",
                "clients": ["user:vet", "user:new"],
                "target_steps": 100,
                "deltas": {"user:vet": str(p1), "user:new": str(p2)},
            }

            p3 = _write_dense_delta(Path(tmp) / "m1.bin", vec_a,
                                    {"nodeKey": "user:vet", "tokensProcessed": 8192, "optimizerSteps": 100})
            p4 = _write_dense_delta(Path(tmp) / "m2.bin", -vec_a,
                                    {"nodeKey": "user:new", "tokensProcessed": 8192, "optimizerSteps": 100})
            pool_mismatch_1 = {
                "pool_id": "p_pair_m1",
                "clients": ["user:vet", "user:new"],
                "target_steps": 100,
                "deltas": {"user:vet": str(p3), "user:new": str(p4)},
            }

            p5 = _write_dense_delta(Path(tmp) / "m3.bin", vec_a,
                                    {"nodeKey": "user:vet", "tokensProcessed": 8192, "optimizerSteps": 100})
            p6 = _write_dense_delta(Path(tmp) / "m4.bin", -vec_a,
                                    {"nodeKey": "user:new", "tokensProcessed": 8192, "optimizerSteps": 100})
            pool_mismatch_2 = {
                "pool_id": "p_pair_m2",
                "clients": ["user:vet", "user:new"],
                "target_steps": 100,
                "deltas": {"user:vet": str(p5), "user:new": str(p6)},
            }

            with (mock.patch.object(server, "MODEL_SIZE", model_size),
                  mock.patch.object(server, "ADAPTIVE_CFG", cfg),
                  mock.patch.object(server, "_ADAPTIVE_REF", ref),
                  mock.patch.object(server, "ADAPTIVE_REF_FILE", Path(tmp) / "ref.json"),
                  mock.patch.object(server, "users_db", fake_users),
                  mock.patch.object(server, "save_users_db", lambda: None),
                  mock.patch.object(server, "_mem_guard", lambda *a, **k: True),
                  mock.patch.object(server, "_verified_orch_submissions", lambda uid: 0),
                  mock.patch.object(server, "_cross_check_path", lambda: "legacy")):
                # Paired pass advances both streaks (vet 30->31, new 0->1) and updates ref stats.
                surv = server._run_pool_cross_check(pool_pass)
                self.assertEqual(len(surv), 2)
                self.assertEqual(ref.count, 1)
                self.assertEqual(fake_users["users"]["vet"]["stats"]["consecutive_valid"], 31)
                self.assertEqual(fake_users["users"]["new"]["stats"]["consecutive_valid"], 1)

                # First n=2 mismatch: forces paired re-check without wiping vet's streak.
                self.assertIsNone(server._run_pool_cross_check(pool_mismatch_1))
                self.assertEqual(fake_users["users"]["vet"]["stats"]["consecutive_valid"], 31)
                self.assertTrue(fake_users["users"]["vet"]["stats"]["adaptive_must_pair"])
                self.assertTrue(fake_users["users"]["vet"]["stats"]["adaptive_n2_mismatch_pending"])

                # Second consecutive n=2 mismatch: resets streak to 0.
                self.assertIsNone(server._run_pool_cross_check(pool_mismatch_2))
                self.assertEqual(fake_users["users"]["vet"]["stats"]["consecutive_valid"], 0)
                self.assertTrue(fake_users["users"]["vet"]["stats"]["adaptive_must_pair"])

    def test_default_rollout_floor_respects_streak_and_explicit_configuration(self):
        cfg = AR.config_from_env({})
        self.assertEqual(cfg.min_rate, 0.25)
        self.assertEqual(AR.AdaptiveConfig().min_rate, cfg.min_rate)
        self.assertEqual(AR.pairing_rate(4), 1.0)
        self.assertAlmostEqual(AR.pairing_rate(5), 5 / 6)
        self.assertAlmostEqual(AR.pairing_rate(9), 0.5)
        self.assertEqual(AR.pairing_rate(19), 0.25)
        self.assertEqual(AR.pairing_rate(50), 0.25)
        for value, expected in ((" ", 0.25), ("0.4", 0.4), ("1", 1.0), ("bad", 1.0), ("nan", 1.0)):
            self.assertEqual(AR.config_from_env({"CROWDGPT_ADAPTIVE_MIN_RATE": value}).min_rate, expected)
        for draw, expected in ((0.249, "pair"), (0.251, "solo")):
            user = {"consecutive_valid": 50, "byzantine_flags": 0}
            mode, info = AR.decide_assignment(user, cfg, rand=lambda: draw)
            self.assertEqual((mode, info["pairingRate"]), (expected, 0.25))
        for stats in ({}, {"consecutive_valid": 4}, {"consecutive_valid": 9, "byzantine_flags": 1},
                      {"consecutive_valid": 50, "adaptive_must_pair": True}):
            self.assertEqual(AR.decide_assignment(stats, cfg, rand=lambda: 0.99)[0], "pair")

    def test_explicit_full_pairing_and_stepwise_lowering_work(self):
        default_cfg = AR.config_from_env({"CROWDGPT_ADAPTIVE_MIN_RATE": "1.0"})
        self.assertTrue(default_cfg.enabled)
        self.assertEqual(default_cfg.min_rate, 1.0)

        vet = {"contributions": 50, "byzantine_flags": 0}
        mode, info = AR.decide_assignment(vet, default_cfg, rand=lambda: 0.99)
        self.assertEqual(mode, "pair")
        self.assertEqual(info["reason"], "floor")
        self.assertEqual(info["pairingRate"], 1.0)
        self.assertFalse(info["changed"])
        # Must NOT stamp adaptive_must_pair while at 100% floor, so lowering the floor
        # takes effect immediately on the next assignment.
        self.assertFalse(vet.get("adaptive_must_pair", False))

        # Stepwise rollout: 1.0 -> 0.75 -> 0.50 -> 0.10.
        for floor, draw_pair, draw_solo in (
            (0.75, 0.70, 0.80),
            (0.50, 0.45, 0.55),
            (0.10, 0.05, 0.15),
        ):
            cfg = AR.AdaptiveConfig(enabled=True, min_streak=5, min_rate=floor)
            s_pair = {"contributions": 50, "byzantine_flags": 0}
            m_p, i_p = AR.decide_assignment(s_pair, cfg, rand=lambda d=draw_pair: d)
            self.assertEqual(m_p, "pair")
            self.assertEqual(i_p["reason"], "spot_check")
            self.assertAlmostEqual(i_p["pairingRate"], floor)

            s_solo = {"contributions": 50, "byzantine_flags": 0}
            m_s, i_s = AR.decide_assignment(s_solo, cfg, rand=lambda d=draw_solo: d)
            self.assertEqual(m_s, "solo")
            self.assertEqual(i_s["reason"], "adaptive_solo")
            self.assertAlmostEqual(i_s["pairingRate"], floor)

        # Emergency brake: raising min_rate back to 1.0 immediately cancels an unconsumed
        # pending adaptive_solo_granted token instead of letting a solo task slip through.
        pending_solo = {"contributions": 50, "byzantine_flags": 0, "adaptive_solo_granted": True}
        mode_brake, info_brake = AR.decide_assignment(pending_solo, default_cfg, rand=lambda: 0.99)
        self.assertEqual(mode_brake, "pair")
        self.assertEqual(info_brake["reason"], "floor")
        self.assertTrue(info_brake["changed"])
        self.assertFalse(pending_solo["adaptive_solo_granted"])

    def test_override_validation_and_persistence_roundtrip(self):
        # Rejects percentage typos (50 instead of 0.50), out-of-range, bools, NaN.
        for bad in (
            {"min_rate": 50.0},
            {"min_rate": 0.0},
            {"min_rate": -0.1},
            {"min_rate": 1.01},
            {"min_rate": float("nan")},
            {"min_rate": True},
            {"min_streak": 0},
            {"min_streak": True},
            {"solo_weight": 0.01},
            {"solo_weight": 1.5},
            {"enabled": "yes"},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                AR.validate_override_fields(**bad)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "adaptive_config.json"
            cfg0, ov0 = AR.load_config(cfg_path, env={})
            self.assertEqual(cfg0.min_rate, 0.25)
            self.assertEqual(ov0, {})

            AR.save_overrides(cfg_path, {"min_rate": 0.5, "min_streak": 8})
            cfg1, ov1 = AR.load_config(cfg_path, env={})
            self.assertEqual(cfg1.min_rate, 0.5)
            self.assertEqual(cfg1.min_streak, 8)
            self.assertEqual(ov1, {"min_rate": 0.5, "min_streak": 8})
            AR.save_overrides(cfg_path, {"min_rate": 1.0})
            self.assertEqual(AR.load_config(cfg_path, env={})[0].min_rate, 1.0)

            # Clearing overrides removes the file and restores env defaults.
            AR.save_overrides(cfg_path, {})
            self.assertFalse(cfg_path.exists())
            cfg2, ov2 = AR.load_config(cfg_path, env={"CROWDGPT_ADAPTIVE_MIN_RATE": "0.8"})
            self.assertAlmostEqual(cfg2.min_rate, 0.8)
            self.assertEqual(ov2, {})

    def test_admin_adaptive_replication_endpoints_live_tune_and_reset(self):
        from fastapi import HTTPException
        from crowdgpt_server import server

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "adaptive_config.json"
            fake_users = {
                "users": {
                    "vet-u": {
                        "uuid": "vet-u",
                        "username": "vet",
                        "stats": {"contributions": 60, "byzantine_flags": 0},
                    }
                },
                "tokens": {},
            }
            with (mock.patch.object(server, "ADAPTIVE_CONFIG_FILE", cfg_path),
                  mock.patch.object(server, "ADAPTIVE_CFG", AR.AdaptiveConfig(min_rate=1.0)),
                  mock.patch.object(server, "_ADAPTIVE_OVERRIDES", {}),
                  mock.patch.object(server, "_admin_ok", side_effect=lambda s: s == "ok"),
                  mock.patch.object(server, "_admin_secret", side_effect=lambda req, s: s),
                  mock.patch.object(server, "users_db", fake_users),
                  mock.patch.object(server, "save_users_db", lambda: None),
                  mock.patch.object(server, "_verified_orch_submissions", lambda uid: 0),
                  mock.patch.dict("os.environ", {"CROWDGPT_ADAPTIVE_MIN_RATE": "1.0"}, clear=False)):
                # Auth gate
                with self.assertRaises(HTTPException) as ctx403:
                    server.admin_set_adaptive_replication(secret="bad", min_rate=0.5)
                self.assertEqual(ctx403.exception.status_code, 403)

                # Validation gate (percentage typo 50 rejected with 400)
                with self.assertRaises(HTTPException) as ctx400:
                    server.admin_set_adaptive_replication(secret="ok", min_rate=50.0)
                self.assertEqual(ctx400.exception.status_code, 400)

                # Starts at 100% pairing -> veteran pairs
                snap0 = server.admin_get_adaptive_replication(secret="ok")
                self.assertEqual(snap0["adaptiveReplication"]["minPairingRate"], 1.0)
                mode0, info0 = server._adaptive_decide_for_client("user:vet-u")
                self.assertEqual(mode0, "pair")
                self.assertEqual(info0["reason"], "floor")

                # Tune floor down to 0.50 live -> persists and takes effect immediately
                res = server.admin_set_adaptive_replication(secret="ok", min_rate=0.50)
                self.assertEqual(res["status"], "ok")
                self.assertEqual(res["adaptiveReplication"]["minPairingRate"], 0.50)
                self.assertEqual(server.ADAPTIVE_CFG.min_rate, 0.50)
                self.assertTrue(cfg_path.exists())
                loaded_cfg, _ = AR.load_config(cfg_path, env={"CROWDGPT_ADAPTIVE_MIN_RATE": "1.0"})
                self.assertEqual(loaded_cfg.min_rate, 0.50)

                # Reset restores env default (1.0) and removes override file
                res_reset = server.admin_set_adaptive_replication(secret="ok", reset=True)
                self.assertEqual(res_reset["status"], "reset")
                self.assertEqual(server.ADAPTIVE_CFG.min_rate, 1.0)
                self.assertEqual(res_reset["overrides"], {})
                self.assertFalse(cfg_path.exists())

    def test_warmup_and_lr_norm_envelope_scaling_accepts_short_pools(self):
        # Exact closed-form RMS warmup scaling checks.
        self.assertAlmostEqual(AR.effective_step_scale(100, warmup_steps=0), 10.0)
        # 2 steps under warmup=10: scales 0.1, 0.2 -> sqrt(0.01 + 0.04) = sqrt(0.05)
        self.assertAlmostEqual(AR.effective_step_scale(2, warmup_steps=10), math.sqrt(0.05))
        # 3 steps under warmup=10: scales 0.1, 0.2, 0.3 -> sqrt(0.14)
        self.assertAlmostEqual(AR.effective_step_scale(3, warmup_steps=10), math.sqrt(0.14))
        # 100 steps under warmup=10: sum_{k=1..10} (k/10)^2 + 90 = 3.85 + 90 = 93.85
        self.assertAlmostEqual(AR.effective_step_scale(100, warmup_steps=10), math.sqrt(93.85))
        # LR scaling relative to DEFAULT_REF_LR (1e-4).
        self.assertAlmostEqual(
            AR.effective_step_scale(100, warmup_steps=10, target_lr=4e-4),
            4.0 * math.sqrt(93.85),
        )

        # Reproduce the real Crowd-v1.7 production scenario:
        # paired reference calibrated on long pools (opt_steps=100, warmup=10, lr=4e-4, norm~42.2);
        # slow GPUs running steps=16 (opt_steps=2, norm~0.746) and steps=24 (opt_steps=3, norm~1.419)
        # previously hit normRatio=5.06-8.01 and were falsely rejected.
        cfg = AR.AdaptiveConfig(
            enabled=True, min_ref_pools=2, max_norm_ratio=4.0,
            min_profile_cos=0.70, min_fleet_cos=-0.02, max_fleet_cos=0.95,
        )
        ref = AR.PairedRefStats(model_size=1024, max_entries=16, profile_bands=16)
        prof = [1.0 + 0.1 * (i % 4) for i in range(16)]
        self.assertTrue(ref.record(norm=42.17, opt_steps=100, band_norms=prof,
                                   warmup_steps=10, target_lr=4e-4))
        self.assertTrue(ref.record(norm=41.49, opt_steps=100, band_norms=prof,
                                   warmup_steps=10, target_lr=4e-4))

        # 2 optimizer steps (steps=16, accum=8): norm=0.7465 -> ratio ~1.30 (accepted).
        v_s2 = AR.evaluate_solo_stats(
            norm=0.7465, opt_steps=2, warmup_steps=10, target_lr=4e-4,
            band_norms=prof, fleet_cos=0.0014, ref_stats=ref, cfg=cfg,
        )
        self.assertTrue(v_s2["accepted"], v_s2)
        self.assertLess(v_s2["metrics"]["normRatio"], 1.5)

        # 3 optimizer steps (steps=24, accum=8): norm=1.4193 -> ratio ~1.15 (accepted).
        v_s3 = AR.evaluate_solo_stats(
            norm=1.4193, opt_steps=3, warmup_steps=10, target_lr=4e-4,
            band_norms=prof, fleet_cos=0.003, ref_stats=ref, cfg=cfg,
        )
        self.assertTrue(v_s3["accepted"], v_s3)
        self.assertLess(v_s3["metrics"]["normRatio"], 1.3)

        # Legacy 1e-4 (warmup=0) and WSD-decayed 4e-5 (warmup=10) pools stay on the same scale.
        v_legacy = AR.evaluate_solo_stats(
            norm=10.8, opt_steps=100, warmup_steps=0, target_lr=1e-4,
            band_norms=prof, fleet_cos=0.02, ref_stats=ref, cfg=cfg,
        )
        self.assertTrue(v_legacy["accepted"], v_legacy)
        v_wsd = AR.evaluate_solo_stats(
            norm=4.2, opt_steps=100, warmup_steps=10, target_lr=4e-5,
            band_norms=prof, fleet_cos=0.02, ref_stats=ref, cfg=cfg,
        )
        self.assertTrue(v_wsd["accepted"], v_wsd)

        # Anomalous 10x exploded or 0.1x shrunken short deltas are STILL rejected.
        v_short_big = AR.evaluate_solo_stats(
            norm=7.5, opt_steps=2, warmup_steps=10, target_lr=4e-4,
            band_norms=prof, fleet_cos=0.002, ref_stats=ref, cfg=cfg,
        )
        self.assertFalse(v_short_big["accepted"])
        self.assertEqual(v_short_big["reason"], "norm_envelope")

        v_short_tiny = AR.evaluate_solo_stats(
            norm=0.05, opt_steps=2, warmup_steps=10, target_lr=4e-4,
            band_norms=prof, fleet_cos=0.002, ref_stats=ref, cfg=cfg,
        )
        self.assertFalse(v_short_tiny["accepted"])
        self.assertEqual(v_short_tiny["reason"], "norm_envelope")

        # Stale version-1 reference stats on disk are discarded on load so they recalibrate cleanly.
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ref.json"
            v1_payload = {
                "version": 1,
                "modelSize": 1024,
                "profileBands": 16,
                "entries": [{"rate": 4.2, "profile": AR.normalize_profile(prof)}],
            }
            p.write_text(json.dumps(v1_payload), encoding="utf-8")
            loaded_v1 = AR.PairedRefStats.load(p, model_size=1024)
            self.assertEqual(loaded_v1.count, 0)

            ref.save(p)
            loaded_v2 = AR.PairedRefStats.load(p, model_size=1024)
            self.assertEqual(loaded_v2.count, 2)

    def test_server_adaptive_solo_short_warmup_pool_and_missing_opt_steps_fallback(self):
        from crowdgpt_server import server

        model_size = 64
        vec = torch.zeros(model_size, dtype=torch.float32)
        for b in range(16):
            vec[b * 4] = 0.5 + 0.05 * b
        long_scale = AR.effective_step_scale(100, warmup_steps=10, target_lr=4e-4)
        short_scale = AR.effective_step_scale(2, warmup_steps=10, target_lr=4e-4)
        short_vec = vec * (short_scale / long_scale)
        grad_buf = -vec.clone()

        ref = AR.PairedRefStats(model_size=model_size, max_entries=16, profile_bands=16)
        cfg = AR.AdaptiveConfig(
            enabled=True, min_streak=5, min_rate=0.10, solo_weight=1.0,
            max_norm_ratio=4.0, min_profile_cos=0.70, min_fleet_cos=-0.02,
            max_fleet_cos=0.95, min_ref_pools=2,
        )
        fake_users = {
            "users": {
                "slow-vet": {
                    "uuid": "slow-vet",
                    "username": "slow_vet",
                    "stats": {"contributions": 30, "byzantine_flags": 0},
                }
            },
            "tokens": {},
        }

        with tempfile.TemporaryDirectory() as tmp:
            # Record 2 paired long pools at target_lr=4e-4, target_warmup_steps=10.
            p_long1 = _write_dense_delta(
                Path(tmp) / "long1.bin", vec,
                {"nodeKey": "user:slow-vet", "tokensProcessed": 8192, "optimizerSteps": 100},
            )
            p_long2 = _write_dense_delta(
                Path(tmp) / "long2.bin", vec * 1.02,
                {"nodeKey": "user:slow-vet", "tokensProcessed": 8192, "optimizerSteps": 100},
            )
            long_pool = {
                "pool_id": "p_long",
                "target_steps": 800,
                "target_lr": 4e-4,
                "target_warmup_steps": 10,
            }

            # Short adaptive-solo pool: steps=16 (accum=8 -> 2 optimizer steps), omitting
            # optimizerSteps in metadata to also verify _round_ref_steps fallback (not 16!).
            # Use enough orthogonal noise so fleet_cos stays well below the 0.95 replay cap.
            torch.manual_seed(11)
            short_noisy = (vec * 0.6 + torch.randn(model_size) * 0.12) * (short_scale / long_scale)
            p_short = _write_dense_delta(
                Path(tmp) / "short_solo.bin", short_noisy,
                {"nodeKey": "user:slow-vet", "tokensProcessed": 131072},
            )
            short_pool = {
                "pool_id": "p_short_solo",
                "clients": ["user:slow-vet"],
                "adaptive_solo": True,
                "target_steps": 16,
                "target_lr": 4e-4,
                "target_warmup_steps": 10,
                "deltas": {"user:slow-vet": str(p_short)},
            }

            with (mock.patch.object(server, "MODEL_SIZE", model_size),
                  mock.patch.object(server, "ADAPTIVE_CFG", cfg),
                  mock.patch.object(server, "_ADAPTIVE_REF", ref),
                  mock.patch.object(server, "ADAPTIVE_REF_FILE", Path(tmp) / "ref.json"),
                  mock.patch.object(server, "users_db", fake_users),
                  mock.patch.object(server, "save_users_db", lambda: None),
                  mock.patch.object(server, "_mem_guard", lambda *a, **k: True),
                  mock.patch.object(server, "_verified_orch_submissions", lambda uid: 0),
                  mock.patch.object(server, "_adaptive_fleet_ref", lambda: (grad_buf, 0, None)),
                  mock.patch.dict(server.CROSS_CHECK, {"TARGET_ACCUM_STEPS": 8})):
                server._adaptive_record_paired_reference(long_pool, [str(p_long1)])
                server._adaptive_record_paired_reference(long_pool, [str(p_long2)])
                self.assertEqual(ref.count, 2)

                opt_steps, wu, lr = server._adaptive_pool_schedule(short_pool, {})
                self.assertEqual((opt_steps, wu, lr), (2, 10, 4e-4))

                survivors = server._run_pool_cross_check(short_pool)
                self.assertEqual(survivors, [(str(p_short), 1.0)])
                self.assertEqual(fake_users["users"]["slow-vet"]["stats"]["consecutive_valid"], 30)
                self.assertEqual(fake_users["users"]["slow-vet"]["stats"]["adaptive_solo_accepted"], 1)
    def test_paired_ref_stats_load_handles_malformed_types_safely(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "ref.json"
            for payload in (
                {"modelSize": None, "profileBands": 16, "entries": []},
                {"modelSize": "not-an-int", "profileBands": 16, "entries": []},
                {"modelSize": True, "profileBands": 16, "entries": []},
                {"modelSize": 64, "profileBands": None, "entries": []},
                {"modelSize": 64, "profileBands": False, "entries": []},
                {"modelSize": 64, "profileBands": 16, "entries": 123},
                {"modelSize": 64, "profileBands": 16, "entries": [{"rate": True, "profile": [1.0] * 16}]},
                {"modelSize": 64, "profileBands": 16, "entries": [{"rate": 1.0, "profile": [None] * 16}]},
                {"modelSize": 64, "profileBands": 16, "entries": [{"rate": 1.0, "profile": ["bad"] * 16}]},
                {"modelSize": 64, "profileBands": 16, "entries": [{"rate": 1.0, "profile": [True] * 16}]},
            ):
                p.write_text(json.dumps(payload), encoding="utf-8")
                loaded = AR.PairedRefStats.load(p, model_size=64, profile_bands=16)
                self.assertEqual(loaded.count, 0)

    @unittest.skipIf(os.name == "nt", "POSIX unlink-while-mapped semantics")
    def test_outer_grad_buffer_atomic_replace_preserves_live_fleet_ref_mmap(self):
        from crowdgpt_server import server

        model_size = 64
        with tempfile.TemporaryDirectory() as tmp:
            om_path = Path(tmp) / "outer_momentum.f32"
            seed = np.arange(1, model_size + 1, dtype=np.float32)
            seed.tofile(om_path)
            meta_path = om_path.with_suffix(".meta.json")
            meta_path.write_text(json.dumps({"stale": True}), encoding="utf-8")

            with (mock.patch.object(server, "MODEL_SIZE", model_size),
                  mock.patch.object(server, "OUTER_MOMENTUM_FILE", om_path),
                  mock.patch.object(server, "_OUTER", {"grad": None, "momentum": None, "rounds": 0}),
                  mock.patch.object(server, "outer_momentum", lambda: 0.9),
                  mock.patch.object(server, "_wte_param_slice_end", lambda: 0),
                  mock.patch.object(server, "_mem_guard", lambda *a, **k: True),
                  mock.patch.object(server, "_free_disk_bytes", lambda: 100 * 1024 ** 3)):
                ref_vec, ref_start, mm_close = server._adaptive_fleet_ref()
                self.assertIsNotNone(ref_vec)
                self.assertIsNotNone(mm_close)
                self.assertEqual(ref_start, 0)
                try:
                    # Re-zeroing due to config signature mismatch must atomically replace
                    # the file so the open mmap keeps seeing the old inode without SIGBUS.
                    g = server._outer_grad_buffer()
                    self.assertIsNotNone(g)
                    self.assertEqual(float(g.abs().sum().item()), 0.0)
                    np.testing.assert_allclose(np.asarray(ref_vec), seed)
                finally:
                    mm_close._mmap.close()
                    if server._OUTER.get("grad") is not None:
                        mm = getattr(server._OUTER["grad"], "_outer_mm", None)
                        if mm is not None:
                            mm._mmap.close()

    def test_adaptive_solo_check_acquires_apply_lock_around_fleet_ref(self):
        from crowdgpt_server import server

        class _TrackingLock:
            def __init__(self):
                self.held = False
                self.acquires = 0
                self.seen_held_in_ref = False

            def acquire(self):
                self.held = True
                self.acquires += 1
                return True

            def release(self):
                self.held = False

        model_size = 64
        vec = torch.ones(model_size, dtype=torch.float32) * 0.25
        tracker = _TrackingLock()

        def _fake_fleet_ref():
            tracker.seen_held_in_ref = tracker.held
            return -vec.clone(), 0, None

        ref = AR.PairedRefStats(model_size=model_size, max_entries=16, profile_bands=16)
        cfg = AR.AdaptiveConfig(enabled=True, min_ref_pools=2)
        with tempfile.TemporaryDirectory() as tmp:
            p = _write_dense_delta(Path(tmp) / "solo.bin", vec,
                                   {"nodeKey": "user:u1", "tokensProcessed": 100, "optimizerSteps": 10})
            pool = {"pool_id": "p_lock", "clients": ["user:u1"], "adaptive_solo": True,
                    "target_steps": 10, "deltas": {"user:u1": str(p)}}
            with (mock.patch.object(server, "MODEL_SIZE", model_size),
                  mock.patch.object(server, "ADAPTIVE_CFG", cfg),
                  mock.patch.object(server, "_ADAPTIVE_REF", ref),
                  mock.patch.object(server, "_apply_lock", tracker),
                  mock.patch.object(server, "_adaptive_fleet_ref", _fake_fleet_ref),
                  mock.patch.object(server, "_mem_guard", lambda *a, **k: True),
                  mock.patch.object(server, "users_db", {"users": {}, "tokens": {}})):
                server._run_adaptive_solo_check(pool)
        self.assertEqual(tracker.acquires, 1)
        self.assertTrue(tracker.seen_held_in_ref)
        self.assertFalse(tracker.held)

    def test_reset_adaptive_ref_clears_memory_and_file_and_getters_lock(self):
        from crowdgpt_server import server

        class _CountingLock:
            def __init__(self):
                self.enters = 0

            def __enter__(self):
                self.enters += 1
                return self

            def __exit__(self, *a):
                return False

        with tempfile.TemporaryDirectory() as tmp:
            ref_file = Path(tmp) / "adaptive_ref_stats.json"
            ref = AR.PairedRefStats(model_size=64, max_entries=16, profile_bands=16)
            ref.record(norm=10.0, opt_steps=100, band_norms=[1.0] * 16)
            ref.save(ref_file)
            self.assertEqual(ref.count, 1)
            self.assertTrue(ref_file.exists())

            cfg_lock = _CountingLock()
            ref_lock = _CountingLock()
            with (mock.patch.object(server, "MODEL_SIZE", 64),
                  mock.patch.object(server, "_ADAPTIVE_REF", ref),
                  mock.patch.object(server, "ADAPTIVE_REF_FILE", ref_file),
                  mock.patch.object(server, "_adaptive_cfg_lock", cfg_lock),
                  mock.patch.object(server, "_adaptive_ref_lock", ref_lock)):
                _ = server._get_adaptive_cfg()
                self.assertEqual(server._get_adaptive_ref_count(), 1)
                self.assertEqual(cfg_lock.enters, 1)
                self.assertEqual(ref_lock.enters, 1)

                server._reset_adaptive_ref()
                self.assertEqual(ref.count, 0)
                self.assertFalse(ref_file.exists())
                self.assertEqual(ref_lock.enters, 2)

    def test_weight_swap_paths_reset_adaptive_ref(self):
        from crowdgpt_server import server

        model_size = 8
        eng_size = 4
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp)
            np.arange(model_size, dtype=np.float32).tofile(ckpt / "model_step_10.bin")
            np.arange(eng_size, dtype=np.float32).tofile(ckpt / "engram_step_10.bin")
            np.arange(model_size, dtype=np.float32).tofile(ckpt / "ema_weights.f32")
            ref_file = ckpt / "adaptive_ref_stats.json"

            def _seed_ref():
                r = AR.PairedRefStats(model_size=model_size, max_entries=16, profile_bands=16)
                r.record(norm=10.0, opt_steps=100, band_norms=[1.0] * 16)
                r.save(ref_file)
                return r

            def _common():
                return dict(
                    CHECKPOINT_DIR=ckpt,
                    EMA_WEIGHTS_FILE=ckpt / "ema_weights.f32",
                    EMA_ENGRAM_FILE=ckpt / "ema_engram.f32",
                    OUTER_MOMENTUM_FILE=ckpt / "outer_momentum.f32",
                    ADAPTIVE_REF_FILE=ref_file,
                    MODEL_SIZE=model_size,
                    ENG_PARAMS=eng_size,
                    WSD=None,
                    global_weights=torch.zeros(model_size, dtype=torch.float32),
                    global_engram_weights=torch.zeros(eng_size, dtype=torch.float32),
                    global_step=10,
                    round_state={"is_aggregating": False},
                    _OUTER={"grad": None, "rounds": 0, "wte_zeroed": False},
                    _EMA={"pending_dt": 0.0, "updates": 1, "step": 10},
                    loss_ratchet_state={"lastAcceptedLoss": 1.0, "lastAcceptedStep": 10, "history": []},
                    _admin_ok=lambda s: s == "ok",
                    _admin_secret=lambda req, s="": s,
                    _save_loss_state=lambda: None,
                    _release_weight_snapshot=lambda purge_ring=False: None,
                    save_latest_checkpoint=lambda: None,
                    sync_huggingface_state=lambda: None,
                    update_and_save_status=lambda push_hf=True: None,
                    _reset_weight_ema=lambda: None,
                    _reset_round_base_digest=lambda: None,
                    _gc_trim=lambda: 0.0,
                    _trim_heap=lambda: 0.0,
                    _drop_page_cache=lambda _p: None,
                )

            # 1. reload_checkpoint
            ref1 = _seed_ref()
            with mock.patch.multiple(server, _ADAPTIVE_REF=ref1, **_common()):
                server.reload_checkpoint(step=10, secret="ok")
            self.assertEqual(ref1.count, 0)
            self.assertFalse(ref_file.exists())

            # 2. admin_promote_ema
            ref2 = _seed_ref()
            with mock.patch.multiple(server, _ADAPTIVE_REF=ref2, **_common()):
                server.admin_promote_ema(secret="ok", push=0)
            self.assertEqual(ref2.count, 0)
            self.assertFalse(ref_file.exists())

            # 3. _finish_with_loss_check enforce rollback
            ref3 = _seed_ref()
            with mock.patch.multiple(
                server,
                _ADAPTIVE_REF=ref3,
                HARDEN={**server.HARDEN, "LOSS_CHECK_MODE": "enforce", "LOSS_TOLERANCE": 0.0},
                _stage_candidate=lambda: ckpt / "cand.bin",
                _query_evaluator=lambda step, cand: 9.9,
                _clear_candidate=lambda: None,
                load_model_weights=lambda: True,
                load_engram_weights=lambda: True,
                save_global_state=lambda: None,
                **_common(),
            ):
                ok = server._finish_with_loss_check(step_before=9)
            self.assertFalse(ok)
            self.assertEqual(ref3.count, 0)
            self.assertFalse(ref_file.exists())


if __name__ == "__main__":
    unittest.main()
