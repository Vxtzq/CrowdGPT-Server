"""Stdlib-only unit and adversarial tests for volunteer broker-GPU verification."""

from __future__ import annotations

import hashlib
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path

from crowdgpt_server import broker_verify as bv


def _write_fake_saved_delta(path: Path, *, base_payload: bytes, engram_tail: bytes,
                            node_key: str = "secret_trainer_key",
                            model_size: int = 1024) -> Path:
    meta = {
        "nodeKey": node_key,
        "poolId": "p_secret_pool",
        "baseCodec": "sparse",
        "baseBytes": len(base_payload),
        "tokensProcessed": 4096 * 16,
        "actualSteps": 500,
        "actualBatchSize": 2,
    }
    mb = json.dumps(meta).encode("utf-8")
    with open(path, "wb") as f:
        f.write(struct.pack("<I", len(mb)))
        f.write(mb)
        f.write(base_payload)
        f.write(engram_tail)
    return path


class _FakeClock:
    def __init__(self, t: float = 1_700_000_000.0):
        self.t = float(t)

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += float(dt)


class TestBrokerVerifyConfig(unittest.TestCase):
    def test_defaults_off_and_safe(self):
        cfg = bv.config_from_env({})
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.scope, "adaptive_solo")
        self.assertEqual(cfg.eval_windows, 8)
        self.assertEqual(cfg.train_windows, 4)
        self.assertEqual(cfg.fallback, "adaptive_stats")
        self.assertTrue(cfg.require_dispute_confirm)

    def test_env_parsing_and_clamping(self):
        cfg = bv.config_from_env({
            "CROWDGPT_BROKER_VERIFY": "1",
            "CROWDGPT_BROKER_VERIFY_SCOPE": "all_solo",
            "CROWDGPT_BROKER_VERIFY_WINDOWS": "99",
            "CROWDGPT_BROKER_VERIFY_TRAIN_WINDOWS": "-5",
            "CROWDGPT_BROKER_VERIFY_FALLBACK": "reject",
            "CROWDGPT_BROKER_VERIFY_BF16_BAND": "0.01",
            "CROWDGPT_BROKER_VERIFY_ALLOW_CPU": "1",
        })
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.scope, "all_solo")
        self.assertEqual(cfg.eval_windows, 16)
        self.assertEqual(cfg.train_windows, 0)
        self.assertEqual(cfg.fallback, "reject")
        self.assertAlmostEqual(cfg.bf16_band, 0.01)
        self.assertTrue(cfg.allow_cpu)


class TestBvd1Framing(unittest.TestCase):
    def test_strips_trainer_metadata_and_preserves_payload_and_hash(self):
        with tempfile.TemporaryDirectory() as td:
            base_payload = b"SPK3" + b"\x01\x02\x03\x04" * 64
            engram_tail = struct.pack("<I", 0)
            p = _write_fake_saved_delta(
                Path(td) / "delta_test.bin",
                base_payload=base_payload,
                engram_tail=engram_tail,
                node_key="alice_private_key_123",
            )
            info = bv.describe_bvd1_stream(
                str(p), model_size=1024, engram_dim=512, engram_buckets=683593
            )
            streamed = b"".join(
                bv.iter_bvd1_chunks(
                    str(p), model_size=1024, engram_dim=512, engram_buckets=683593, chunk_size=37
                )
            )
            self.assertEqual(len(streamed), info["totalBytes"])
            self.assertEqual(hashlib.sha256(streamed).hexdigest(), info["sha256"])
            # Must NOT contain trainer PII anywhere in the wire stream.
            self.assertNotIn(b"alice_private_key_123", streamed)
            self.assertNotIn(b"p_secret_pool", streamed)
            hdr, payload_off = bv.parse_bvd1_prefix(streamed)
            self.assertEqual(hdr["protocol"], bv.PROTOCOL)
            self.assertEqual(hdr["modelSize"], 1024)
            self.assertEqual(hdr["baseBytes"], len(base_payload))
            self.assertEqual(streamed[payload_off:payload_off + len(base_payload)], base_payload)
            self.assertEqual(streamed[payload_off + len(base_payload):], engram_tail)


class TestEvalSpecDerivation(unittest.TestCase):
    def test_per_revision_deterministic_and_excludes_train_chunk(self):
        key = b"0" * 32
        s1 = bv.derive_eval_spec(
            secret_key=key,
            revision="rev_abc123",
            model_version="v1.7",
            repo_id="CrowdGPT/data",
            valid_chunks=[10, 20, 30, 40],
            total_chunks=4,
            exclude_chunk_idx=None,
            sub_chunk_size=10 * 1024 * 1024,
            tokens_per_sample=4097,
            token_bytes=2,
            seq_len=4096,
            window_count=8,
        )
        s2 = bv.derive_eval_spec(
            secret_key=key,
            revision="rev_abc123",
            model_version="v1.7",
            repo_id="CrowdGPT/data",
            valid_chunks=[10, 20, 30, 40],
            total_chunks=4,
            exclude_chunk_idx=999,
            sub_chunk_size=10 * 1024 * 1024,
            tokens_per_sample=4097,
            token_bytes=2,
            seq_len=4096,
            window_count=8,
        )
        # Same revision -> exact same windows (100% broker base-loss cache hit).
        self.assertEqual(s1, s2)
        self.assertEqual(len(s1["windowIndices"]), 8)
        self.assertEqual(s1["windowIndices"], sorted(set(s1["windowIndices"])))

        # If train chunk collides with chosen eval chunk, steps away cleanly.
        s3 = bv.derive_eval_spec(
            secret_key=key,
            revision="rev_abc123",
            model_version="v1.7",
            repo_id="CrowdGPT/data",
            valid_chunks=[10, 20, 30, 40],
            total_chunks=4,
            exclude_chunk_idx=s1["chunkIdx"],
            sub_chunk_size=10 * 1024 * 1024,
            tokens_per_sample=4097,
            token_bytes=2,
            seq_len=4096,
            window_count=8,
        )
        self.assertNotEqual(s3["chunkIdx"], s1["chunkIdx"])

        # Different secret key -> unpredictable windows.
        s4 = bv.derive_eval_spec(
            secret_key=b"1" * 32,
            revision="rev_abc123",
            model_version="v1.7",
            repo_id="CrowdGPT/data",
            valid_chunks=[10, 20, 30, 40],
            total_chunks=4,
            exclude_chunk_idx=None,
            sub_chunk_size=10 * 1024 * 1024,
            tokens_per_sample=4097,
            token_bytes=2,
            seq_len=4096,
            window_count=8,
        )
        self.assertNotEqual(s4["windowIndices"], s1["windowIndices"])

    def test_train_eval_spec_stratified(self):
        spec = bv.derive_train_eval_spec(
            repo_id="CrowdGPT/data",
            chunk_idx=77,
            sub_chunk_size=10 * 1024 * 1024,
            tokens_per_sample=4097,
            token_bytes=2,
            seq_len=4096,
            slot=42,
            cohort_mode=True,
            steps=500,
            batch_size=2,
            window_count=4,
        )
        assert spec is not None
        self.assertEqual(spec["windowCount"], 4)
        self.assertEqual(len(set(spec["windowIndices"])), 4)
        self.assertTrue(all(0 <= i < 1000 for i in spec["windowIndices"]))


class TestBrokerVerifyManager(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.clock = _FakeClock()
        self.cfg = bv.BrokerVerifyConfig(
            enabled=True,
            scope="adaptive_solo",
            eval_windows=8,
            train_windows=4,
            lease_s=120,
            timeout_s=600,
            fallback="adaptive_stats",
            bf16_band=0.005,
            canary_tol=0.15,
            canary_max_mismatches=2,
            broker_cooldown_s=30,
            min_vram_gb=4.0,
            allow_cpu=False,
            max_jobs=16,
            require_dispute_confirm=True,
            max_attempts=3,
        )
        self.mgr = bv.BrokerVerifyManager(self.cfg, secret_key=b"k" * 32, clock=self.clock)

    def tearDown(self):
        self.td.cleanup()

    def _enqueue_job(self, name: str = "d1.bin", trainer_key: str = "u:trainer1",
                     trainer_user: str = "trainer1", trainer_ip: str = "10.0.0.1",
                     rev: str = "rev_001"):
        p = _write_fake_saved_delta(
            Path(self.td.name) / name,
            base_payload=b"SPK3" + os.urandom(256),
            engram_tail=struct.pack("<I", 0),
            node_key=trainer_key,
        )
        pool = {
            "pool_id": f"pool_{name}",
            "clients": [trainer_key],
            "adaptive_solo": True,
            "chunk_idx": 5,
            "target_seed": 12345,
            "target_steps": 500,
            "round": 60,
            "weight_step": 6271,
        }
        job = self.mgr.enqueue(
            pool=pool,
            trainer_key=trainer_key,
            trainer_user=trainer_user,
            trainer_ip=trainer_ip,
            delta_path=str(p),
            delta_weight=1.0,
            weights_meta={"source": "huggingface", "repo": "CrowdGPT/Crowd-v1.7", "revision": rev, "step": 6271},
            model_version="v1.7",
            model_size=1024,
            engram_params=0,
            engram_dim=512,
            engram_buckets=0,
            model_config={"maxSeqLen": 4096},
            round_num=60,
            global_step=6271,
            dataset_repo="CrowdGPT/data",
            valid_chunks=[1, 2, 3, 4, 5, 6, 7, 8],
            total_chunks=8,
            sub_chunk_size=10 * 1024 * 1024,
            tokens_per_sample=4097,
            token_bytes=2,
            seq_len=4096,
            train_steps=500,
            train_batch_size=2,
        )
        self.assertIsNotNone(job)
        return job

    def test_actor_and_ip_isolation_and_capability_checks(self):
        self._enqueue_job()
        # Same trainer key -> refused
        self.assertIsNone(self.mgr.lease_next(
            broker_key="u:trainer1", broker_user="trainer1", broker_ip="10.0.0.99",
            backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL,
        ))
        # Different key, same IP (Sybil on same NAT) -> refused
        self.assertIsNone(self.mgr.lease_next(
            broker_key="u:sybil", broker_user="sybil", broker_ip="10.0.0.1",
            backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL,
        ))
        # Missing protocol header -> refused
        self.assertIsNone(self.mgr.lease_next(
            broker_key="u:honest", broker_user="honest", broker_ip="10.0.0.2",
            backend="CUDA", vram_gb=16.0, protocol_header="",
        ))
        # CPU disallowed by config -> refused
        self.assertIsNone(self.mgr.lease_next(
            broker_key="u:honest", broker_user="honest", broker_ip="10.0.0.2",
            backend="CPU", vram_gb=64.0, protocol_header=bv.PROTOCOL,
        ))
        # Byzantine-flagged broker -> refused
        self.assertIsNone(self.mgr.lease_next(
            broker_key="u:honest", broker_user="honest", broker_ip="10.0.0.2",
            backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL, byzantine_flags=1,
        ))
        # Independent clean GPU broker -> leased!
        task = self.mgr.lease_next(
            broker_key="u:honest", broker_user="honest", broker_ip="10.0.0.2",
            backend="ROCM", vram_gb=32.0, protocol_header=bv.PROTOCOL,
        )
        self.assertIsNotNone(task)
        self.assertEqual(task["taskType"], "verify_delta")
        self.assertEqual(task["protocol"], bv.PROTOCOL)
        self.assertEqual(task["eval"]["windowCount"], 8)
        self.assertEqual(task["trainEval"]["windowCount"], 4)

    def test_fast_path_accept_and_cooldown(self):
        job = self._enqueue_job("d_ok.bin")
        task = self.mgr.lease_next(
            broker_key="u:b1", broker_user="b1", broker_ip="10.0.0.2",
            backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL,
        )
        assert task is not None
        # Only lease holder can download delta
        self.assertIsNotNone(self.mgr.authorize_delta_download(job.job_id, "u:b1"))
        self.assertIsNone(self.mgr.authorize_delta_download(job.job_id, "u:other"))

        base = [2.70, 2.75, 2.68, 2.81, 2.64, 2.73, 2.69, 2.77]
        cand = [x - 0.001 for x in base]
        res = self.mgr.submit_result(
            job_id=job.job_id,
            broker_key="u:b1",
            broker_user="b1",
            broker_ip="10.0.0.2",
            payload={
                "verifyJobId": job.job_id,
                "deltaSha256": job.delta_sha256,
                "baseLosses": base,
                "candLosses": cand,
                "trainBaseLosses": [2.80, 2.85, 2.78, 2.90],
                "trainCandLosses": [2.72, 2.76, 2.69, 2.78],
                "evalSeconds": 3.2,
                "backend": "CUDA",
                "precision": "bf16",
                "engine": "crowdgpt-v2/0.1.7",
            },
        )
        self.assertEqual(res["outcome"], "accepted")
        self.assertLess(res["vote"].train_delta, -0.05)
        self.assertEqual(self.mgr.protected_paths(), set())

        # Cooldown stops same broker from immediately getting a 2nd verify job.
        self._enqueue_job("d_ok2.bin")
        self.assertIsNone(self.mgr.lease_next(
            broker_key="u:b1", broker_user="b1", broker_ip="10.0.0.2",
            backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL,
        ))
        self.clock.advance(31.0)
        self.assertIsNotNone(self.mgr.lease_next(
            broker_key="u:b1", broker_user="b1", broker_ip="10.0.0.2",
            backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL,
        ))

    def test_poisoned_delta_requires_independent_2_broker_confirmation(self):
        job = self._enqueue_job("d_poison.bin")
        base = [2.70, 2.75, 2.68, 2.81, 2.64, 2.73, 2.69, 2.77]
        poisoned = [x + 0.35 for x in base]

        # Broker 1 rejects -> disputed (NOT discarded yet!)
        t1 = self.mgr.lease_next(
            broker_key="u:b1", broker_user="b1", broker_ip="10.0.0.2",
            backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL,
        )
        assert t1 is not None
        r1 = self.mgr.submit_result(
            job_id=job.job_id, broker_key="u:b1", broker_user="b1", broker_ip="10.0.0.2",
            payload={"deltaSha256": job.delta_sha256, "baseLosses": base, "candLosses": poisoned, "evalSeconds": 2.5},
        )
        self.assertEqual(r1["outcome"], "disputed")
        self.assertIn(job.delta_path, self.mgr.protected_paths())

        # Broker 1 cannot re-lease its own disputed job even after cooldown!
        self.clock.advance(60.0)
        self.assertIsNone(self.mgr.lease_next(
            broker_key="u:b1", broker_user="b1", broker_ip="10.0.0.2",
            backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL,
        ))

        # Independent Broker 2 confirms regression -> confirmed rejected!
        t2 = self.mgr.lease_next(
            broker_key="u:b2", broker_user="b2", broker_ip="10.0.0.3",
            backend="VULKAN", vram_gb=12.0, protocol_header=bv.PROTOCOL,
        )
        assert t2 is not None
        r2 = self.mgr.submit_result(
            job_id=job.job_id, broker_key="u:b2", broker_user="b2", broker_ip="10.0.0.3",
            payload={"deltaSha256": job.delta_sha256, "baseLosses": base, "candLosses": poisoned, "evalSeconds": 4.0},
        )
        self.assertEqual(r2["outcome"], "rejected")
        self.assertEqual(len(r2["job"].votes), 2)

    def test_malicious_broker_false_reject_overturned_by_tie_breaker(self):
        job = self._enqueue_job("d_grief.bin")
        base = [2.70, 2.75, 2.68, 2.81, 2.64, 2.73, 2.69, 2.77]
        honest = [x - 0.002 for x in base]
        fake_bad = [x + 0.50 for x in base]

        # Malicious Broker 1 falsely reports high cand loss
        self.mgr.lease_next(broker_key="u:grief", broker_user="grief", broker_ip="10.0.0.9",
                            backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL)
        r1 = self.mgr.submit_result(
            job_id=job.job_id, broker_key="u:grief", broker_user="grief", broker_ip="10.0.0.9",
            payload={"deltaSha256": job.delta_sha256, "baseLosses": base, "candLosses": fake_bad},
        )
        self.assertEqual(r1["outcome"], "disputed")

        # Honest Broker 2 accepts -> 1-1 split -> disputed for 3rd tie-breaker
        self.mgr.lease_next(broker_key="u:h2", broker_user="h2", broker_ip="10.0.0.10",
                            backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL)
        r2 = self.mgr.submit_result(
            job_id=job.job_id, broker_key="u:h2", broker_user="h2", broker_ip="10.0.0.10",
            payload={"deltaSha256": job.delta_sha256, "baseLosses": base, "candLosses": honest},
        )
        self.assertEqual(r2["outcome"], "disputed")

        # Honest Broker 3 accepts -> 2/3 majority -> ACCEPTED!
        self.mgr.lease_next(broker_key="u:h3", broker_user="h3", broker_ip="10.0.0.11",
                            backend="ROCM", vram_gb=32.0, protocol_header=bv.PROTOCOL)
        r3 = self.mgr.submit_result(
            job_id=job.job_id, broker_key="u:h3", broker_user="h3", broker_ip="10.0.0.11",
            payload={"deltaSha256": job.delta_sha256, "baseLosses": base, "candLosses": honest},
        )
        self.assertEqual(r3["outcome"], "accepted")

    def test_canary_consensus_catches_and_suspends_faking_broker(self):
        base = [2.70, 2.75, 2.68, 2.81, 2.64, 2.73, 2.69, 2.77]
        cand = [x - 0.001 for x in base]
        # Two honest brokers establish revision canary consensus.
        for i, (bk, ip) in enumerate([("b1", "10.0.1.1"), ("b2", "10.0.1.2")]):
            j = self._enqueue_job(f"c_{i}.bin", rev="rev_canary")
            self.mgr.lease_next(broker_key=f"u:{bk}", broker_user=bk, broker_ip=ip,
                                backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL)
            r = self.mgr.submit_result(
                job_id=j.job_id, broker_key=f"u:{bk}", broker_user=bk, broker_ip=ip,
                payload={"deltaSha256": j.delta_sha256, "baseLosses": base, "candLosses": cand},
            )
            self.assertEqual(r["outcome"], "accepted")

        # Lying broker fabricates baseLosses far from consensus -> caught!
        for k in range(2):
            j_bad = self._enqueue_job(f"c_bad_{k}.bin", rev="rev_canary")
            t = self.mgr.lease_next(broker_key="u:liar", broker_user="liar", broker_ip="10.0.9.9",
                                    backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL)
            self.assertIsNotNone(t)
            fake_base = [4.50] * 8
            r_bad = self.mgr.submit_result(
                job_id=j_bad.job_id, broker_key="u:liar", broker_user="liar", broker_ip="10.0.9.9",
                payload={"deltaSha256": j_bad.delta_sha256, "baseLosses": fake_base, "candLosses": fake_base},
            )
            self.assertEqual(r_bad["outcome"], "canary_rejected")
            # Re-queued so an honest broker can still verify it.
            self.assertIn(j_bad.delta_path, self.mgr.protected_paths())

        # After canary_max_mismatches=2, liar is suspended from receiving further broker jobs.
        self.assertIsNone(self.mgr.lease_next(
            broker_key="u:liar", broker_user="liar", broker_ip="10.0.9.9",
            backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL,
        ))

    def test_lease_expiry_and_timeout_fallback_never_accepts_disputed_reject(self):
        j1 = self._enqueue_job("t1.bin")
        j2 = self._enqueue_job("t2.bin")

        # Lease j1 and let broker die without submitting -> lease expires & re-queues.
        t1 = self.mgr.lease_next(broker_key="u:dead", broker_user="dead", broker_ip="10.0.2.1",
                                 backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL)
        assert t1 is not None
        self.clock.advance(125.0)
        self.assertEqual(self.mgr.tick(), [])  # lease expired, job still within timeout_s=600
        # Different broker can now pick up j1
        t1b = self.mgr.lease_next(broker_key="u:b_ok", broker_user="b_ok", broker_ip="10.0.2.2",
                                  backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL)
        assert t1b is not None
        self.assertEqual(t1b["verifyJobId"], j1.job_id)

        # Broker rejects j1 -> disputed; j2 gets no broker at all.
        base = [2.70] * 8
        self.mgr.submit_result(
            job_id=j1.job_id, broker_key="u:b_ok", broker_user="b_ok", broker_ip="10.0.2.2",
            payload={"deltaSha256": j1.delta_sha256, "baseLosses": base, "candLosses": [3.50] * 8},
        )
        # Advance past timeout_s=600:
        #   - j1 already has a reject vote -> MUST timeout_reject (never silently accept suspect delta!)
        #   - j2 had 0 brokers available -> fallback_accept (adaptive_stats)
        self.clock.advance(500.0)
        actions = {a["job"].job_id: a["action"] for a in self.mgr.tick()}
        self.assertEqual(actions[j1.job_id], "timeout_reject")
        self.assertEqual(actions[j2.job_id], "fallback_accept")
        self.assertEqual(self.mgr.protected_paths(), set())


class ServerBrokerVerifyIntegrationTests(unittest.TestCase):
    """End-to-end integration tests wiring broker_verify into crowdgpt_server.server."""

    def test_server_adaptive_solo_queues_and_finalizes_via_broker(self):
        try:
            from unittest import mock
            import torch
            from crowdgpt_server import adaptive_replication as AR
            from crowdgpt_server import server
        except ImportError as exc:
            self.skipTest(f"full server dependencies unavailable: {exc}")

        model_size = 64
        vec = torch.zeros(model_size, dtype=torch.float32)
        for b in range(16):
            vec[b * 4] = 0.5 + 0.05 * b
        nz = [i for i in range(model_size) if vec[i].item() != 0.0]
        vals = [vec[i].item() for i in nz]
        good_norm = float(torch.linalg.norm(vec.to(torch.bfloat16).float()).item())
        good_bands = [
            float(torch.linalg.norm(vec[b * 4:(b + 1) * 4].to(torch.bfloat16).float()).item())
            for b in range(16)
        ]

        ref = AR.PairedRefStats(model_size=model_size, max_entries=16, profile_bands=16)
        ref.record(norm=good_norm, opt_steps=100, band_norms=good_bands)
        ref.record(norm=good_norm * 1.01, opt_steps=100, band_norms=good_bands)
        ar_cfg = AR.AdaptiveConfig(
            enabled=True, min_streak=5, min_rate=0.25, solo_weight=1.0,
            max_norm_ratio=4.0, min_profile_cos=0.70, min_fleet_cos=-0.02,
            max_fleet_cos=0.95, min_ref_pools=2,
        )
        bv_mgr = bv.BrokerVerifyManager(
            bv.BrokerVerifyConfig(
                enabled=True, scope="adaptive_solo", eval_windows=4, train_windows=2,
                allow_cpu=True, min_vram_gb=0.0, require_dispute_confirm=True,
            ),
            secret_key=b"s" * 32,
        )
        fake_users = {
            "users": {
                "trainer-1": {
                    "uuid": "trainer-1", "username": "trainer",
                    "stats": {"contributions": 20, "byzantine_flags": 0},
                },
                "broker-1": {
                    "uuid": "broker-1", "username": "broker",
                    "stats": {"contributions": 10, "byzantine_flags": 0},
                },
            },
            "tokens": {},
        }

        with tempfile.TemporaryDirectory() as tmp:
            # Build a real SPK1 saved delta file.
            import numpy as np
            idx_np = np.asarray(nz, dtype=np.uint32)
            val_np = torch.tensor(vals, dtype=torch.bfloat16).view(torch.int16).numpy().astype(np.uint16)
            spk1_block = b"SPK1" + struct.pack("<II", len(nz), model_size) + idx_np.tobytes() + val_np.tobytes()
            delta_path = Path(tmp) / "delta_bv_int.bin"
            _write_fake_saved_delta(
                delta_path,
                base_payload=spk1_block,
                engram_tail=struct.pack("<I", 0),
                node_key="user:trainer-1",
                model_size=model_size,
            )
            pool = {
                "pool_id": "p_bv_int",
                "clients": ["user:trainer-1"],
                "deltas": {"user:trainer-1": str(delta_path)},
                "adaptive_solo": True,
                "chunk_idx": 2,
                "target_seed": 77,
                "target_steps": 800,
                "round": 1,
                "weight_step": 10,
                "pinned_hf": {"source": "huggingface", "repo": "CrowdGPT/Crowd-v1.7", "revision": "rev_int_1", "step": 10},
            }
            ready_sink = []
            with (
                mock.patch.object(server, "MODEL_SIZE", model_size),
                mock.patch.object(server, "ADAPTIVE_CFG", ar_cfg),
                mock.patch.object(server, "_ADAPTIVE_REF", ref),
                mock.patch.object(server, "BROKER_VERIFIER", bv_mgr),
                mock.patch.object(server, "users_db", fake_users),
                mock.patch.object(server, "save_users_db", lambda: None),
                mock.patch.object(server, "CROWDGPT_AGG_MODE", "round"),
                mock.patch.object(server, "ready_pools", ready_sink),
                mock.patch.object(server, "dataset_info", {"validChunkIndices": [1, 2, 3, 4], "totalChunks": 4}),
                mock.patch.object(server, "_adaptive_fleet_ref", lambda: (None, 0, None)),
                mock.patch.object(server, "_client_ip_for", lambda ck: "10.1.1.1" if "trainer" in ck else "10.1.1.2"),
            ):
                survivors = server._run_adaptive_solo_check(pool)
                # Queued for broker verify instead of immediate apply/credit.
                self.assertIsNone(survivors)
                self.assertTrue(pool.get("broker_verify_pending"))
                self.assertEqual(fake_users["users"]["trainer-1"]["stats"]["contributions"], 20)
                self.assertTrue(delta_path.exists())

                # Broker leases job and submits an honest passing verdict.
                task = bv_mgr.lease_next(
                    broker_key="user:broker-1", broker_user="broker-1", broker_ip="10.1.1.2",
                    backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL,
                )
                self.assertIsNotNone(task)
                res = bv_mgr.submit_result(
                    job_id=task["verifyJobId"],
                    broker_key="user:broker-1",
                    broker_user="broker-1",
                    broker_ip="10.1.1.2",
                    payload={
                        "deltaSha256": task["delta"]["sha256"],
                        "baseLosses": [2.70, 2.71, 2.69, 2.72],
                        "candLosses": [2.69, 2.70, 2.68, 2.71],
                        "trainBaseLosses": [2.80, 2.81],
                        "trainCandLosses": [2.71, 2.72],
                        "evalSeconds": 2.1,
                        "backend": "CUDA",
                        "precision": "bf16",
                        "engine": "crowdgpt-v2/0.1.7",
                    },
                )
                self.assertEqual(res["outcome"], "accepted")
                server._credit_broker_verification("broker-1")
                server._finalize_broker_verify_job(res["job"], "accepted", vote=res["vote"])

                self.assertEqual(fake_users["users"]["trainer-1"]["stats"]["contributions"], 21)
                self.assertEqual(fake_users["users"]["broker-1"]["stats"]["brokerVerifications"], 1)
                self.assertEqual(len(ready_sink), 1)
                self.assertEqual(ready_sink[0]["pool_id"], "p_bv_int")


if __name__ == "__main__":
    unittest.main()
