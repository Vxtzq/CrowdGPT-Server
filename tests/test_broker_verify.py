"""Stdlib-only unit, adversarial, and integration tests for volunteer broker-GPU verification."""

from __future__ import annotations

import hashlib
import json
import os
import random
import struct
import tempfile
import unittest
from pathlib import Path

from crowdgpt_server import broker_verify as bv


def _write_fake_saved_delta(
    path: Path,
    *,
    base_payload: bytes,
    engram_tail: bytes,
    node_key: str = "secret_trainer_key",
    model_size: int = 1024,
) -> Path:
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
    def test_defaults_off_and_hardened(self):
        cfg = bv.config_from_env({})
        self.assertFalse(cfg.enabled)
        self.assertEqual(cfg.scope, "adaptive_solo")
        self.assertEqual(cfg.eval_windows, 8)
        self.assertEqual(cfg.train_windows, 4)
        self.assertEqual(cfg.fallback, "adaptive_stats")
        self.assertEqual(cfg.required_accepts, 2)
        self.assertTrue(cfg.require_dispute_confirm)
        self.assertTrue(cfg.require_auth_broker)
        self.assertEqual(cfg.min_broker_contributions, 5)
        self.assertTrue(cfg.per_job_eval_windows)
        self.assertEqual(cfg.max_jobs_per_trainer, 4)

    def test_env_parsing_and_clamping(self):
        cfg = bv.config_from_env({
            "CROWDGPT_BROKER_VERIFY": "1",
            "CROWDGPT_BROKER_VERIFY_SCOPE": "all_solo",
            "CROWDGPT_BROKER_VERIFY_WINDOWS": "99",
            "CROWDGPT_BROKER_VERIFY_TRAIN_WINDOWS": "-5",
            "CROWDGPT_BROKER_VERIFY_FALLBACK": "reject",
            "CROWDGPT_BROKER_VERIFY_BF16_BAND": "0.01",
            "CROWDGPT_BROKER_VERIFY_ALLOW_CPU": "1",
            "CROWDGPT_BROKER_VERIFY_REQUIRED_ACCEPTS": "1",
            "CROWDGPT_BROKER_VERIFY_MIN_CONTRIB": "10",
            "CROWDGPT_BROKER_VERIFY_PER_JOB_EVAL": "0",
        })
        self.assertTrue(cfg.enabled)
        self.assertEqual(cfg.scope, "all_solo")
        self.assertEqual(cfg.eval_windows, 16)
        self.assertEqual(cfg.train_windows, 0)
        self.assertEqual(cfg.fallback, "reject")
        self.assertAlmostEqual(cfg.bf16_band, 0.01)
        self.assertTrue(cfg.allow_cpu)
        self.assertEqual(cfg.required_accepts, 1)
        self.assertEqual(cfg.min_broker_contributions, 10)
        self.assertFalse(cfg.per_job_eval_windows)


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
            self.assertNotIn(b"alice_private_key_123", streamed)
            self.assertNotIn(b"p_secret_pool", streamed)
            hdr, payload_off = bv.parse_bvd1_prefix(streamed)
            self.assertEqual(hdr["protocol"], bv.PROTOCOL)
            self.assertEqual(hdr["modelSize"], 1024)
            self.assertEqual(hdr["baseBytes"], len(base_payload))
            self.assertEqual(streamed[payload_off:payload_off + len(base_payload)], base_payload)
            self.assertEqual(streamed[payload_off + len(base_payload):], engram_tail)


class TestEvalSpecDerivation(unittest.TestCase):
    def test_per_job_salt_prevents_window_disclosure_and_excludes_train_chunk(self):
        key = b"0" * 32
        common = dict(
            secret_key=key,
            revision="rev_abc123",
            model_version="v1.7",
            repo_id="CrowdGPT/data",
            valid_chunks=[10, 20, 30, 40, 50, 60],
            total_chunks=6,
            sub_chunk_size=10 * 1024 * 1024,
            tokens_per_sample=4097,
            token_bytes=2,
            seq_len=4096,
            window_count=8,
        )
        s1 = bv.derive_eval_spec(**common, exclude_chunk_idx=None, job_salt="job_1:aaa")
        s2 = bv.derive_eval_spec(**common, exclude_chunk_idx=None, job_salt="job_2:bbb")
        self.assertNotEqual(s1["windowIndices"], s2["windowIndices"])
        self.assertEqual(s1["sliceSlot"], s1["seed"])

        # Steps away if train chunk collides
        s3 = bv.derive_eval_spec(**common, exclude_chunk_idx=s1["chunkIdx"], job_salt="job_1:aaa")
        self.assertNotEqual(s3["chunkIdx"], s1["chunkIdx"])

    def test_train_eval_spec_stratified_and_preserves_slice_target(self):
        spec = bv.derive_train_eval_spec(
            repo_id="CrowdGPT/data",
            chunk_idx=77,
            sub_chunk_size=10 * 1024 * 1024,
            tokens_per_sample=4097,
            token_bytes=2,
            seq_len=4096,
            slot=42,
            cohort_mode=True,
            steps=300,
            batch_size=2,
            slice_steps=500,
            slice_batch_size=2,
            window_count=4,
        )
        assert spec is not None
        self.assertEqual(spec["windowCount"], 4)
        self.assertEqual(spec["steps"], 500)
        self.assertEqual(spec["trainedSteps"], 300)
        self.assertEqual(spec["sliceSlot"], 42)
        self.assertTrue(all(0 <= i < 600 for i in spec["windowIndices"]))


class TestCanaryStoreAntiWedging(unittest.TestCase):
    def test_malicious_first_seed_cannot_wedge_honest_brokers(self):
        """Regression test for FalconDD HIGH #3 (median-of-2 canary wedging)."""
        store = bv.CanaryStore()
        key = ("rev_x", 10, 42, (0, 1, 2, 3), "bf16")
        fake = [9.50, 9.50, 9.50, 9.50]
        honest1 = [2.70, 2.72, 2.68, 2.71]
        honest2 = [2.71, 2.71, 2.69, 2.70]
        honest3 = [2.69, 2.73, 2.67, 2.72]

        # 1. Attacker seeds fake first
        r1 = store.check_and_record(key, "u:evil", fake, tol=0.15)
        self.assertTrue(r1["ok"])
        # 2. Honest #1 submits real value -> disagrees with evil, must NOT be flagged!
        r2 = store.check_and_record(key, "u:honest1", honest1, tol=0.15)
        self.assertTrue(r2["ok"])
        self.assertEqual(r2["status"], "collecting_no_consensus")
        # 3. Honest #2 arrives -> agrees with honest #1, forms real cluster consensus!
        r3 = store.check_and_record(key, "u:honest2", honest2, tol=0.15)
        self.assertTrue(r3["ok"])
        self.assertEqual(r3["status"], "consensus_formed")
        # 4. Honest #3 passes cleanly against the honest cluster!
        r4 = store.check_and_record(key, "u:honest3", honest3, tol=0.15)
        self.assertTrue(r4["ok"])
        self.assertEqual(r4["status"], "ok")
        # 5. Another fake report is NOW decisively caught!
        r5 = store.check_and_record(key, "u:evil2", fake, tol=0.15)
        self.assertFalse(r5["ok"])
        self.assertEqual(r5["status"], "canary_mismatch")


class TestBrokerVerifyManager(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.clock = _FakeClock()
        self.state_path = str(Path(self._td.name) / "bv_state.json")
        self.cfg = bv.BrokerVerifyConfig(
            enabled=True,
            eval_windows=4,
            train_windows=2,
            lease_s=120,
            timeout_s=600,
            fallback="adaptive_stats",
            bf16_band=0.005,
            canary_tol=0.15,
            canary_max_mismatches=2,
            broker_cooldown_s=60,
            release_cooldown_s=120,
            dispatch_delay_min_s=0.0,
            dispatch_delay_max_s=0.0,
            min_vram_gb=3.5,
            require_auth_broker=True,
            min_broker_contributions=5,
            required_accepts=2,
            require_dispute_confirm=True,
            max_attempts=4,
            per_job_eval_windows=True,
        )
        self.mgr = bv.BrokerVerifyManager(
            self.cfg,
            secret_key=b"k" * 32,
            clock=self.clock,
            rng=random.Random(123),
            state_path=self.state_path,
        )

    def tearDown(self):
        self._td.cleanup()

    def _make_delta(self, name: str = "d1.bin") -> Path:
        return _write_fake_saved_delta(
            Path(self._td.name) / name,
            base_payload=b"SPK3" + b"\x11" * 128,
            engram_tail=struct.pack("<I", 0),
        )

    def _enqueue(
        self,
        *,
        pool_id: str = "p1",
        trainer_key: str = "user:alice",
        trainer_user: str = "alice",
        trainer_ip: str = "10.0.0.1",
        delta_path: Path | None = None,
        revision: str = "rev_1",
    ) -> bv.BrokerVerifyJob:
        dp = delta_path or self._make_delta(f"{pool_id}.bin")
        job = self.mgr.enqueue(
            pool={"pool_id": pool_id, "adaptive_solo": True, "clients": [trainer_key], "chunk_idx": 1, "target_seed": 7},
            trainer_key=trainer_key,
            trainer_user=trainer_user,
            trainer_ip=trainer_ip,
            delta_path=str(dp),
            delta_weight=1.0,
            weights_meta={"revision": revision, "step": 100},
            model_version="v1.7",
            model_size=1024,
            engram_params=0,
            engram_dim=64,
            engram_buckets=0,
            model_config={"maxSeqLen": 64},
            round_num=5,
            global_step=100,
            dataset_repo="CrowdGPT/data",
            valid_chunks=[1, 2, 3, 4, 5],
            total_chunks=5,
            sub_chunk_size=1024 * 1024,
            tokens_per_sample=65,
            token_bytes=2,
            seq_len=64,
            train_steps=100,
            train_batch_size=2,
            slice_steps=500,
            slice_batch_size=2,
        )
        assert job is not None
        return job

    def _lease(
        self,
        broker_key: str,
        broker_user: str | None,
        broker_ip: str,
        *,
        backend: str = "CUDA",
        vram_gb: float = 16.0,
        contributions: int = 20,
        byzantine_flags: int = 0,
    ):
        return self.mgr.lease_next(
            broker_key=broker_key,
            broker_user=broker_user,
            broker_ip=broker_ip,
            backend=backend,
            vram_gb=vram_gb,
            protocol_header=bv.PROTOCOL,
            byzantine_flags=byzantine_flags,
            broker_contributions=contributions,
        )

    def test_veteran_auth_isolation_and_release_anti_spin(self):
        job = self._enqueue()
        # Anonymous broker blocked
        self.assertIsNone(self._lease("ip:10.0.0.9", None, "10.0.0.9", contributions=100))
        # Brand-new account (< 5 contributions) blocked
        self.assertIsNone(self._lease("user:newbie", "newbie", "10.0.0.8", contributions=2))
        # Same user or same IP as trainer blocked
        self.assertIsNone(self._lease("user:alice:dev2", "alice", "10.0.0.2"))
        self.assertIsNone(self._lease("user:bob", "bob", "10.0.0.1"))
        # Flagged broker blocked
        self.assertIsNone(self._lease("user:bad", "bad", "10.0.0.7", byzantine_flags=1))

        # Eligible veteran leases job, then releases it
        t1 = self._lease("user:bob:dev1", "bob", "10.0.0.2")
        self.assertIsNotNone(t1)
        self.assertTrue(self.mgr.release_lease(job.job_id, "user:bob:dev1"))

        # Bob cannot spin-lease on another device key OR same IP during release cooldown
        self.assertIsNone(self._lease("user:bob:dev2", "bob", "10.0.0.99"))
        self.assertIsNone(self._lease("user:charlie", "charlie", "10.0.0.2"))
        # Even after cooldown expires, Bob's user and IP remain excluded from THAT job
        self.clock.advance(200)
        self.assertIsNone(self._lease("user:bob:dev2", "bob", "10.0.0.99"))
        self.assertIsNone(self._lease("user:charlie", "charlie", "10.0.0.2"))
        # Independent veteran Dave can lease it
        t2 = self._lease("user:dave", "dave", "10.0.0.4")
        self.assertIsNotNone(t2)

    def test_randomized_leasing_and_dispatch_holdback(self):
        cfg = bv.BrokerVerifyConfig(
            enabled=True, eval_windows=4, train_windows=0,
            dispatch_delay_min_s=10.0, dispatch_delay_max_s=10.0,
            require_auth_broker=True, min_broker_contributions=5,
            broker_cooldown_s=0,
        )
        mgr = bv.BrokerVerifyManager(cfg, secret_key=b"r" * 32, clock=self.clock, rng=random.Random(7))
        ids = []
        for i in range(6):
            dp = self._make_delta(f"rand_{i}.bin")
            j = mgr.enqueue(
                pool={"pool_id": f"p{i}", "adaptive_solo": True, "clients": [f"u:t{i}"], "chunk_idx": 1},
                trainer_key=f"u:t{i}", trainer_user=f"t{i}", trainer_ip=f"10.1.0.{i+1}",
                delta_path=str(dp), delta_weight=1.0, weights_meta={"revision": "rev_r", "step": 10},
                model_version="v1.7", model_size=1024, engram_params=0, engram_dim=64, engram_buckets=0,
                model_config={"maxSeqLen": 64}, round_num=1, global_step=10, dataset_repo="d",
                valid_chunks=[1, 2, 3, 4], total_chunks=4, sub_chunk_size=1024 * 1024,
                tokens_per_sample=65, token_bytes=2, seq_len=64, train_steps=50, train_batch_size=2,
            )
            assert j is not None
            ids.append(j.job_id)
        # Immediately after enqueue: held back by dispatch_delay_min_s = 10s
        self.assertIsNone(mgr.lease_next(
            broker_key="u:b0", broker_user="b0", broker_ip="10.2.0.1",
            backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL, broker_contributions=10,
        ))
        self.clock.advance(11.0)
        picked = []
        for i in range(6):
            t = mgr.lease_next(
                broker_key=f"u:b{i}", broker_user=f"b{i}", broker_ip=f"10.2.0.{i+1}",
                backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL, broker_contributions=10,
            )
            assert t is not None
            picked.append(t["verifyJobId"])
        # Not FIFO order!
        self.assertNotEqual(picked, ids)
        self.assertEqual(set(picked), set(ids))

    def test_two_broker_accept_and_per_job_canary_outlier_resolution(self):
        job = self._enqueue()
        # Broker #1 (malicious) fabricates baseLosses = 9.0 and rubber-stamps cand = base
        t1 = self._lease("user:evil", "evil", "10.0.0.2")
        assert t1 is not None
        r1 = self.mgr.submit_result(
            job_id=job.job_id, broker_key="user:evil", broker_user="evil", broker_ip="10.0.0.2",
            payload={
                "verifyJobId": job.job_id, "deltaSha256": job.delta_sha256,
                "baseLosses": [9.0, 9.0, 9.0, 9.0], "candLosses": [9.0, 9.0, 9.0, 9.0],
                "evalSeconds": 0.1, "backend": "CUDA", "precision": "bf16",
            },
        )
        # Single vote NEVER accepts under default required_accepts=2!
        self.assertEqual(r1["outcome"], "disputed")

        # Broker #2 (honest) evaluates real base=2.80, cand=3.30 (poisoned -> reject!)
        t2 = self._lease("user:bob", "bob", "10.0.0.3")
        assert t2 is not None
        r2 = self.mgr.submit_result(
            job_id=job.job_id, broker_key="user:bob", broker_user="bob", broker_ip="10.0.0.3",
            payload={
                "verifyJobId": job.job_id, "deltaSha256": job.delta_sha256,
                "baseLosses": [2.80, 2.82, 2.79, 2.81], "candLosses": [3.30, 3.35, 3.28, 3.32],
                "evalSeconds": 2.1, "backend": "CUDA", "precision": "bf16",
            },
        )
        # baseLosses disagree (9.0 vs 2.8) -> canary dispute, zero strikes yet, escalate to #3!
        self.assertEqual(r2["outcome"], "disputed")
        self.assertEqual(r2.get("reason"), "canary_dispute")
        self.assertEqual(self.mgr._broker_canary_mismatches.get("u:bob", 0), 0)

        # Broker #3 (honest) agrees with Bob on base=2.80 and cand=3.30 (poisoned!)
        t3 = self._lease("user:carol", "carol", "10.0.0.4")
        assert t3 is not None
        r3 = self.mgr.submit_result(
            job_id=job.job_id, broker_key="user:carol", broker_user="carol", broker_ip="10.0.0.4",
            payload={
                "verifyJobId": job.job_id, "deltaSha256": job.delta_sha256,
                "baseLosses": [2.81, 2.81, 2.80, 2.82], "candLosses": [3.31, 3.34, 3.29, 3.33],
                "evalSeconds": 1.9, "backend": "ROCM", "precision": "bf16",
            },
        )
        # Confirmed rejected by 2 honest brokers; evil gets the ONLY canary strike; only bob+carol credited!
        self.assertEqual(r3["outcome"], "rejected")
        self.assertEqual(self.mgr._broker_canary_mismatches.get("u:evil", 0), 1)
        self.assertEqual(self.mgr._broker_canary_mismatches.get("u:bob", 0), 0)
        self.assertEqual(self.mgr._broker_canary_mismatches.get("u:carol", 0), 0)
        self.assertEqual(set(r3["creditedUsers"]), {"bob", "carol"})

    def test_single_griefer_reject_cannot_destroy_honest_delta_at_round_end(self):
        """Regression test for FalconDD MEDIUM #6."""
        job = self._enqueue()
        t1 = self._lease("user:griefer", "griefer", "10.0.0.5")
        assert t1 is not None
        r1 = self.mgr.submit_result(
            job_id=job.job_id, broker_key="user:griefer", broker_user="griefer", broker_ip="10.0.0.5",
            payload={
                "verifyJobId": job.job_id, "deltaSha256": job.delta_sha256,
                "baseLosses": [2.80, 2.80, 2.80, 2.80], "candLosses": [3.50, 3.50, 3.50, 3.50],
                "evalSeconds": 1.0, "backend": "CUDA", "precision": "bf16",
            },
        )
        self.assertEqual(r1["outcome"], "disputed")
        # Round ends before a 2nd broker can confirm -> unconfirmed 1-vote reject falls back safely!
        drained = self.mgr.drain_round_end()
        self.assertEqual(len(drained), 1)
        self.assertEqual(drained[0]["action"], "fallback_accept")

    def test_trainer_queue_cap_and_state_persistence_across_restart(self):
        # Trainer alice can queue up to max_jobs_per_trainer=4; 5th is capped and counted
        for i in range(4):
            self.assertIsNotNone(self._enqueue(pool_id=f"pa{i}"))
        extra = self.mgr.enqueue(
            pool={"pool_id": "pa4", "adaptive_solo": True, "clients": ["user:alice"], "chunk_idx": 1},
            trainer_key="user:alice", trainer_user="alice", trainer_ip="10.0.0.1",
            delta_path=str(self._make_delta("pa4.bin")), delta_weight=1.0,
            weights_meta={"revision": "rev_1", "step": 100}, model_version="v1.7",
            model_size=1024, engram_params=0, engram_dim=64, engram_buckets=0,
            model_config={"maxSeqLen": 64}, round_num=5, global_step=100, dataset_repo="d",
            valid_chunks=[1, 2, 3], total_chunks=3, sub_chunk_size=1024 * 1024,
            tokens_per_sample=65, token_bytes=2, seq_len=64, train_steps=50, train_batch_size=2,
        )
        self.assertIsNone(extra)
        self.assertEqual(self.mgr.summary()["counters"]["skippedTrainerCap"], 1)

        # Simulate coordinator restart: new manager restores all 4 surviving jobs from disk!
        mgr2 = bv.BrokerVerifyManager(self.cfg, clock=self.clock, state_path=self.state_path)
        restored = mgr2.restore_state()
        self.assertEqual(restored, 4)
        self.assertEqual(mgr2.summary()["pendingJobs"], 4)


class ServerBrokerVerifyRouteTests(unittest.TestCase):
    """Route-level HTTP tests against server.app (skipped in stdlib-only environments)."""

    @classmethod
    def setUpClass(cls):
        try:
            from starlette.testclient import TestClient
            from crowdgpt_server import server
        except Exception as exc:
            raise unittest.SkipTest(f"FastAPI/server runtime unavailable: {exc}")
        cls.TestClient = TestClient
        cls.server = server

    def test_verify_routes_delta_submit_release_and_ban_gate(self):
        srv = self.server
        client = self.TestClient(srv.app)
        orig_mgr = srv.BROKER_VERIFIER
        orig_finalize = srv._finalize_broker_verify_job
        orig_credit = srv._credit_broker_verification
        finalized: list[tuple[str, str]] = []
        credited: list[str] = []

        with tempfile.TemporaryDirectory() as td:
            dp = _write_fake_saved_delta(
                Path(td) / "route_delta.bin",
                base_payload=b"SPK3" + b"\x22" * 64,
                engram_tail=struct.pack("<I", 0),
                node_key="trainer_secret_id",
            )
            cfg = bv.BrokerVerifyConfig(
                enabled=True, eval_windows=4, train_windows=0,
                dispatch_delay_min_s=0.0, dispatch_delay_max_s=0.0,
                require_auth_broker=False, min_broker_contributions=0,
                broker_cooldown_s=0, release_cooldown_s=0,
                required_accepts=2,
            )
            mgr = bv.BrokerVerifyManager(cfg, secret_key=b"s" * 32)
            job = mgr.enqueue(
                pool={"pool_id": "p_route", "adaptive_solo": True, "clients": ["u:trainer"], "chunk_idx": 1},
                trainer_key="u:trainer", trainer_user="trainer", trainer_ip="10.9.0.1",
                delta_path=str(dp), delta_weight=1.0, weights_meta={"revision": "rev_rt", "step": 5},
                model_version="v1.7", model_size=1024, engram_params=0, engram_dim=64, engram_buckets=0,
                model_config={"maxSeqLen": 64}, round_num=1, global_step=5, dataset_repo="d",
                valid_chunks=[1, 2, 3], total_chunks=3, sub_chunk_size=1024 * 1024,
                tokens_per_sample=65, token_bytes=2, seq_len=64, train_steps=10, train_batch_size=2,
            )
            assert job is not None

            srv.BROKER_VERIFIER = mgr
            srv._finalize_broker_verify_job = lambda j, out, vote=None: finalized.append((j.job_id, out))
            srv._credit_broker_verification = lambda u: credited.append(str(u))
            orig_key_fn = srv.get_client_key
            orig_uid_fn = srv._user_id_from_key
            orig_ip_fn = srv.get_client_ip
            active_actor = {"key": "user:b1", "uid": "b1", "ip": "10.9.0.2"}
            srv.get_client_key = lambda req: active_actor["key"]
            srv._user_id_from_key = lambda ck: active_actor["uid"]
            srv.get_client_ip = lambda req: active_actor["ip"]
            try:
                # Unauthorized download without active lease -> 403
                r_unauth = client.get(f"/fl/verify/delta/{job.job_id}")
                self.assertEqual(r_unauth.status_code, 403)

                # Lease #1 -> download anonymized BVD1 -> release cleanly
                t1 = mgr.lease_next(
                    broker_key="user:b1", broker_user="b1", broker_ip="10.9.0.2",
                    backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL, broker_contributions=10,
                )
                self.assertIsNotNone(t1)
                r_dl = client.get(f"/fl/verify/delta/{job.job_id}")
                self.assertEqual(r_dl.status_code, 200)
                self.assertEqual(r_dl.headers.get("X-Delta-Sha256"), job.delta_sha256)
                self.assertNotIn(b"trainer_secret_id", r_dl.content)

                r_rel = client.post("/fl/verify/release", json={"verifyJobId": job.job_id})
                self.assertEqual(r_rel.status_code, 200)
                self.assertTrue(r_rel.json()["released"])

                # Two independent brokers submit agreeing accepts -> finalized synchronously & credited!
                for bkey, buid, bip in [("user:b2", "b2", "10.9.0.3"), ("user:b3", "b3", "10.9.0.4")]:
                    active_actor.update({"key": bkey, "uid": buid, "ip": bip})
                    tk = mgr.lease_next(
                        broker_key=bkey, broker_user=buid, broker_ip=bip,
                        backend="CUDA", vram_gb=16.0, protocol_header=bv.PROTOCOL, broker_contributions=10,
                    )
                    self.assertIsNotNone(tk)
                    r_sub = client.post("/fl/verify/submit", json={
                        "verifyJobId": job.job_id,
                        "deltaSha256": job.delta_sha256,
                        "baseLosses": [2.80, 2.81, 2.79, 2.80],
                        "candLosses": [2.79, 2.80, 2.78, 2.79],
                        "evalSeconds": 1.5,
                        "backend": "CUDA",
                        "precision": "bf16",
                    })
                    self.assertEqual(r_sub.status_code, 200)

                self.assertEqual(finalized, [(job.job_id, "accepted")])
                self.assertEqual(set(credited), {"b2", "b3"})
            finally:
                srv.BROKER_VERIFIER = orig_mgr
                srv._finalize_broker_verify_job = orig_finalize
                srv._credit_broker_verification = orig_credit
                srv.get_client_key = orig_key_fn
                srv._user_id_from_key = orig_uid_fn
                srv.get_client_ip = orig_ip_fn


if __name__ == "__main__":
    unittest.main()
