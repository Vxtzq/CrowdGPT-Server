"""Stdlib-only unit and Monte-Carlo policy tests for Canary Server Mode."""
from __future__ import annotations

import random
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from crowdgpt_server import adaptive_replication as ADAPTIVE_POLICY
from crowdgpt_server import canary as CANARY


def _base_model_cfg(version: str = "v1.8") -> dict:
    return {
        "modelVersion": version,
        "architecture": "CrowdV18",
        "vocabSize": 2048,
        "dim": 64,
        "maxSeqLen": 512,
        "engramBuckets": 128,
        "engramDim": 32,
    }


class CanaryModulePurityTests(unittest.TestCase):
    def test_canary_imports_without_torch_or_fastapi(self):
        code = (
            "import sys; import crowdgpt_server.canary as c; "
            "assert 'torch' not in sys.modules, 'torch imported'; "
            "assert 'fastapi' not in sys.modules, 'fastapi imported'; "
            "print(c.CANARY_TASK_PREFIX)"
        )
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True, text=True, check=True,
        )
        self.assertEqual(proc.stdout.strip(), CANARY.CANARY_TASK_PREFIX)


class CanaryValidationAndIdTests(unittest.TestCase):
    def test_track_id_and_task_id_roundtrip(self):
        tid = CANARY.validate_track_id("V1.8-NorMuon_1")
        self.assertEqual(tid, "v1.8-normuon_1")
        task_id = CANARY.make_canary_task_id(tid, 100001, "p123_abc")
        self.assertTrue(CANARY.is_canary_task_id(task_id))
        self.assertEqual(CANARY.parse_canary_task_id(task_id), tid)
        self.assertFalse(CANARY.is_canary_task_id("round_61_p123_abc"))
        self.assertIsNone(CANARY.parse_canary_task_id("round_61_p123_abc"))

        for bad in ("", "canonical", "a", "bad__sep", "../escape", "has space"):
            with self.assertRaises(ValueError):
                CANARY.validate_track_id(bad)

    def test_model_version_normalization(self):
        self.assertEqual(CANARY.normalize_track_model_version("1.8"), "v1.8")
        self.assertEqual(CANARY.normalize_track_model_version("V1.8-Cand1"), "v1.8-cand1")
        self.assertEqual(CANARY.normalize_track_model_version("v1.7"), "v1.7")
        for bad in ("", "latest", "v1", "../v1.8"):
            with self.assertRaises(ValueError):
                CANARY.normalize_track_model_version(bad)

    def test_solo_eligibility_enforces_trust_graduation(self):
        cfg = ADAPTIVE_POLICY.AdaptiveConfig(enabled=True, min_streak=5, min_rate=0.25)
        self.assertEqual(CANARY.is_solo_eligible_user(None, cfg), (False, "unauthenticated"))
        self.assertEqual(CANARY.is_solo_eligible_user({"stats": {"consecutive_valid": 20}}, cfg, banned=True), (False, "banned"))
        self.assertEqual(CANARY.is_solo_eligible_user({"stats": {"consecutive_valid": 4}}, cfg), (False, "not_solo_graduated"))
        self.assertEqual(
            CANARY.is_solo_eligible_user({"stats": {"consecutive_valid": 10, "adaptive_must_pair": True}}, cfg),
            (False, "sticky_audit"),
        )
        self.assertEqual(
            CANARY.is_solo_eligible_user({"stats": {"consecutive_valid": 6, "byzantine_flags": 0}}, cfg),
            (True, "adaptive_solo_eligible"),
        )
        # Flagged account needs min_streak * (1 + flags) = 10 before solo eligibility returns.
        self.assertEqual(
            CANARY.is_solo_eligible_user({"stats": {"consecutive_valid": 9, "byzantine_flags": 1}}, cfg),
            (False, "not_solo_graduated"),
        )
        self.assertEqual(
            CANARY.is_solo_eligible_user({"power": True, "stats": {"consecutive_valid": 0}}, cfg),
            (True, "power_user"),
        )


class CanaryRegistryAndStickyLeaseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def _make_registry_with_track(self, *, share=0.10, lease_tasks=5, mv="v1.8", status="active"):
        reg = CANARY.CanaryRegistry(self.root, enabled=True)
        track = reg.create_track(
            track_id="v1.8-cand1",
            model_version=mv,
            model_config=_base_model_cfg(mv),
            model_size=100_000,
            engram_buckets=128,
            engram_dim=32,
            canonical_hf_repo_id="CrowdGPT/Crowd-v1.7",
            hf_repo_id="CrowdGPT/Crowd-v1.8-cand1",
            traffic_share=share,
            lease_tasks=lease_tasks,
            status=status,
        )
        return reg, track

    def test_traffic_cap_and_hf_repo_collision_guards(self):
        reg, _ = self._make_registry_with_track(share=0.30)
        # Same HF repo as canonical must fail.
        with self.assertRaises(ValueError):
            reg.create_track(
                track_id="v1.8-bad-hf",
                model_version="v1.8",
                model_config=_base_model_cfg(),
                model_size=100_000,
                engram_buckets=128,
                engram_dim=32,
                canonical_hf_repo_id="CrowdGPT/Crowd-v1.7",
                hf_repo_id="CrowdGPT/Crowd-v1.7",
                traffic_share=0.10,
            )
        # Same HF repo as another active track must fail.
        with self.assertRaises(ValueError):
            reg.create_track(
                track_id="v1.8-dup-hf",
                model_version="v1.8",
                model_config=_base_model_cfg(),
                model_size=100_000,
                engram_buckets=128,
                engram_dim=32,
                canonical_hf_repo_id="CrowdGPT/Crowd-v1.7",
                hf_repo_id="CrowdGPT/Crowd-v1.8-cand1",
                traffic_share=0.10,
            )
        # Pushing total active traffic above 0.50 must fail.
        with self.assertRaises(ValueError):
            reg.create_track(
                track_id="v1.8-overcap",
                model_version="v1.8",
                model_config=_base_model_cfg(),
                model_size=100_000,
                engram_buckets=128,
                engram_dim=32,
                canonical_hf_repo_id="CrowdGPT/Crowd-v1.7",
                hf_repo_id="CrowdGPT/Crowd-v1.8-cand2",
                traffic_share=0.25,
            )

    def test_anti_reroll_hold_and_sticky_lease_lifecycle(self):
        reg, track = self._make_registry_with_track(share=0.10, lease_tasks=3)
        now = 1_700_000_000.0

        # Miss roll -> canonical_roll; subsequent polls MUST stay canonical_hold without re-rolling.
        t, reason = reg.resolve_track_for_client(
            "user:u1", user_id="u1", solo_eligible=True, canonical_locked=False,
            supported_versions={"v1.7", "v1.8"}, fleet_size=40, now=now, rand=lambda: 0.99,
        )
        self.assertIsNone(t)
        self.assertEqual(reason, "canonical_roll")

        for i in range(50):
            # Even with rand=0.0, anti-reroll hold keeps the client on canonical!
            t2, r2 = reg.resolve_track_for_client(
                "user:u1", user_id="u1", solo_eligible=True, canonical_locked=False,
                supported_versions={"v1.7", "v1.8"}, fleet_size=40, now=now + i * 5, rand=lambda: 0.0,
            )
            self.assertIsNone(t2)
            self.assertEqual(r2, "canonical_hold")

        # After canonical task finishes, hold clears -> next roll can grant sticky lease.
        reg.clear_canonical_hold("user:u1")
        t3, r3 = reg.resolve_track_for_client(
            "user:u1", user_id="u1", solo_eligible=True, canonical_locked=False,
            supported_versions={"v1.7", "v1.8"}, fleet_size=40, now=now + 300, rand=lambda: 0.0,
        )
        self.assertIs(t3, track)
        self.assertEqual(r3, "granted_lease")
        self.assertEqual(reg.leases["user:u1"].tasks_remaining, 3)

        # Complete 3 tasks on sticky lease; active task stays sticky even if track pauses mid-task!
        for k in range(3):
            tid = CANARY.make_canary_task_id(track.track_id, track.round_number, f"p{k}")
            reg.mark_task_started("user:u1", track.track_id, tid, now=now + 310 + k * 100)
            if k == 1:
                reg.update_track(track.track_id, {"status": "paused"}, now=now + 415)
                # While active_task_id is in flight, HeartbeatManager /fl/round_status MUST stay on track!
                ta, ra = reg.resolve_track_for_client(
                    "user:u1", user_id="u1", solo_eligible=True, canonical_locked=False,
                    supported_versions={"v1.7", "v1.8"}, fleet_size=40, now=now + 420,
                )
                self.assertEqual(ta.track_id, track.track_id)
                self.assertEqual(ra, "active_task")
                reg.update_track(track.track_id, {"status": "active"}, now=now + 430)
            reg.mark_task_finished("user:u1", tid, accepted=True, consume_task=True)

        # After 3rd task finishes, lease is exhausted and removed cleanly.
        self.assertNotIn("user:u1", reg.leases)

    def test_legacy_and_untrusted_clients_never_routed_to_canary(self):
        reg, _ = self._make_registry_with_track(share=0.25, lease_tasks=4)
        # Legacy v1.7-only client (even if solo-eligible)
        t, r = reg.resolve_track_for_client(
            "user:v17only", user_id="v17only", solo_eligible=True, canonical_locked=False,
            supported_versions={"v1.6", "v1.7"}, fleet_size=40, rand=lambda: 0.0,
        )
        self.assertIsNone(t)
        self.assertEqual(r, "no_compatible_track")

        # Ungraduated / anonymous v1.8 client
        t2, r2 = reg.resolve_track_for_client(
            "ip:1.2.3.4", user_id=None, solo_eligible=False, canonical_locked=False,
            supported_versions={"v1.7", "v1.8"}, fleet_size=40, rand=lambda: 0.0,
        )
        self.assertIsNone(t2)
        self.assertEqual(r2, "not_solo_eligible")

        # Client locked in canonical pool
        t3, r3 = reg.resolve_track_for_client(
            "user:locked", user_id="locked", solo_eligible=True, canonical_locked=True,
            supported_versions={"v1.7", "v1.8"}, fleet_size=40, rand=lambda: 0.0,
        )
        self.assertIsNone(t3)
        self.assertEqual(r3, "canonical_locked")

    def test_sticky_lease_steady_state_share_hits_ten_percent(self):
        # Verify Markov steady-state probability across a 40-GPU solo-eligible fleet over 20,000 tasks.
        reg, track = self._make_registry_with_track(share=0.10, lease_tasks=5)
        rng = random.Random(2026)
        fleet = [f"user:g{i}" for i in range(40)]
        canary_tasks = 0
        total_tasks = 20_000
        now = 1_700_000_000.0
        for step in range(total_tasks):
            ck = fleet[step % len(fleet)]
            t, _ = reg.resolve_track_for_client(
                ck, user_id=ck.split(":")[1], solo_eligible=True, canonical_locked=False,
                supported_versions={"v1.7", "v1.8"}, fleet_size=40,
                eligible_fraction=1.0, now=now + step, rand=rng.random,
            )
            if t is not None:
                canary_tasks += 1
                tid = CANARY.make_canary_task_id(t.track_id, t.round_number, f"p{step}")
                reg.mark_task_started(ck, t.track_id, tid, now=now + step)
                # Concurrency cap must NEVER exceed ceil(40 * 0.10) == 4!
                self.assertLessEqual(reg.active_lease_counts(now=now + step).get(t.track_id, 0), 4)
                reg.mark_task_finished(ck, tid, accepted=True, consume_task=True)
            else:
                reg.clear_canonical_hold(ck)
        frac = canary_tasks / total_tasks
        # Concurrency cap slightly trims burst tails around 10%, so expected steady share is ~7.5%-11%.
        self.assertGreater(frac, 0.065, f"canary share too low: {frac:.4f}")
        self.assertLess(frac, 0.115, f"canary share exceeded target: {frac:.4f}")

    def test_disjoint_round_namespaces_and_admin_pin(self):
        reg, t1 = self._make_registry_with_track(share=0.10, lease_tasks=3)
        t2 = reg.create_track(
            track_id="v1.8-cand2",
            model_version="v1.8",
            model_config=_base_model_cfg("v1.8"),
            model_size=100_000,
            engram_buckets=128,
            engram_dim=32,
            canonical_hf_repo_id="CrowdGPT/Crowd-v1.7",
            hf_repo_id="CrowdGPT/Crowd-v1.8-cand2",
            traffic_share=0.10,
            status="paused",
        )
        self.assertEqual(t1.round_number, 100_001)
        self.assertEqual(t2.round_number, 200_001)
        self.assertNotEqual(t1.round_number, t2.round_number)

        # Admin pin routes a specific user even onto a paused track (for private smoke test)
        # as long as the client advertises v1.8. Uses real server client_key format `user:<uid>:dev:<dev>`.
        reg.set_pin("user:dev1", "v1.8-cand2")
        chosen, reason = reg.resolve_track_for_client(
            "user:dev1:dev:devA", user_id="dev1", solo_eligible=False, canonical_locked=False,
            supported_versions={"v1.7", "v1.8"}, fleet_size=40,
        )
        self.assertEqual(chosen.track_id, "v1.8-cand2")
        self.assertEqual(reason, "admin_pin")

        # Complete Task #1 on the paused track and verify Task #2 stays "admin_pin" (not dropped on paused track!).
        tid1 = CANARY.make_canary_task_id(chosen.track_id, chosen.round_number, "p1")
        reg.mark_task_started("user:dev1:dev:devA", chosen.track_id, tid1)
        reg.mark_task_finished("user:dev1:dev:devA", tid1, accepted=True, consume_task=True)
        chosen2, reason2 = reg.resolve_track_for_client(
            "user:dev1:dev:devA", user_id="dev1", solo_eligible=False, canonical_locked=False,
            supported_versions={"v1.7", "v1.8"}, fleet_size=40,
        )
        self.assertEqual(chosen2.track_id, "v1.8-cand2")
        self.assertEqual(reason2, "admin_pin")

        # Unpinning user:dev1 cleans up the user:dev1:dev:devA lease!
        reg.set_pin("user:dev1", None)
        self.assertNotIn("user:dev1:dev:devA", reg.leases)

        # Incompatible client is STILL protected even if pinned!
        reg.set_pin("user:dev1", "v1.8-cand2")
        chosen_bad, _ = reg.resolve_track_for_client(
            "user:dev1:dev:devB", user_id="dev1", solo_eligible=True, canonical_locked=False,
            supported_versions={"v1.7"}, fleet_size=40,
        )
        self.assertIsNone(chosen_bad)

    def test_device_rotation_cannot_reroll_or_bypass_user_lease_cap(self):
        reg, track = self._make_registry_with_track(share=0.20, lease_tasks=4)
        now = 1_700_000_000.0
        # Device 1 rolls canonical -> hold is keyed by user:u1.
        t, r = reg.resolve_track_for_client(
            "user:u1:dev:d1", user_id="u1", solo_eligible=True, canonical_locked=False,
            supported_versions={"v1.7", "v1.8"}, fleet_size=40, now=now, rand=lambda: 0.99,
        )
        self.assertIsNone(t)
        self.assertEqual(r, "canonical_roll")
        # Rotating X-Client-Device to d2 still hits canonical_hold even with rand=0.0!
        t2, r2 = reg.resolve_track_for_client(
            "user:u1:dev:d2", user_id="u1", solo_eligible=True, canonical_locked=False,
            supported_versions={"v1.7", "v1.8"}, fleet_size=40, now=now + 10, rand=lambda: 0.0,
        )
        self.assertIsNone(t2)
        self.assertEqual(r2, "canonical_hold")

        # User u2 grabs 1 lease on devA -> max_leases_per_user=1 blocks devB from grabbing a 2nd lease!
        tu2, ru2 = reg.resolve_track_for_client(
            "user:u2:dev:devA", user_id="u2", solo_eligible=True, canonical_locked=False,
            supported_versions={"v1.7", "v1.8"}, fleet_size=40, now=now, rand=lambda: 0.0,
        )
        self.assertIs(tu2, track)
        self.assertEqual(ru2, "granted_lease")
        tu2b, ru2b = reg.resolve_track_for_client(
            "user:u2:dev:devB", user_id="u2", solo_eligible=True, canonical_locked=False,
            supported_versions={"v1.7", "v1.8"}, fleet_size=40, now=now + 1, rand=lambda: 0.0,
        )
        self.assertIsNone(tu2b)
        self.assertEqual(ru2b, "concurrency_cap")

    def test_overlapping_task_finish_preserves_newer_active_task_and_no_midround_flip(self):
        reg, track = self._make_registry_with_track(share=0.10, lease_tasks=1)
        now = 1_700_000_000.0
        # allow_new_lease=False (e.g. /fl/task without prior /fl/round_status lease) must NEVER grant a lease.
        t_no, _ = reg.resolve_track_for_client(
            "user:fresh:dev:d1", user_id="fresh", solo_eligible=True, canonical_locked=False,
            supported_versions={"v1.7", "v1.8"}, fleet_size=40, allow_new_lease=False, now=now, rand=lambda: 0.0,
        )
        self.assertIsNone(t_no)

        # Grant a lease, start task1, then start task2 (simulating round rollover while task1 uploads in background).
        t, _ = reg.resolve_track_for_client(
            "user:bg:dev:d1", user_id="bg", solo_eligible=True, canonical_locked=False,
            supported_versions={"v1.7", "v1.8"}, fleet_size=40, now=now, rand=lambda: 0.0,
        )
        self.assertIs(t, track)
        tid1 = CANARY.make_canary_task_id(track.track_id, 100001, "p1")
        tid2 = CANARY.make_canary_task_id(track.track_id, 100002, "p2")
        reg.mark_task_started("user:bg:dev:d1", track.track_id, tid1, now=now + 1)
        reg.mark_task_started("user:bg:dev:d1", track.track_id, tid2, now=now + 2)
        # Task 1 finishes while task 2 is active -> must NOT pop lease or clobber active_task_id!
        reg.mark_task_finished("user:bg:dev:d1", tid1, accepted=True, consume_task=True)
        lease = reg.get_lease("user:bg:dev:d1")
        self.assertIsNotNone(lease)
        self.assertEqual(lease.active_task_id, tid2)
        # Task 2 finishes -> now lease exhausts cleanly.
        reg.mark_task_finished("user:bg:dev:d1", tid2, accepted=True, consume_task=True)
        self.assertIsNone(reg.get_lease("user:bg:dev:d1"))

    def test_eval_url_ssrf_guard(self):
        self.assertEqual(CANARY.validate_eval_url(""), "")
        self.assertEqual(CANARY.validate_eval_url("http://127.0.0.1:7400"), "http://127.0.0.1:7400")
        self.assertEqual(CANARY.validate_eval_url("http://localhost:7400/eval"), "http://localhost:7400/eval")
        self.assertEqual(
            CANARY.validate_eval_url("https://eval.internal:8443", allowed_hosts=["eval.internal"]),
            "https://eval.internal:8443",
        )
        for bad in (
            "file:///etc/passwd",
            "ftp://127.0.0.1/eval",
            "http://user:pass@127.0.0.1:7400",
            "http://169.254.169.254/latest/meta-data/",
            "http://0.0.0.0:7400",
            "http://evil.example.com/eval",
            "http://127.0.0.1:7400/eval?foo=bar",
            "http://127.0.0.1:7400/other#",
            "http://[::ffff:169.254.169.254]:80/latest/meta-data/",
        ):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    CANARY.validate_eval_url(bad)

    def test_lifecycle_states_persisted_killswitch_spk3_and_multi_track_cap(self):
        reg = CANARY.CanaryRegistry(self.root, enabled=True)
        t = reg.create_track(
            track_id="v1.8-init",
            model_version="v1.8",
            model_config=_base_model_cfg("v1.8"),
            model_size=100_000,
            engram_buckets=128,
            engram_dim=32,
            status="initializing",
            traffic_share=0.25,
            use_spk3=True,
        )
        # use_spk3 auto-requires "spk3" capability and cannot be removed by update_track.
        self.assertIn("spk3", t.required_capabilities)
        # Initializing track is never routed to.
        chosen, _ = reg.resolve_track_for_client(
            "user:u1:dev:d1", user_id="u1", solo_eligible=True, canonical_locked=False,
            supported_versions={"v1.8"}, capabilities={"spk3"}, fleet_size=40, rand=lambda: 0.0,
        )
        self.assertIsNone(chosen)
        reg.finish_initializing("v1.8-init", "active")
        # Updating target_lr signals momentum reset; updating traffic_share does not.
        _, reset1 = reg.update_track("v1.8-init", {"required_capabilities": [], "target_lr": 2e-4})
        self.assertTrue(reset1)
        self.assertIn("spk3", reg.get_track("v1.8-init").required_capabilities)
        _, reset2 = reg.update_track("v1.8-init", {"traffic_share": 0.25})
        self.assertFalse(reset2)

        # Second track at 0.25 with eligible_fraction=0.20: aggregate f_eff capped at MAX_TOTAL_TRAFFIC_SHARE (0.50).
        reg.create_track(
            track_id="v1.8-second",
            model_version="v1.8",
            model_config=_base_model_cfg("v1.8"),
            model_size=100_000,
            engram_buckets=128,
            engram_dim=32,
            status="active",
            traffic_share=0.25,
            lease_tasks=1,
        )
        reg.update_track("v1.8-init", {"lease_tasks": 1})
        # With draw=0.55 (> 0.50 aggregate cap for K=1), must roll canonical even when eligible_fraction=0.20!
        chosen_cap, reason_cap = reg.resolve_track_for_client(
            "user:u3:dev:d1", user_id="u3", solo_eligible=True, canonical_locked=False,
            supported_versions={"v1.8"}, capabilities={"spk3"}, fleet_size=40,
            eligible_fraction=0.20, rand=lambda: 0.55,
        )
        self.assertIsNone(chosen_cap)
        self.assertEqual(reason_cap, "canonical_roll")

        # Promotion fence & abort_promotion.
        _, prev_st = reg.begin_promotion("v1.8-init")
        self.assertEqual(reg.get_track("v1.8-init").status, "promoting")
        reg.abort_promotion("v1.8-init", prev_st)
        self.assertEqual(reg.get_track("v1.8-init").status, "active")

        # Retired track cannot be resurrected.
        reg.update_track("v1.8-second", {"status": "retired"})
        with self.assertRaises(ValueError):
            reg.update_track("v1.8-second", {"status": "active"})

        # CanaryRegistry starts disabled by default until explicitly enabled.
        with tempfile.TemporaryDirectory() as d_def:
            reg_def = CANARY.CanaryRegistry(Path(d_def))
            self.assertFalse(reg_def.enabled)
            reg_def.create_track(
                track_id="v1.8-staged",
                model_version="v1.8",
                model_config=_base_model_cfg("v1.8"),
                model_size=100_000,
                engram_buckets=128,
                engram_dim=32,
                status="active",
                traffic_share=0.25,
            )
            reg_def.set_pin("user:pinned", "v1.8-staged")
            # Disabled blocks BOTH random traffic and admin pins!
            c_rand, r_rand = reg_def.resolve_track_for_client(
                "user:u0:dev:d1", user_id="u0", solo_eligible=True, canonical_locked=False,
                supported_versions={"v1.8"}, fleet_size=40, rand=lambda: 0.0,
            )
            self.assertIsNone(c_rand)
            self.assertEqual(r_rand, "canary_disabled")
            c_pin, r_pin = reg_def.resolve_track_for_client(
                "user:pinned:dev:d1", user_id="pinned", solo_eligible=True, canonical_locked=False,
                supported_versions={"v1.8"}, fleet_size=40, rand=lambda: 0.0,
            )
            self.assertIsNone(c_pin)
            self.assertEqual(r_pin, "canary_disabled")
            # Creating tracks while disabled did NOT lock enabled=False; env enabled=True activates cleanly.
            reg_env_on = CANARY.CanaryRegistry(Path(d_def), enabled=True)
            self.assertTrue(reg_env_on.enabled)
            # Explicit set_enabled(True) persists across default (enabled=False) restarts.
            reg_def.set_enabled(True)
            reg_reloaded_def = CANARY.CanaryRegistry(Path(d_def))
            self.assertTrue(reg_reloaded_def.enabled)

        # Persisted enabled=False kill-switch survives reload!
        reg.set_enabled(False)
        reg_reloaded = CANARY.CanaryRegistry(self.root, enabled=True)
        self.assertFalse(reg_reloaded.enabled)
        # env_hard_disable overrides persisted enabled=True and blocks re-enabling via API.
        reg_reloaded.set_enabled(True)
        reg_hard_off = CANARY.CanaryRegistry(self.root, enabled=False, env_hard_disable=True)
        self.assertFalse(reg_hard_off.enabled)
        with self.assertRaises(ValueError):
            reg_hard_off.set_enabled(True)

        # revoke_user clears all devices & pins for that account.
        reg_reloaded.set_pin("user:badu", "v1.8-init")
        reg_reloaded.resolve_track_for_client(
            "user:badu:dev:g1", user_id="badu", solo_eligible=True, canonical_locked=False,
            supported_versions={"v1.8"}, capabilities={"spk3"}, fleet_size=40,
        )
        self.assertTrue(reg_reloaded.has_leased_client_fast("user:badu:dev:g1"))
        self.assertIsNotNone(reg_reloaded.get_lease("user:badu:dev:g1"))
        self.assertEqual(reg_reloaded.revoke_user("badu", clear_pins=True), 1)
        self.assertFalse(reg_reloaded.has_leased_client_fast("user:badu:dev:g1"))
        self.assertIsNone(reg_reloaded.get_lease("user:badu:dev:g1"))
        self.assertNotIn("user:badu", reg_reloaded.pins)

        # Creating an initializing->paused track with share=0.40 does NOT exceed active traffic cap!
        t_paused = reg_reloaded.create_track(
            track_id="v1.8-paused-hi",
            model_version="v1.8",
            model_config=_base_model_cfg("v1.8"),
            model_size=100_000,
            engram_buckets=128,
            engram_dim=32,
            status="initializing",
            traffic_share=0.40,
        )
        reg_reloaded.finish_initializing(t_paused.track_id, "paused")
        self.assertEqual(reg_reloaded.get_track(t_paused.track_id).status, "paused")

    def test_distinct_user_solo_ref_stats_resists_single_user_sybil_shift(self):
        ref = CANARY.SoloRefStats(model_size=10_000, max_entries=16, profile_bands=4)
        honest_prof = [1.0, 1.0, 1.0, 1.0]
        for uid in ("u1", "u2", "u3"):
            self.assertTrue(ref.record(user_id=uid, norm=10.0, opt_steps=16, band_norms=honest_prof))
        self.assertEqual(ref.count, 3)

        # One compromised veteran submits 25 huge deltas: must only hold 1 slot, never dominating median!
        bad_prof = [100.0, 0.0, 0.0, 0.0]
        for _ in range(25):
            ref.record(user_id="attacker", norm=1000.0, opt_steps=16, band_norms=bad_prof)
        self.assertEqual(ref.count, 4)
        # Median of [2.5, 2.5, 2.5, 250.0] is still 2.5!
        self.assertAlmostEqual(ref.median_rate(), 2.5, places=6)

        # Round-trip persistence
        p = self.root / "solo_ref.json"
        ref.save(p)
        loaded = CANARY.SoloRefStats.load(p, model_size=10_000, max_entries=16, profile_bands=4)
        self.assertEqual(loaded.count, 4)
        self.assertAlmostEqual(loaded.median_rate(), 2.5, places=6)

    def test_canonical_override_persistence_and_promotion_state(self):
        reg, t1 = self._make_registry_with_track(share=0.10)
        reg.create_track(
            track_id="v1.8-cand2",
            model_version="v1.8",
            model_config=_base_model_cfg("v1.8"),
            model_size=100_000,
            engram_buckets=128,
            engram_dim=32,
            canonical_hf_repo_id="CrowdGPT/Crowd-v1.7",
            hf_repo_id="CrowdGPT/Crowd-v1.8-cand2",
            traffic_share=0.10,
        )
        ov = CANARY.CanonicalOverride(
            track_id="v1.8-cand1",
            model_version="v1.8",
            model_config=_base_model_cfg("v1.8"),
            state_dir=str(self.root / "tracks" / "v1.8-cand1"),
            hf_repo_id="CrowdGPT/Crowd-v1.8-cand1",
            dataset_repo_id="CrowdGPT/CrowdGPT-v2-600B",
            target_lr=4e-4,
            target_warmup_steps=10,
            target_local_steps=500,
        )
        CANARY.save_canonical_override(self.root, ov)
        loaded_ov = CANARY.load_canonical_override(self.root)
        self.assertIsNotNone(loaded_ov)
        self.assertEqual(loaded_ov.track_id, "v1.8-cand1")
        self.assertEqual(loaded_ov.model_version, "v1.8")

        reg.mark_promoted("v1.8-cand1", retire_others=True)
        # Reload from disk and verify durable promotion & sibling retirement.
        reg2 = CANARY.CanaryRegistry(self.root, enabled=True)
        self.assertEqual(reg2.tracks["v1.8-cand1"].status, "promoted")
        self.assertEqual(reg2.tracks["v1.8-cand2"].status, "retired")
        self.assertEqual(len(reg2.promotion_history), 1)
        self.assertTrue(CANARY.clear_canonical_override(self.root))
        self.assertIsNone(CANARY.load_canonical_override(self.root))


if __name__ == "__main__":
    unittest.main()
