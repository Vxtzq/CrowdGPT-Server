"""Unit tests for automatic Hugging Face ~5B-token milestone preservation and history squashing."""
from __future__ import annotations

import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace

from crowdgpt_server.hf_maintenance import MaintenanceManager, milestone_branch_name


class FakeHfApi:
    """In-memory mock of the subset of huggingface_hub.HfApi used by MaintenanceManager."""

    def __init__(self, *, main_commits=12, existing_branches=(), fail_on=None):
        self.branches: dict[str, list[str]] = {
            "main": [f"{i:040x}" for i in range(main_commits, 0, -1)],
        }
        for b in existing_branches:
            self.branches[b] = [f"{999:040x}"]
        self.fail_on = set(fail_on or ())
        self.calls: list[tuple] = []
        self._seq = 1000

    def _next_sha(self) -> str:
        self._seq += 1
        return f"{self._seq:040x}"

    def list_repo_refs(self, *, repo_id, repo_type="model"):
        self.calls.append(("list_repo_refs", repo_id))
        if "list_repo_refs" in self.fail_on:
            raise RuntimeError("transient list_repo_refs error")
        return SimpleNamespace(
            branches=[SimpleNamespace(name=n, target_commit=cs[0]) for n, cs in self.branches.items()]
        )

    def create_branch(self, *, repo_id, branch, revision=None, repo_type="model", exist_ok=False):
        self.calls.append(("create_branch", branch, revision))
        if "create_branch" in self.fail_on:
            raise RuntimeError("403 create_branch denied")
        if branch in self.branches and not exist_ok:
            raise RuntimeError(f"branch {branch} exists")
        self.branches[branch] = [revision or self.branches["main"][0], *self.branches["main"][1:]]

    def super_squash_history(self, *, repo_id, branch="main", repo_type="model", commit_message=None):
        self.calls.append(("super_squash_history", branch, commit_message))
        if f"squash:{branch}" in self.fail_on or "super_squash_history" in self.fail_on:
            raise RuntimeError(f"502 squash failed on {branch}")
        self.branches[branch] = [self._next_sha()]

    def list_repo_commits(self, *, repo_id, revision="main", repo_type="model"):
        self.calls.append(("list_repo_commits", revision))
        return [SimpleNamespace(commit_id=sha) for sha in self.branches.get(revision, [])]


class HfMaintenanceTests(unittest.TestCase):
    def test_milestone_branch_name_formatting(self):
        self.assertEqual(milestone_branch_name(5_000_000_000), "milestone-5b")
        self.assertEqual(milestone_branch_name(35_000_000_000), "milestone-35b")
        self.assertEqual(milestone_branch_name(2_500_000_000), "milestone-2p5b")
        self.assertEqual(milestone_branch_name(500_000_000), "milestone-500m")

    def test_creates_verified_orphan_milestone_and_squashes_main_atomically(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "hf_maintenance.json"
            mgr = MaintenanceManager(
                state_path,
                milestone_tokens=5_000_000_000,
                auto_squash_hours=24.0,
                min_commits=8,
            )
            api = FakeHfApi(main_commits=14)
            orig_rev = api.branches["main"][0]
            lock = threading.Lock()

            # Intermediate upload must be a complete no-op
            self.assertFalse(mgr.squash_due(intermediate=True, now=10_000.0))
            rev, squashed, info = mgr.run_after_full_upload(
                api, "CrowdGPT/Crowd-v1.7", orig_rev,
                step=6100, round_num=70, total_tokens=35_120_000_000,
                intermediate=True, status_lock=lock, now=10_000.0,
            )
            self.assertEqual(rev, orig_rev)
            self.assertFalse(squashed)
            self.assertEqual(api.calls, [])

            # Round-end full upload at 35.12B creates milestone-35b (1 commit) AND squashes main!
            self.assertTrue(mgr.squash_due(intermediate=False, now=10_000.0))
            new_rev, squashed, info = mgr.run_after_full_upload(
                api, "CrowdGPT/Crowd-v1.7", orig_rev,
                step=6100, round_num=70, total_tokens=35_120_000_000,
                intermediate=False, status_lock=lock, now=10_000.0,
            )
            self.assertTrue(squashed)
            self.assertTrue(info["milestoneCreated"])
            self.assertEqual(info["milestoneBranch"], "milestone-35b")
            self.assertEqual(info["commitsBefore"], 14)
            self.assertNotEqual(new_rev, orig_rev)
            self.assertEqual(len(api.branches["milestone-35b"]), 1)
            self.assertEqual(len(api.branches["main"]), 1)
            self.assertEqual(api.branches["main"][0], new_rev)

            # State persists across manager restarts; neither milestone nor squash re-runs within 24h
            mgr2 = MaintenanceManager(
                state_path,
                milestone_tokens=5_000_000_000,
                auto_squash_hours=24.0,
                min_commits=8,
            )
            self.assertFalse(mgr2.squash_due(intermediate=False, now=10_000.0 + 3600.0))
            self.assertEqual(mgr2.status()["milestoneCount"], 1)
            self.assertEqual(mgr2.status()["milestones"], ["milestone-35b"])
            self.assertEqual(mgr2.status()["squashCount"], 1)
            self.assertIsNone(mgr2.next_milestone_bucket(38_900_000_000))
            self.assertEqual(mgr2.next_milestone_bucket(40_050_000_000), 40_000_000_000)

    def test_first_boot_mid_interval_seeds_without_mislabeling_older_milestone(self):
        with tempfile.TemporaryDirectory() as tmp:
            state_path = Path(tmp) / "hf_maintenance.json"
            mgr = MaintenanceManager(
                state_path,
                milestone_tokens=5_000_000_000,
                auto_squash_hours=0.0,
            )
            # Booting at 33.8B tokens is 3.8B past 30B (> 1B tolerance): must NOT tag as milestone-30b
            self.assertIsNone(mgr.next_milestone_bucket(33_800_000_000))
            self.assertEqual(mgr.status()["lastMilestoneBucket"], 30_000_000_000)
            # Crossing 35.0B triggers milestone-35b cleanly!
            self.assertEqual(mgr.next_milestone_bucket(35_020_000_000), 35_000_000_000)

    def test_milestone_failure_aborts_main_squash_and_preserves_upload_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = MaintenanceManager(
                Path(tmp) / "hf_maintenance.json",
                milestone_tokens=5_000_000_000,
                auto_squash_hours=24.0,
                min_commits=4,
            )
            api = FakeHfApi(main_commits=10, fail_on={"create_branch"})
            orig_rev = api.branches["main"][0]

            rev, squashed, info = mgr.run_after_full_upload(
                api, "CrowdGPT/Crowd-v1.7", orig_rev,
                step=6100, round_num=70, total_tokens=35_050_000_000,
                intermediate=False, now=20_000.0,
            )
            self.assertEqual(rev, orig_rev)
            self.assertFalse(squashed)
            self.assertFalse(info["milestoneCreated"])
            # Main must NOT have been squashed when milestone archiving failed!
            self.assertEqual(len(api.branches["main"]), 10)
            self.assertNotIn("milestone-35b", api.branches)

    def test_existing_milestone_branch_is_not_overwritten_and_min_commits_skips_squash(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = MaintenanceManager(
                Path(tmp) / "hf_maintenance.json",
                milestone_tokens=5_000_000_000,
                auto_squash_hours=24.0,
                min_commits=10,
            )
            api = FakeHfApi(main_commits=5, existing_branches=["milestone-35b"])
            orig_rev = api.branches["main"][0]
            orig_ms_sha = api.branches["milestone-35b"][0]

            rev, squashed, info = mgr.run_after_full_upload(
                api, "CrowdGPT/Crowd-v1.7", orig_rev,
                step=6100, round_num=70, total_tokens=35_050_000_000,
                intermediate=False, now=30_000.0,
            )
            self.assertEqual(rev, orig_rev)
            self.assertFalse(squashed)
            self.assertFalse(info["milestoneCreated"])
            # Existing branch left untouched; min_commits=10 skipped squashing 5 commits
            self.assertEqual(api.branches["milestone-35b"][0], orig_ms_sha)
            self.assertEqual(len(api.branches["main"]), 5)
            self.assertEqual(mgr.status()["lastMilestoneBucket"], 35_000_000_000)

    def test_main_squash_failure_returns_original_revision_without_raising(self):
        with tempfile.TemporaryDirectory() as tmp:
            mgr = MaintenanceManager(
                Path(tmp) / "hf_maintenance.json",
                milestone_tokens=0,
                auto_squash_hours=24.0,
                min_commits=4,
            )
            api = FakeHfApi(main_commits=12, fail_on={"squash:main"})
            orig_rev = api.branches["main"][0]

            rev, squashed, info = mgr.run_after_full_upload(
                api, "CrowdGPT/Crowd-v1.7", orig_rev,
                step=6100, round_num=70, total_tokens=36_000_000_000,
                intermediate=False, now=40_000.0,
            )
            self.assertEqual(rev, orig_rev)
            self.assertFalse(squashed)
            self.assertFalse(info["mainSquashed"])

    def test_upload_to_huggingface_integration_squashes_and_reanchors_cleanly(self):
        import contextlib
        from unittest import mock

        try:
            import torch
            from crowdgpt_server import server as srv
        except ImportError as exc:
            self.skipTest(f"needs torch and server: {exc}")

        with tempfile.TemporaryDirectory() as tmp:
            tpath = Path(tmp)
            mgr = MaintenanceManager(
                tpath / "hf_maintenance.json",
                milestone_tokens=5_000_000_000,
                auto_squash_hours=24.0,
                min_commits=4,
            )
            api = FakeHfApi(main_commits=10)
            published_rev = api.branches["main"][0]
            prepare_retries: list[bool] = []
            advertised_revs: list[tuple] = []
            remembered_revs: list[str] = []
            events: list[tuple] = []
            fake_diff = SimpleNamespace(
                mode="paired",
                anchor=("old_anchor", 100, {}, tpath),
                since_full=2,
                prepare=lambda _d, _s, _i, retry=False: (prepare_retries.append(bool(retry)), None)[1],
                remember=lambda _d, r, _s, _fi, _m: remembered_revs.append(r),
            )
            old_ring = list(srv._HF_REVISIONS)
            try:
                srv._HF_REVISIONS[:] = [{"revision": "dead" * 10, "step": 5000, "files": {}}]
                with contextlib.ExitStack() as stack:
                    for attr, val in (
                        ("HF_ENABLED", True),
                        ("HF_TOKEN", "hf_test_token"),
                        ("HF_REPO_ID", "CrowdGPT/Crowd-v1.7"),
                        ("CHECKPOINT_DIR", tpath),
                        ("DATA_DIR", tpath),
                        ("MODEL_SIZE", 8),
                        ("ENG_PARAMS", 4),
                        ("global_weights", torch.zeros(8)),
                        ("global_engram_weights", torch.zeros(4)),
                        ("global_step", 6100),
                        ("HF_FP32_UPLOAD_HOURS", -1.0),
                        ("WEIGHT_EMA_UPLOAD_HOURS", -1.0),
                        ("_HF_DIFF", fake_diff),
                        ("_HF_MAINT", mgr),
                        ("HfApi", lambda **_kw: api),
                        ("_wsd_metadata", lambda: {"wsdProgress": {"tokens": 35_050_000_000}}),
                        ("_save_flat_safetensors_torch", lambda *_a: None),
                        ("_drop_page_cache", lambda *_a, **_kw: None),
                        ("_free_disk_bytes", lambda: 10**12),
                        ("_avail_mem_gb", lambda: 16.0),
                        ("_set_hf_revision", lambda r, s, d=None: (advertised_revs.append((r, s, d)), True)[1]),
                        ("PUB", SimpleNamespace(event=lambda *a, **k: events.append((a, k)))),
                    ):
                        stack.enter_context(mock.patch.object(srv, attr, val))
                    with mock.patch.object(
                        srv.checkpoint_diff,
                        "publish",
                        lambda *_a, **_kw: SimpleNamespace(oid=published_rev),
                    ):
                        ok = srv.upload_to_huggingface(retries=1, intermediate=False)

                self.assertTrue(ok)
                # Forced clean full upload (retry=True) so squashed main has no dead diff baseRevision
                self.assertEqual(prepare_retries, [True])
                # Stale pre-squash revisions cleared and anchor reset before advertising the new SHA
                self.assertEqual(srv._HF_REVISIONS, [])
                self.assertIsNone(fake_diff.anchor)
                self.assertEqual(fake_diff.since_full, 0)
                self.assertEqual(len(api.branches["milestone-35b"]), 1)
                self.assertEqual(len(api.branches["main"]), 1)
                squashed_rev = api.branches["main"][0]
                self.assertNotEqual(squashed_rev, published_rev)
                self.assertEqual(advertised_revs, [(squashed_rev, 6100, None)])
                self.assertEqual(remembered_revs, [squashed_rev])
                maint_events = [k for a, k in events if a and a[0] == "hf_maintenance"]
                self.assertEqual(len(maint_events), 1)
                self.assertEqual(maint_events[0]["milestone"], "milestone-35b")
                self.assertTrue(maint_events[0]["squashed"])
            finally:
                srv._HF_REVISIONS[:] = old_ring


if __name__ == "__main__":
    unittest.main()
