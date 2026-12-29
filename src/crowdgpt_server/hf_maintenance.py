"""Automatic Hugging Face milestone preservation and history squashing.

Prevents unbounded Hugging Face Hub LFS storage growth on long-running training repos
(e.g. CrowdGPT/Crowd-v1.7) while preserving ~5B-token checkpoint milestones as compact
single-commit orphan branches (`milestone-5b`, `milestone-10b`, ...).

All Hub mutations are called strictly under `hf_upload_lock` after a successful
round-end full checkpoint upload (`intermediate=False`), before advertising the new
revision to training clients. Any Hub error is caught and logged so maintenance never
blocks or fails a checkpoint publish.
"""
from __future__ import annotations

import contextlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Any, Callable, Optional

LOG = logging.getLogger("server")

DEFAULT_MILESTONE_TOKENS = 5_000_000_000
DEFAULT_AUTO_SQUASH_HOURS = 24.0
DEFAULT_SQUASH_MIN_COMMITS = 8


def _env_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def milestone_branch_name(bucket_tokens: int) -> str:
    """Format a token bucket as a clean git branch name (`5_000_000_000` -> `milestone-5b`)."""
    val = max(1, int(bucket_tokens))
    if val % 1_000_000_000 == 0:
        return f"milestone-{val // 1_000_000_000}b"
    if val >= 1_000_000_000:
        gb = f"{val / 1_000_000_000:.2f}".rstrip("0").rstrip(".").replace(".", "p")
        return f"milestone-{gb}b"
    if val % 1_000_000 == 0:
        return f"milestone-{val // 1_000_000}m"
    return f"milestone-{val}"


class MaintenanceManager:
    """Tracks preserved milestone branches and periodic `main` history squashes."""

    @classmethod
    def from_env(cls, state_file: Path, *, enabled: bool = True) -> "MaintenanceManager":
        milestone_tokens = max(0, _env_int("CROWDGPT_HF_MILESTONE_TOKENS", DEFAULT_MILESTONE_TOKENS))
        auto_squash_hours = _env_float("CROWDGPT_HF_AUTO_SQUASH_HOURS", DEFAULT_AUTO_SQUASH_HOURS)
        min_commits = max(2, _env_int("CROWDGPT_HF_SQUASH_MIN_COMMITS", DEFAULT_SQUASH_MIN_COMMITS))
        if not enabled:
            milestone_tokens = 0
            auto_squash_hours = 0.0
        return cls(
            state_file=Path(state_file),
            milestone_tokens=milestone_tokens,
            auto_squash_hours=auto_squash_hours,
            min_commits=min_commits,
        )

    def __init__(
        self,
        state_file: Path,
        *,
        milestone_tokens: int = DEFAULT_MILESTONE_TOKENS,
        auto_squash_hours: float = DEFAULT_AUTO_SQUASH_HOURS,
        min_commits: int = DEFAULT_SQUASH_MIN_COMMITS,
    ) -> None:
        self.state_file = Path(state_file)
        self.milestone_tokens = max(0, int(milestone_tokens))
        self.auto_squash_hours = float(auto_squash_hours)
        self.min_commits = max(2, int(min_commits))
        self._state: dict[str, Any] = {
            "lastMilestoneBucket": 0,
            "lastSquashAt": 0.0,
            "lastSquashRevision": None,
            "lastSquashStep": 0,
            "squashCount": 0,
            "milestones": {},
        }
        self._load()

    def _load(self) -> None:
        try:
            if self.state_file.exists():
                raw = json.loads(self.state_file.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    self._state["lastMilestoneBucket"] = int(raw.get("lastMilestoneBucket") or 0)
                    self._state["lastSquashAt"] = float(raw.get("lastSquashAt") or 0.0)
                    self._state["lastSquashRevision"] = raw.get("lastSquashRevision")
                    self._state["lastSquashStep"] = int(raw.get("lastSquashStep") or 0)
                    self._state["squashCount"] = int(raw.get("squashCount") or 0)
                    if isinstance(raw.get("milestones"), dict):
                        self._state["milestones"] = dict(raw["milestones"])
        except Exception as exc:
            LOG.warning("Could not load HF maintenance state %s: %s", self.state_file, exc)

    def _save(self) -> None:
        try:
            self.state_file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.state_file.with_name(self.state_file.name + ".tmp")
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(self._state, f, indent=2, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, self.state_file)
        except Exception as exc:
            LOG.warning("Could not persist HF maintenance state %s: %s", self.state_file, exc)

    def status(self) -> dict[str, Any]:
        return {
            "milestoneTokens": self.milestone_tokens,
            "autoSquashHours": self.auto_squash_hours,
            "minCommits": self.min_commits,
            "lastMilestoneBucket": int(self._state.get("lastMilestoneBucket") or 0),
            "lastSquashAt": self._state.get("lastSquashAt") or 0.0,
            "lastSquashRevision": self._state.get("lastSquashRevision"),
            "lastSquashStep": int(self._state.get("lastSquashStep") or 0),
            "squashCount": int(self._state.get("squashCount") or 0),
            "milestoneCount": len(self._state.get("milestones") or {}),
            "milestones": sorted((self._state.get("milestones") or {}).keys()),
        }

    def squash_due(self, *, intermediate: bool, now: Optional[float] = None) -> bool:
        """True when a round-end full upload should check & squash `main` commit history."""
        if intermediate or self.auto_squash_hours <= 0.0:
            return False
        now_ts = time.time() if now is None else float(now)
        last = float(self._state.get("lastSquashAt") or 0.0)
        return last <= 0.0 or (now_ts - last) >= self.auto_squash_hours * 3600.0

    def next_milestone_bucket(self, total_tokens: int) -> Optional[int]:
        """Return the milestone token bucket to snapshot now, or None.

        On first activation mid-run (e.g. booting at 33.8B tokens with 5B cadence),
        avoids mislabeling weights far past an earlier boundary as that older milestone:
        seeds `lastMilestoneBucket` to the passed boundary and waits for the next crossing.
        """
        if self.milestone_tokens <= 0 or total_tokens < self.milestone_tokens:
            return None
        bucket = (int(total_tokens) // self.milestone_tokens) * self.milestone_tokens
        last = int(self._state.get("lastMilestoneBucket") or 0)
        if bucket <= last:
            return None
        if last == 0:
            tolerance = min(self.milestone_tokens // 5, 1_000_000_000)
            if int(total_tokens) - bucket > tolerance:
                self._state["lastMilestoneBucket"] = bucket
                self._save()
                LOG.info(
                    "HF milestones: seeded baseline at %s tokens (current=%s); next milestone at %s",
                    f"{bucket:,}",
                    f"{int(total_tokens):,}",
                    f"{bucket + self.milestone_tokens:,}",
                )
                return None
        return bucket

    def run_after_full_upload(
        self,
        api: Any,
        repo_id: str,
        revision: str,
        *,
        step: int,
        round_num: int,
        total_tokens: int,
        intermediate: bool,
        status_lock: Any = None,
        latest_rev_fn: Optional[Callable[[], Optional[str]]] = None,
        now: Optional[float] = None,
    ) -> tuple[str, bool, dict[str, Any]]:
        """Optionally archive a ~5B-token milestone branch and squash `main` to 1 commit.

        Returns `(effective_revision, main_was_squashed, summary_dict)`.
        Never raises: failures are logged and return the original `revision` untouched.
        """
        summary: dict[str, Any] = {
            "milestoneBranch": None,
            "milestoneCreated": False,
            "mainSquashed": False,
            "commitsBefore": None,
        }
        if intermediate or not revision:
            return revision, False, summary

        now_ts = time.time() if now is None else float(now)
        milestone_failed = False

        # Phase 1: Preserve ~5B-token milestone as a verified 1-commit orphan branch.
        bucket = self.next_milestone_bucket(total_tokens)
        if bucket is not None:
            branch = milestone_branch_name(bucket)
            summary["milestoneBranch"] = branch
            try:
                refs = api.list_repo_refs(repo_id=repo_id, repo_type="model")
                existing = {getattr(b, "name", "") for b in (getattr(refs, "branches", None) or ())}
                if branch in existing:
                    commits = api.list_repo_commits(repo_id=repo_id, revision=branch, repo_type="model")
                    branch_rev = getattr(commits[0], "commit_id", revision) if commits else revision
                    self._state["lastMilestoneBucket"] = bucket
                    self._state.setdefault("milestones", {})[branch] = {
                        "step": int(step),
                        "tokens": int(total_tokens),
                        "bucket": int(bucket),
                        "revision": str(branch_rev),
                        "createdAt": round(now_ts, 1),
                        "preexisting": True,
                    }
                    self._save()
                    LOG.info("HF milestone branch %s already exists on %s; recorded.", branch, repo_id)
                else:
                    msg = f"Milestone {branch} (step {int(step)}, {int(total_tokens):,} tokens)"
                    api.create_branch(
                        repo_id=repo_id,
                        branch=branch,
                        revision=revision,
                        repo_type="model",
                        exist_ok=True,
                    )
                    api.super_squash_history(
                        repo_id=repo_id,
                        branch=branch,
                        repo_type="model",
                        commit_message=msg,
                    )
                    commits = api.list_repo_commits(repo_id=repo_id, revision=branch, repo_type="model")
                    if len(commits) != 1:
                        raise RuntimeError(
                            f"milestone branch {branch} verification failed: expected 1 commit, got {len(commits)}"
                        )
                    branch_rev = str(getattr(commits[0], "commit_id", "") or revision)
                    self._state["lastMilestoneBucket"] = bucket
                    self._state.setdefault("milestones", {})[branch] = {
                        "step": int(step),
                        "tokens": int(total_tokens),
                        "bucket": int(bucket),
                        "revision": branch_rev,
                        "createdAt": round(now_ts, 1),
                    }
                    self._save()
                    summary["milestoneCreated"] = True
                    LOG.info(
                        "Preserved HF milestone %s on %s at step %d (%s tokens, rev=%s)",
                        branch,
                        repo_id,
                        int(step),
                        f"{int(total_tokens):,}",
                        branch_rev[:12],
                    )
            except Exception as exc:
                milestone_failed = True
                LOG.warning(
                    "HF milestone %s failed on %s (%s); skipping main squash to protect checkpoint.",
                    branch,
                    repo_id,
                    exc,
                )

        # Phase 2: Periodically squash `main` to 1 commit so LFS history never exhausts quota.
        if milestone_failed or not self.squash_due(intermediate=False, now=now_ts):
            return revision, False, summary

        lock_ctx = status_lock if status_lock is not None else contextlib.nullcontext()
        try:
            with lock_ctx:
                commits = api.list_repo_commits(repo_id=repo_id, revision="main", repo_type="model")
                n_commits = len(commits)
                summary["commitsBefore"] = n_commits
                if n_commits < self.min_commits:
                    self._state["lastSquashAt"] = round(now_ts, 1)
                    self._save()
                    return revision, False, summary

                squash_msg = (
                    f"Squash history at step {int(step)} round {int(round_num)} "
                    f"({int(total_tokens):,} tokens)"
                )
                api.super_squash_history(
                    repo_id=repo_id,
                    branch="main",
                    repo_type="model",
                    commit_message=squash_msg,
                )
                after = api.list_repo_commits(repo_id=repo_id, revision="main", repo_type="model")
                new_rev = str(getattr(after[0], "commit_id", "") or "") if after else ""
                if not new_rev and callable(latest_rev_fn):
                    new_rev = str(latest_rev_fn() or "")
                if not new_rev:
                    raise RuntimeError("could not resolve new main revision after super_squash_history")

                self._state["lastSquashAt"] = round(now_ts, 1)
                self._state["lastSquashRevision"] = new_rev
                self._state["lastSquashStep"] = int(step)
                self._state["squashCount"] = int(self._state.get("squashCount") or 0) + 1
                self._save()
                summary["mainSquashed"] = True
                LOG.info(
                    "Squashed HF %s main (%d -> 1 commit) at step %d: %s -> %s",
                    repo_id,
                    n_commits,
                    int(step),
                    revision[:12],
                    new_rev[:12],
                )
                return new_rev, True, summary
        except Exception as exc:
            LOG.warning("HF main auto-squash failed on %s (%s); keeping revision %s.", repo_id, exc, revision[:12])
            return revision, False, summary
