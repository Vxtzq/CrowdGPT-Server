"""Volunteer Broker-GPU sparse-delta verification (broker-verify-v1).

Replaces unmeasured CPU-only acceptance on solo pools with fast forward-only
held-out loss verification executed on a randomly selected volunteer GPU:

  1. A trainer finishes its task immediately with zero matchmaking wait and
     uploads its compact SPK3 (~90 MiB) + engram delta.
  2. CPU statistical guardrails (`adaptive_replication.evaluate_solo_stats`)
     reject obvious NaN/norm/profile faults immediately at zero egress cost.
  3. Eligible deltas are queued here while the trainer is immediately released
     to start its next task.
  4. When an independent, capable online volunteer polls `/fl/task`, the
     coordinator leases a lightweight `taskType="verify_delta"` job (~2-4 s of
     GPU forward-only compute, zero backward/optimizer state, ~2.5 GiB VRAM).
  5. The broker downloads the anonymized `BVD1` binary stream (trainer metadata
     stripped), evaluates the pinned HF base weights and the candidate weights
     (`base + delta`) on the exact same server-chosen held-out windows (plus
     optional random windows from the trainer's own shard as `ΔL_train`
     telemetry), and submits per-window losses to `/fl/verify/submit`.
  6. The coordinator checks the broker's `baseLosses` against a per-revision
     canary consensus (catching faking brokers), evaluates the candidate via
     `solo_check.judge_paired` (hardware-agnostic paired difference on the same
     broker GPU), and requires independent 2-broker confirmation before
     discarding or penalising a trainer on a rejection.

Pure Python standard library (+ `solo_check`) so both the coordinator and the
stdlib-only CI test suite can import and test it without Torch or FastAPI.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import secrets
import statistics
import struct
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional, Sequence

from crowdgpt_server import solo_check

PROTOCOL = "broker-verify-v1"
BVD1_MAGIC = b"BVD1"

VALID_SCOPES = ("adaptive_solo", "all_solo", "all")
VALID_FALLBACKS = ("adaptive_stats", "reject")
GPU_BACKENDS = frozenset({"CUDA", "ROCM", "VULKAN", "METAL", "MPS", "XPU", "DIRECTML"})

MIN_LOSS_SANE = 0.01
MAX_LOSS_SANE = 50.0


def _parse_bool(raw: Any, default: bool) -> bool:
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


def _parse_int(raw: Any, default: int, *, lo: int, hi: int) -> int:
    if raw is None or str(raw).strip() == "":
        return default
    try:
        v = int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def _parse_float(raw: Any, default: float, *, lo: float, hi: float) -> float:
    if raw is None or str(raw).strip() == "":
        return default
    try:
        v = float(str(raw).strip())
    except (TypeError, ValueError):
        return default
    if not math.isfinite(v):
        return default
    return max(lo, min(hi, v))


@dataclass(frozen=True)
class BrokerVerifyConfig:
    enabled: bool = False
    scope: str = "adaptive_solo"
    eval_windows: int = 8
    train_windows: int = 4
    lease_s: int = 180
    timeout_s: int = 900
    fallback: str = "adaptive_stats"
    bf16_band: float = 0.005
    sigmas: float = solo_check.DEFAULT_SIGMAS
    floor: float = solo_check.DEFAULT_FLOOR
    canary_tol: float = 0.15
    canary_max_mismatches: int = 3
    broker_cooldown_s: int = 60
    min_vram_gb: float = 3.5
    allow_cpu: bool = False
    max_jobs: int = 64
    require_dispute_confirm: bool = True
    max_attempts: int = 3

    def describe(self) -> dict:
        return {
            "enabled": self.enabled,
            "protocol": PROTOCOL,
            "scope": self.scope,
            "evalWindows": self.eval_windows,
            "trainWindows": self.train_windows,
            "leaseSeconds": self.lease_s,
            "timeoutSeconds": self.timeout_s,
            "fallback": self.fallback,
            "bf16Band": self.bf16_band,
            "sigmas": self.sigmas,
            "canaryTol": self.canary_tol,
            "brokerCooldownSeconds": self.broker_cooldown_s,
            "minVramGb": self.min_vram_gb,
            "maxJobs": self.max_jobs,
            "requireDisputeConfirm": self.require_dispute_confirm,
        }


def config_from_env(env: Optional[dict] = None) -> BrokerVerifyConfig:
    src = os.environ if env is None else env
    scope = str(src.get("CROWDGPT_BROKER_VERIFY_SCOPE") or "adaptive_solo").strip().lower()
    if scope not in VALID_SCOPES:
        scope = "adaptive_solo"
    fallback = str(src.get("CROWDGPT_BROKER_VERIFY_FALLBACK") or "adaptive_stats").strip().lower()
    if fallback not in VALID_FALLBACKS:
        fallback = "adaptive_stats"
    return BrokerVerifyConfig(
        enabled=_parse_bool(src.get("CROWDGPT_BROKER_VERIFY"), False),
        scope=scope,
        eval_windows=_parse_int(src.get("CROWDGPT_BROKER_VERIFY_WINDOWS"), 8, lo=4, hi=16),
        train_windows=_parse_int(src.get("CROWDGPT_BROKER_VERIFY_TRAIN_WINDOWS"), 4, lo=0, hi=8),
        lease_s=_parse_int(src.get("CROWDGPT_BROKER_VERIFY_LEASE_S"), 180, lo=30, hi=900),
        timeout_s=_parse_int(src.get("CROWDGPT_BROKER_VERIFY_TIMEOUT_S"), 900, lo=60, hi=7200),
        fallback=fallback,
        bf16_band=_parse_float(src.get("CROWDGPT_BROKER_VERIFY_BF16_BAND"), 0.005, lo=0.0, hi=0.5),
        sigmas=_parse_float(src.get("CROWDGPT_BROKER_VERIFY_SIGMAS"), solo_check.DEFAULT_SIGMAS, lo=1.0, hi=10.0),
        floor=_parse_float(src.get("CROWDGPT_BROKER_VERIFY_FLOOR"), solo_check.DEFAULT_FLOOR, lo=1e-6, hi=0.1),
        canary_tol=_parse_float(src.get("CROWDGPT_BROKER_VERIFY_CANARY_TOL"), 0.15, lo=0.01, hi=2.0),
        canary_max_mismatches=_parse_int(src.get("CROWDGPT_BROKER_VERIFY_CANARY_BAN"), 3, lo=1, hi=50),
        broker_cooldown_s=_parse_int(src.get("CROWDGPT_BROKER_VERIFY_COOLDOWN_S"), 60, lo=0, hi=3600),
        min_vram_gb=_parse_float(src.get("CROWDGPT_BROKER_VERIFY_MIN_VRAM_GB"), 3.5, lo=0.0, hi=256.0),
        allow_cpu=_parse_bool(src.get("CROWDGPT_BROKER_VERIFY_ALLOW_CPU"), False),
        max_jobs=_parse_int(src.get("CROWDGPT_BROKER_VERIFY_MAX_JOBS"), 64, lo=1, hi=512),
        require_dispute_confirm=_parse_bool(src.get("CROWDGPT_BROKER_VERIFY_DISPUTE_CONFIRM"), True),
        max_attempts=_parse_int(src.get("CROWDGPT_BROKER_VERIFY_MAX_ATTEMPTS"), 3, lo=1, hi=5),
    )


# ---------------------------------------------------------------------------
# Anonymized BVD1 binary delta framing (streams straight from saved delta)
# ---------------------------------------------------------------------------

def read_saved_delta_layout(delta_path: str, model_size: int) -> dict:
    """Inspect a saved coordinator delta file header without loading the body."""
    with open(delta_path, "rb") as f:
        raw_len = f.read(4)
        if len(raw_len) != 4:
            raise ValueError("short delta header")
        meta_len = struct.unpack("<I", raw_len)[0]
        meta = json.loads(f.read(meta_len).decode("utf-8"))
        base_offset = 4 + meta_len
        f.seek(0, os.SEEK_END)
        file_size = f.tell()
    base_codec = str(meta.get("baseCodec") or "dense")
    base_bytes = int(meta.get("baseBytes") or int(model_size) * 2)
    if base_offset + base_bytes > file_size:
        raise ValueError(f"truncated saved delta: {file_size} < {base_offset + base_bytes}")
    engram_tail_bytes = file_size - (base_offset + base_bytes)
    return {
        "meta": meta,
        "baseOffset": base_offset,
        "baseCodec": base_codec,
        "baseBytes": base_bytes,
        "engramTailBytes": engram_tail_bytes,
        "fileSize": file_size,
    }


def build_bvd1_prefix(
    *,
    model_size: int,
    base_codec: str,
    base_bytes: int,
    engram_dim: int,
    engram_buckets: int,
) -> bytes:
    """Construct the anonymized BVD1 prefix (`b'BVD1' + <I hdr_len + hdr_json`)."""
    header = {
        "protocol": PROTOCOL,
        "modelSize": int(model_size),
        "baseCodec": str(base_codec),
        "baseBytes": int(base_bytes),
        "engramDim": int(engram_dim),
        "engramBuckets": int(engram_buckets),
    }
    hb = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return BVD1_MAGIC + struct.pack("<I", len(hb)) + hb


def iter_bvd1_chunks(
    delta_path: str,
    *,
    model_size: int,
    engram_dim: int,
    engram_buckets: int,
    chunk_size: int = 1024 * 1024,
) -> Iterator[bytes]:
    """Stream an anonymized BVD1 blob directly from a saved delta file."""
    layout = read_saved_delta_layout(delta_path, model_size)
    yield build_bvd1_prefix(
        model_size=model_size,
        base_codec=layout["baseCodec"],
        base_bytes=layout["baseBytes"],
        engram_dim=engram_dim,
        engram_buckets=engram_buckets,
    )
    with open(delta_path, "rb") as f:
        f.seek(layout["baseOffset"])
        while True:
            buf = f.read(chunk_size)
            if not buf:
                break
            yield buf


def describe_bvd1_stream(
    delta_path: str,
    *,
    model_size: int,
    engram_dim: int,
    engram_buckets: int,
) -> dict:
    """Compute exact byte length and SHA-256 of the anonymized BVD1 stream."""
    layout = read_saved_delta_layout(delta_path, model_size)
    prefix = build_bvd1_prefix(
        model_size=model_size,
        base_codec=layout["baseCodec"],
        base_bytes=layout["baseBytes"],
        engram_dim=engram_dim,
        engram_buckets=engram_buckets,
    )
    h = hashlib.sha256()
    h.update(prefix)
    total_bytes = len(prefix)
    with open(delta_path, "rb") as f:
        f.seek(layout["baseOffset"])
        while True:
            buf = f.read(1024 * 1024)
            if not buf:
                break
            h.update(buf)
            total_bytes += len(buf)
    return {
        "sha256": h.hexdigest(),
        "totalBytes": total_bytes,
        "baseCodec": layout["baseCodec"],
        "baseBytes": layout["baseBytes"],
        "engramTailBytes": layout["engramTailBytes"],
        "engramDim": int(engram_dim),
        "engramBuckets": int(engram_buckets),
    }


def parse_bvd1_prefix(raw: bytes) -> tuple[dict, int]:
    """Parse a BVD1 prefix and return ``(header_dict, payload_offset)``."""
    if len(raw) < 8 or raw[:4] != BVD1_MAGIC:
        raise ValueError("not a BVD1 payload")
    hdr_len = struct.unpack("<I", raw[4:8])[0]
    if hdr_len <= 0 or 8 + hdr_len > len(raw):
        raise ValueError(f"invalid BVD1 header length {hdr_len}")
    hdr = json.loads(raw[8:8 + hdr_len].decode("utf-8"))
    if not isinstance(hdr, dict):
        raise ValueError("BVD1 header is not a JSON object")
    return hdr, 8 + hdr_len


# ---------------------------------------------------------------------------
# Held-out & train-shard window derivation
# ---------------------------------------------------------------------------

def derive_eval_spec(
    *,
    secret_key: bytes,
    revision: str,
    model_version: str,
    repo_id: str,
    valid_chunks: Sequence[int],
    total_chunks: int,
    exclude_chunk_idx: Optional[int],
    sub_chunk_size: int,
    tokens_per_sample: int,
    token_bytes: int,
    seq_len: int,
    window_count: int,
) -> dict:
    """Derive a secret-salted, per-revision deterministic held-out eval spec.

    Because the derivation depends only on ``(secret_key, revision, model_version)``
    (stepping to the next chunk only when colliding with ``exclude_chunk_idx``),
    every broker verifying deltas on the same HF revision evaluates the exact
    same held-out windows and gets a ~100% cache hit on ``baseLosses`` while
    trainers cannot predict the windows ahead of time.
    """
    digest = hmac.new(
        secret_key,
        f"broker-eval:{model_version}:{revision}".encode("utf-8"),
        hashlib.sha256,
    ).digest()
    chunks = [int(c) for c in valid_chunks] if valid_chunks else list(range(max(1, int(total_chunks or 1))))
    if not chunks:
        chunks = [0]
    pick = int.from_bytes(digest[0:4], "little") % len(chunks)
    chunk_idx = chunks[pick]
    if exclude_chunk_idx is not None and len(chunks) > 1 and int(chunk_idx) == int(exclude_chunk_idx):
        chunk_idx = chunks[(pick + 1) % len(chunks)]

    eval_seed = int.from_bytes(digest[4:8], "little") & 0x7FFFFFFF
    tb = 2 if int(token_bytes or 2) == 2 else 4
    tps = max(2, int(tokens_per_sample or (seq_len + 1)))
    approx_n = max(window_count, int(sub_chunk_size) // (tps * tb))
    # Deterministic sorted distinct window indices within the slice.
    window_count = max(1, min(int(window_count), approx_n))
    chosen: list[int] = []
    seen: set[int] = set()
    ctr = 0
    while len(chosen) < window_count and ctr < window_count * 16:
        b = hmac.new(
            secret_key,
            f"broker-win:{model_version}:{revision}:{ctr}".encode("utf-8"),
            hashlib.sha256,
        ).digest()
        idx = int.from_bytes(b[:4], "little") % approx_n
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)
        ctr += 1
    for i in range(approx_n):
        if len(chosen) >= window_count:
            break
        if i not in seen:
            seen.add(i)
            chosen.append(i)
    chosen.sort()
    return {
        "repoId": str(repo_id),
        "chunkIdx": int(chunk_idx),
        "subChunkSize": int(sub_chunk_size),
        "tokensPerSample": int(tps),
        "tokenBytes": int(tb),
        "seqLen": int(seq_len),
        "seed": int(eval_seed),
        "windowCount": len(chosen),
        "windowIndices": chosen,
    }


def derive_train_eval_spec(
    *,
    repo_id: str,
    chunk_idx: int,
    sub_chunk_size: int,
    tokens_per_sample: int,
    token_bytes: int,
    seq_len: int,
    slot: int,
    cohort_mode: bool,
    steps: int,
    batch_size: int,
    window_count: int,
    rng: Optional[Any] = None,
) -> Optional[dict]:
    """Select random post-upload probe windows from the trainer's own shard.

    Stratified across the trainer's trajectory (early, middle, late steps) so
    the server can measure ``ΔL_train`` without exposing the probed windows
    before submission.
    """
    k = max(0, int(window_count))
    if k <= 0:
        return None
    total_windows = max(1, int(steps or 1) * max(1, int(batch_size or 1)))
    k = min(k, total_windows)
    r = rng if rng is not None else secrets.SystemRandom()
    if total_windows <= k:
        indices = list(range(total_windows))
    else:
        indices = []
        seen: set[int] = set()
        # Pick one random window from each equal stratum so both early and late
        # training batches are represented.
        for s in range(k):
            lo = (s * total_windows) // k
            hi = max(lo + 1, ((s + 1) * total_windows) // k)
            cand = int(r.randrange(lo, hi))
            while cand in seen and cand + 1 < total_windows:
                cand += 1
            seen.add(cand)
            indices.append(cand)
        indices.sort()
    return {
        "repoId": str(repo_id),
        "chunkIdx": int(chunk_idx),
        "subChunkSize": int(sub_chunk_size),
        "tokensPerSample": int(tokens_per_sample),
        "tokenBytes": 2 if int(token_bytes or 2) == 2 else 4,
        "seqLen": int(seq_len),
        "slot": int(slot),
        "cohortMode": bool(cohort_mode),
        "steps": int(max(1, steps or 1)),
        "batchSize": int(max(1, batch_size or 1)),
        "windowCount": len(indices),
        "windowIndices": indices,
    }


# ---------------------------------------------------------------------------
# Canary consensus store (catches lazy / lying brokers)
# ---------------------------------------------------------------------------

class CanaryStore:
    """Per-revision base-loss consensus cache to detect fabricated broker reports."""

    def __init__(self, max_keys: int = 16, max_obs_per_key: int = 16):
        self.max_keys = max(2, int(max_keys))
        self.max_obs_per_key = max(3, int(max_obs_per_key))
        # key -> list of (actor_id, tuple[float, ...])
        self._obs: OrderedDict[tuple, list[tuple[str, tuple[float, ...]]]] = OrderedDict()

    @staticmethod
    def make_key(revision: str, eval_spec: dict) -> tuple:
        return (
            str(revision),
            int(eval_spec["chunkIdx"]),
            int(eval_spec["seed"]),
            tuple(int(i) for i in eval_spec["windowIndices"]),
        )

    def check_and_record(
        self,
        key: tuple,
        broker_actor: str,
        base_losses: Sequence[float],
        *,
        tol: float,
    ) -> dict:
        vals = tuple(float(x) for x in base_losses)
        existing = self._obs.get(key)
        if not existing:
            self._obs[key] = [(broker_actor, vals)]
            self._obs.move_to_end(key)
            while len(self._obs) > self.max_keys:
                self._obs.popitem(last=False)
            return {"ok": True, "status": "seeded", "maxDiff": 0.0, "refs": 0}

        self._obs.move_to_end(key)
        # Compute per-window median over distinct prior actors.
        prior_vecs = [v for _, v in existing if len(v) == len(vals)]
        if not prior_vecs:
            existing.append((broker_actor, vals))
            return {"ok": True, "status": "seeded", "maxDiff": 0.0, "refs": 0}

        med = [
            float(statistics.median(v[i] for v in prior_vecs))
            for i in range(len(vals))
        ]
        max_diff = max(abs(vals[i] - med[i]) for i in range(len(vals)))
        n_refs = len(prior_vecs)
        if max_diff <= float(tol):
            if not any(a == broker_actor for a, _ in existing):
                existing.append((broker_actor, vals))
                if len(existing) > self.max_obs_per_key:
                    del existing[:-self.max_obs_per_key]
            return {"ok": True, "status": "ok", "maxDiff": round(max_diff, 6), "refs": n_refs}

        if n_refs == 1:
            # Only 1 prior broker existed: record this second observation too so a
            # 3rd broker breaks the tie instead of falsely flagging the 2nd broker.
            if not any(a == broker_actor for a, _ in existing):
                existing.append((broker_actor, vals))
            return {"ok": True, "status": "ambiguous_first_pair", "maxDiff": round(max_diff, 6), "refs": n_refs}

        # >= 2 independent prior brokers agreed on the median; this broker disagrees.
        return {"ok": False, "status": "canary_mismatch", "maxDiff": round(max_diff, 6), "refs": n_refs}


# ---------------------------------------------------------------------------
# Job records & BrokerVerifyManager
# ---------------------------------------------------------------------------

def _validate_losses(raw: Any, expected_len: int) -> Optional[list[float]]:
    if not isinstance(raw, (list, tuple)) or len(raw) != int(expected_len):
        return None
    out: list[float] = []
    for x in raw:
        if isinstance(x, bool) or not isinstance(x, (int, float)):
            return None
        f = float(x)
        if not math.isfinite(f) or f < MIN_LOSS_SANE or f > MAX_LOSS_SANE:
            return None
        out.append(f)
    return out


@dataclass
class BrokerVote:
    broker_key: str
    broker_user: Optional[str]
    broker_ip: str
    accepted: bool
    mean_delta: float
    margin: float
    base_mean: float
    cand_mean: float
    train_delta: Optional[float]
    eval_seconds: float
    backend: str
    precision: str
    engine: str
    canary_status: str
    submitted_at: float

    def to_dict(self) -> dict:
        return {
            "accepted": self.accepted,
            "meanDelta": round(self.mean_delta, 6),
            "margin": round(self.margin, 6),
            "baseMean": round(self.base_mean, 6),
            "candMean": round(self.cand_mean, 6),
            "trainDelta": round(self.train_delta, 6) if self.train_delta is not None else None,
            "evalSeconds": round(self.eval_seconds, 3),
            "backend": self.backend,
            "precision": self.precision,
            "engine": self.engine,
            "canary": self.canary_status,
        }


@dataclass
class BrokerVerifyJob:
    job_id: str
    pool_id: str
    pool_snapshot: dict
    trainer_key: str
    trainer_user: Optional[str]
    trainer_ip: str
    delta_path: str
    delta_weight: float
    delta_sha256: str
    delta_info: dict
    weights_meta: dict
    model_version: str
    model_size: int
    engram_params: int
    model_config: dict
    round_num: int
    global_step: int
    eval_spec: dict
    train_eval_spec: Optional[dict]
    cpu_stats_metrics: dict
    created_at: float
    status: str = "pending"   # pending | leased | accepted | rejected | timed_out
    leased_to: Optional[str] = None
    leased_user: Optional[str] = None
    leased_ip: Optional[str] = None
    lease_expires_at: float = 0.0
    attempts: int = 0
    excluded_clients: set[str] = field(default_factory=set)
    excluded_users: set[str] = field(default_factory=set)
    excluded_ips: set[str] = field(default_factory=set)
    votes: list[BrokerVote] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.trainer_key:
            self.excluded_clients.add(self.trainer_key)
        if self.trainer_user:
            self.excluded_users.add(self.trainer_user)
        if self.trainer_ip:
            self.excluded_ips.add(self.trainer_ip)

    @property
    def revision(self) -> str:
        return str((self.weights_meta or {}).get("revision") or "")

    def build_task_payload(self, lease_s: int) -> dict:
        return {
            "taskType": "verify_delta",
            "protocol": PROTOCOL,
            "verifyJobId": self.job_id,
            "leaseSeconds": int(lease_s),
            "currentRound": int(self.round_num),
            "globalStep": int(self.global_step),
            "modelVersion": self.model_version,
            "modelSize": int(self.model_size),
            "engramParams": int(self.engram_params),
            "modelConfig": self.model_config,
            "weights": self.weights_meta,
            "delta": {
                "url": f"/fl/verify/delta/{self.job_id}",
                "codec": self.delta_info.get("baseCodec", "sparse"),
                "baseBytes": int(self.delta_info.get("baseBytes", 0)),
                "engramTailBytes": int(self.delta_info.get("engramTailBytes", 0)),
                "engramDim": int(self.delta_info.get("engramDim", 0)),
                "engramBuckets": int(self.delta_info.get("engramBuckets", 0)),
                "totalBytes": int(self.delta_info.get("totalBytes", 0)),
                "sha256": self.delta_sha256,
            },
            "eval": self.eval_spec,
            **({"trainEval": self.train_eval_spec} if self.train_eval_spec is not None else {}),
        }


class BrokerVerifyManager:
    """In-memory queue, lease tracker, canary consensus, and verdict engine."""

    def __init__(
        self,
        cfg: Optional[BrokerVerifyConfig] = None,
        *,
        secret_key: Optional[bytes] = None,
        clock: Optional[Any] = None,
    ):
        self.cfg = cfg if cfg is not None else config_from_env()
        self._secret_key = secret_key if secret_key is not None else secrets.token_bytes(32)
        self._clock = clock if clock is not None else time.time
        self._lock = threading.RLock()
        self._jobs: OrderedDict[str, BrokerVerifyJob] = OrderedDict()
        self._canary = CanaryStore()
        self._broker_last_done: dict[str, float] = {}
        self._broker_canary_mismatches: dict[str, int] = {}
        # Counters & rolling telemetry
        self._stats = {
            "enqueued": 0,
            "accepted": 0,
            "rejected": 0,
            "disputed": 0,
            "timedOutFallback": 0,
            "timedOutRejected": 0,
            "canaryMismatches": 0,
            "leasesExpired": 0,
        }
        self._recent_eval_s: list[float] = []
        self._recent_heldout_deltas: list[float] = []
        self._recent_train_deltas: list[float] = []

    def update_config(self, cfg: BrokerVerifyConfig) -> None:
        with self._lock:
            self.cfg = cfg

    def protected_paths(self) -> set[str]:
        """Delta paths currently held in pending/leased verification jobs."""
        with self._lock:
            return {j.delta_path for j in self._jobs.values() if j.delta_path}

    def can_enqueue(self) -> bool:
        with self._lock:
            return self.cfg.enabled and len(self._jobs) < self.cfg.max_jobs

    def should_verify_pool(self, pool: dict) -> bool:
        """Whether this pool falls under the configured broker-verification scope."""
        with self._lock:
            if not self.cfg.enabled:
                return False
            scope = self.cfg.scope
        is_asolo = bool(pool.get("adaptive_solo")) and len(pool.get("clients", [])) == 1
        is_psolo = bool(pool.get("power")) and len(pool.get("clients", [])) == 1
        if scope == "adaptive_solo":
            return is_asolo
        if scope == "all_solo":
            return is_asolo or is_psolo
        if scope == "all":
            return True
        return False

    def enqueue(
        self,
        *,
        pool: dict,
        trainer_key: str,
        trainer_user: Optional[str],
        trainer_ip: str,
        delta_path: str,
        delta_weight: float,
        weights_meta: dict,
        model_version: str,
        model_size: int,
        engram_params: int,
        engram_dim: int,
        engram_buckets: int,
        model_config: dict,
        round_num: int,
        global_step: int,
        dataset_repo: str,
        valid_chunks: Sequence[int],
        total_chunks: int,
        sub_chunk_size: int,
        tokens_per_sample: int,
        token_bytes: int,
        seq_len: int,
        train_steps: int,
        train_batch_size: int,
        cpu_stats_metrics: Optional[dict] = None,
    ) -> Optional[BrokerVerifyJob]:
        with self._lock:
            if not self.cfg.enabled or len(self._jobs) >= self.cfg.max_jobs:
                return None
            cfg = self.cfg
        revision = str((weights_meta or {}).get("revision") or "")
        if not revision:
            return None
        delta_info = describe_bvd1_stream(
            delta_path,
            model_size=model_size,
            engram_dim=engram_dim,
            engram_buckets=engram_buckets,
        )
        train_chunk_idx = pool.get("chunk_idx")
        eval_spec = derive_eval_spec(
            secret_key=self._secret_key,
            revision=revision,
            model_version=model_version,
            repo_id=dataset_repo,
            valid_chunks=valid_chunks,
            total_chunks=total_chunks,
            exclude_chunk_idx=int(train_chunk_idx) if train_chunk_idx is not None else None,
            sub_chunk_size=sub_chunk_size,
            tokens_per_sample=tokens_per_sample,
            token_bytes=token_bytes,
            seq_len=seq_len,
            window_count=cfg.eval_windows,
        )
        train_eval_spec = None
        if cfg.train_windows > 0 and train_chunk_idx is not None:
            train_slot = int(pool.get("target_seed") or 0)
            train_eval_spec = derive_train_eval_spec(
                repo_id=dataset_repo,
                chunk_idx=int(train_chunk_idx),
                sub_chunk_size=sub_chunk_size,
                tokens_per_sample=tokens_per_sample,
                token_bytes=token_bytes,
                seq_len=seq_len,
                slot=train_slot,
                cohort_mode=True,
                steps=train_steps,
                batch_size=train_batch_size,
                window_count=cfg.train_windows,
            )
        now = float(self._clock())
        job_id = f"bv_{int(now * 1000)}_{secrets.token_hex(4)}"
        job = BrokerVerifyJob(
            job_id=job_id,
            pool_id=str(pool.get("pool_id") or ""),
            pool_snapshot=dict(pool),
            trainer_key=str(trainer_key),
            trainer_user=str(trainer_user) if trainer_user else None,
            trainer_ip=str(trainer_ip or ""),
            delta_path=str(delta_path),
            delta_weight=float(delta_weight),
            delta_sha256=delta_info["sha256"],
            delta_info=delta_info,
            weights_meta=dict(weights_meta),
            model_version=str(model_version),
            model_size=int(model_size),
            engram_params=int(engram_params),
            model_config=dict(model_config),
            round_num=int(round_num),
            global_step=int(global_step),
            eval_spec=eval_spec,
            train_eval_spec=train_eval_spec,
            cpu_stats_metrics=dict(cpu_stats_metrics or {}),
            created_at=now,
        )
        with self._lock:
            if len(self._jobs) >= self.cfg.max_jobs:
                return None
            self._jobs[job_id] = job
            self._stats["enqueued"] += 1
        return job

    def _broker_actor_id(self, broker_key: str, broker_user: Optional[str], broker_ip: str) -> str:
        if broker_user:
            return f"u:{broker_user}"
        if broker_ip:
            return f"ip:{broker_ip}"
        return f"k:{broker_key}"

    def broker_eligible(
        self,
        *,
        broker_key: str,
        broker_user: Optional[str],
        broker_ip: str,
        backend: str,
        vram_gb: float,
        protocol_header: str,
        byzantine_flags: int = 0,
    ) -> bool:
        with self._lock:
            cfg = self.cfg
            if not cfg.enabled or not self._jobs:
                return False
            if str(protocol_header or "").strip().lower() != PROTOCOL:
                return False
            if int(byzantine_flags or 0) > 0:
                return False
            actor = self._broker_actor_id(broker_key, broker_user, broker_ip)
            if self._broker_canary_mismatches.get(actor, 0) >= cfg.canary_max_mismatches:
                return False
            be = str(backend or "").strip().upper()
            if be == "CPU":
                if not cfg.allow_cpu:
                    return False
            elif be not in GPU_BACKENDS:
                return False
            elif float(vram_gb or 0.0) < cfg.min_vram_gb:
                return False
            now = float(self._clock())
            last_done = self._broker_last_done.get(actor, 0.0)
            if cfg.broker_cooldown_s > 0 and (now - last_done) < cfg.broker_cooldown_s:
                return False
            return True

    def lease_next(
        self,
        *,
        broker_key: str,
        broker_user: Optional[str],
        broker_ip: str,
        backend: str,
        vram_gb: float,
        protocol_header: str,
        byzantine_flags: int = 0,
    ) -> Optional[dict]:
        """Claim the oldest eligible pending job for this volunteer broker."""
        with self._lock:
            if not self.broker_eligible(
                broker_key=broker_key,
                broker_user=broker_user,
                broker_ip=broker_ip,
                backend=backend,
                vram_gb=vram_gb,
                protocol_header=protocol_header,
                byzantine_flags=byzantine_flags,
            ):
                return None
            now = float(self._clock())
            self._expire_leases_locked(now)
            # Disputed jobs (waiting for 2nd/3rd broker) get priority over fresh jobs.
            ordered = sorted(
                self._jobs.values(),
                key=lambda j: (0 if j.votes else 1, j.created_at),
            )
            for job in ordered:
                if job.status != "pending":
                    continue
                if broker_key in job.excluded_clients:
                    continue
                if broker_user and broker_user in job.excluded_users:
                    continue
                if broker_ip and broker_ip in job.excluded_ips:
                    continue
                job.status = "leased"
                job.leased_to = broker_key
                job.leased_user = broker_user
                job.leased_ip = broker_ip
                job.lease_expires_at = now + self.cfg.lease_s
                job.attempts += 1
                return job.build_task_payload(self.cfg.lease_s)
            return None

    def authorize_delta_download(self, job_id: str, broker_key: str) -> Optional[BrokerVerifyJob]:
        with self._lock:
            now = float(self._clock())
            self._expire_leases_locked(now)
            job = self._jobs.get(job_id)
            if job is None or job.status != "leased" or job.leased_to != broker_key:
                return None
            return job

    def release_lease(self, job_id: str, broker_key: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None or job.status != "leased" or job.leased_to != broker_key:
                return False
            job.status = "pending"
            job.leased_to = None
            job.leased_user = None
            job.leased_ip = None
            job.lease_expires_at = 0.0
            # Exclude this client from re-grabbing the exact same job if it failed locally.
            job.excluded_clients.add(broker_key)
            return True

    def submit_result(
        self,
        *,
        job_id: str,
        broker_key: str,
        broker_user: Optional[str],
        broker_ip: str,
        payload: dict,
    ) -> dict:
        """Process a broker's evaluation report and decide next state.

        Returns a dict with ``outcome`` in:
          - ``"accepted"``  (job finalized & removed; caller applies delta)
          - ``"rejected"``  (job finalized & removed; caller discards delta & penalizes)
          - ``"disputed"``  (job re-queued for independent confirmation broker)
          - ``"canary_rejected"`` (broker failed canary; job re-queued for honest broker)
          - ``"error"``     (invalid request / unauthorized lease; caller returns HTTP 400/403/404)
        """
        with self._lock:
            now = float(self._clock())
            self._expire_leases_locked(now)
            job = self._jobs.get(job_id)
            if job is None:
                return {"outcome": "error", "httpStatus": 404, "detail": "Verify job not found or already resolved"}
            if job.status != "leased" or job.leased_to != broker_key:
                return {"outcome": "error", "httpStatus": 403, "detail": "Active lease required"}

            sha = str(payload.get("deltaSha256") or "").strip().lower()
            if sha != job.delta_sha256:
                return {"outcome": "error", "httpStatus": 400, "detail": "deltaSha256 mismatch"}

            n_win = int(job.eval_spec["windowCount"])
            base_losses = _validate_losses(payload.get("baseLosses"), n_win)
            cand_losses = _validate_losses(payload.get("candLosses"), n_win)
            if base_losses is None or cand_losses is None:
                return {"outcome": "error", "httpStatus": 400,
                        "detail": f"baseLosses and candLosses must be finite arrays of length {n_win}"}

            train_delta: Optional[float] = None
            if job.train_eval_spec is not None:
                n_tw = int(job.train_eval_spec["windowCount"])
                t_base = _validate_losses(payload.get("trainBaseLosses"), n_tw)
                t_cand = _validate_losses(payload.get("trainCandLosses"), n_tw)
                if t_base is not None and t_cand is not None:
                    train_delta = sum(c - b for b, c in zip(t_base, t_cand)) / float(n_tw)

            eval_s = _parse_float(payload.get("evalSeconds"), 0.0, lo=0.0, hi=3600.0)
            backend = str(payload.get("backend") or "").strip().upper()[:32]
            precision = str(payload.get("precision") or "").strip().lower()[:16]
            engine = str(payload.get("engine") or "").strip()[:64]

            actor = self._broker_actor_id(broker_key, broker_user, broker_ip)
            canary_key = CanaryStore.make_key(job.revision, job.eval_spec)
            canary = self._canary.check_and_record(
                canary_key, actor, base_losses, tol=self.cfg.canary_tol
            )
            if not canary["ok"]:
                self._stats["canaryMismatches"] += 1
                self._broker_canary_mismatches[actor] = self._broker_canary_mismatches.get(actor, 0) + 1
                # Exclude this broker and re-queue for an honest broker.
                job.status = "pending"
                job.leased_to = None
                job.leased_user = None
                job.leased_ip = None
                job.lease_expires_at = 0.0
                job.excluded_clients.add(broker_key)
                if broker_user:
                    job.excluded_users.add(broker_user)
                if broker_ip:
                    job.excluded_ips.add(broker_ip)
                return {
                    "outcome": "canary_rejected",
                    "job": job,
                    "canary": canary,
                    "brokerMismatches": self._broker_canary_mismatches[actor],
                }

            accepted, mean_delta, margin = solo_check.judge_paired(
                base_losses,
                cand_losses,
                sigmas=self.cfg.sigmas,
                floor=self.cfg.floor,
                bf16_band=self.cfg.bf16_band,
            )
            vote = BrokerVote(
                broker_key=broker_key,
                broker_user=broker_user,
                broker_ip=broker_ip,
                accepted=bool(accepted),
                mean_delta=float(mean_delta),
                margin=float(margin),
                base_mean=sum(base_losses) / float(n_win),
                cand_mean=sum(cand_losses) / float(n_win),
                train_delta=train_delta,
                eval_seconds=eval_s,
                backend=backend,
                precision=precision,
                engine=engine,
                canary_status=str(canary["status"]),
                submitted_at=now,
            )
            job.votes.append(vote)
            job.excluded_clients.add(broker_key)
            if broker_user:
                job.excluded_users.add(broker_user)
            if broker_ip:
                job.excluded_ips.add(broker_ip)
            self._broker_last_done[actor] = now

            if eval_s > 0.0:
                self._recent_eval_s.append(eval_s)
                if len(self._recent_eval_s) > 100:
                    del self._recent_eval_s[:-100]
            self._recent_heldout_deltas.append(float(mean_delta))
            if len(self._recent_heldout_deltas) > 100:
                del self._recent_heldout_deltas[:-100]
            if train_delta is not None:
                self._recent_train_deltas.append(float(train_delta))
                if len(self._recent_train_deltas) > 100:
                    del self._recent_train_deltas[:-100]

            n_acc = sum(1 for v in job.votes if v.accepted)
            n_rej = sum(1 for v in job.votes if not v.accepted)

            # Fast path: first vote accepts -> finalize immediately.
            if n_acc == 1 and n_rej == 0:
                job.status = "accepted"
                self._jobs.pop(job_id, None)
                self._stats["accepted"] += 1
                return {"outcome": "accepted", "job": job, "vote": vote}

            # Single reject with dispute confirmation enabled -> ask independent 2nd broker.
            if n_rej == 1 and n_acc == 0 and self.cfg.require_dispute_confirm and self.cfg.max_attempts >= 2:
                job.status = "pending"
                job.leased_to = None
                job.leased_user = None
                job.leased_ip = None
                job.lease_expires_at = 0.0
                self._stats["disputed"] += 1
                return {"outcome": "disputed", "job": job, "vote": vote}

            # 2 independent rejects -> confirmed rejection.
            if n_rej >= 2 or (n_rej == 1 and not self.cfg.require_dispute_confirm):
                job.status = "rejected"
                self._jobs.pop(job_id, None)
                self._stats["rejected"] += 1
                return {"outcome": "rejected", "job": job, "vote": vote}

            # Split 1-1 -> ask independent 3rd broker if allowed; otherwise accept (benefit of doubt).
            if n_acc == 1 and n_rej == 1 and len(job.votes) < self.cfg.max_attempts:
                job.status = "pending"
                job.leased_to = None
                job.leased_user = None
                job.leased_ip = None
                job.lease_expires_at = 0.0
                return {"outcome": "disputed", "job": job, "vote": vote}

            if n_acc >= n_rej:
                job.status = "accepted"
                self._jobs.pop(job_id, None)
                self._stats["accepted"] += 1
                return {"outcome": "accepted", "job": job, "vote": vote}
            job.status = "rejected"
            self._jobs.pop(job_id, None)
            self._stats["rejected"] += 1
            return {"outcome": "rejected", "job": job, "vote": vote}

    def _expire_leases_locked(self, now: float) -> int:
        expired = 0
        for job in self._jobs.values():
            if job.status == "leased" and now >= job.lease_expires_at:
                if job.leased_to:
                    job.excluded_clients.add(job.leased_to)
                job.status = "pending"
                job.leased_to = None
                job.leased_user = None
                job.leased_ip = None
                job.lease_expires_at = 0.0
                expired += 1
                self._stats["leasesExpired"] += 1
        return expired

    def tick(self) -> list[dict]:
        """Expire stale leases and resolve timed-out pending jobs.

        Returns a list of ``{"action": "fallback_accept"|"timeout_reject", "job": job}``.
        """
        actions: list[dict] = []
        with self._lock:
            now = float(self._clock())
            self._expire_leases_locked(now)
            for job_id in list(self._jobs.keys()):
                job = self._jobs[job_id]
                if (now - job.created_at) < self.cfg.timeout_s:
                    continue
                # If a job already received a reject vote and timed out waiting for
                # confirmation, never silently accept a suspect delta.
                has_reject = any(not v.accepted for v in job.votes)
                self._jobs.pop(job_id, None)
                job.status = "timed_out"
                if self.cfg.fallback == "adaptive_stats" and not has_reject:
                    self._stats["timedOutFallback"] += 1
                    actions.append({"action": "fallback_accept", "job": job})
                else:
                    self._stats["timedOutRejected"] += 1
                    actions.append({"action": "timeout_reject", "job": job})
        return actions

    def drain_round_end(self) -> list[dict]:
        """Resolve all outstanding jobs cleanly at round boundary."""
        actions: list[dict] = []
        with self._lock:
            for job_id in list(self._jobs.keys()):
                job = self._jobs.pop(job_id)
                has_reject = any(not v.accepted for v in job.votes)
                job.status = "timed_out"
                if self.cfg.fallback == "adaptive_stats" and not has_reject:
                    self._stats["timedOutFallback"] += 1
                    actions.append({"action": "fallback_accept", "job": job})
                else:
                    self._stats["timedOutRejected"] += 1
                    actions.append({"action": "timeout_reject", "job": job})
        return actions

    def summary(self) -> dict:
        with self._lock:
            pending = sum(1 for j in self._jobs.values() if j.status == "pending")
            leased = sum(1 for j in self._jobs.values() if j.status == "leased")
            avg_eval_s = (
                round(sum(self._recent_eval_s) / len(self._recent_eval_s), 2)
                if self._recent_eval_s else None
            )
            med_ho = (
                round(float(statistics.median(self._recent_heldout_deltas)), 6)
                if self._recent_heldout_deltas else None
            )
            med_tr = (
                round(float(statistics.median(self._recent_train_deltas)), 6)
                if self._recent_train_deltas else None
            )
            return {
                **self.cfg.describe(),
                "pendingJobs": pending,
                "leasedJobs": leased,
                "counters": dict(self._stats),
                "avgEvalSeconds": avg_eval_s,
                "medianHeldoutDelta": med_ho,
                "medianTrainDelta": med_tr,
                "trainDeltaSamples": len(self._recent_train_deltas),
            }
