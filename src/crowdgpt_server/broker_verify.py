"""Volunteer Broker-GPU sparse-delta verification (broker-verify-v1).

Replaces unmeasured CPU-only acceptance on solo pools with fast forward-only
held-out loss verification executed on independent veteran volunteer GPUs:

  1. A trainer finishes its task with zero matchmaking wait and uploads its
     compact SPK3 (~90 MiB) + engram delta.
  2. CPU statistical guardrails (`adaptive_replication.evaluate_solo_stats`)
     reject obvious NaN/norm/profile faults immediately at zero egress cost.
  3. Eligible deltas are queued (and persisted atomically to disk) while the
     trainer is immediately released to start its next task. Each job receives
     fresh, unpredictable per-job held-out eval windows (no shared per-revision
     window disclosure) and a randomized dispatch hold-back delay.
  4. When an independent, authenticated veteran volunteer (`contributions >= N`,
     `byzantine_flags == 0`, GPU VRAM >= 3.5 GiB) polls `/fl/task`, the
     coordinator randomly assigns an eligible `taskType="verify_delta"` job
     and enforces cooldowns across user, IP, and client key on lease, release,
     and expiry.
  5. The broker downloads the anonymized `BVD1` binary stream (trainer metadata
     stripped), evaluates the pinned HF base weights and candidate weights
     (`base + delta`) on the server-chosen windows (plus optional post-upload
     probe windows from the trainer's shard as `ΔL_train` telemetry), and
     submits per-window losses to `/fl/verify/submit`.
  6. By default (`required_accepts = 2`), two independent veteran brokers
     evaluate each job. Their `baseLosses` are cross-checked directly against
     each other (and against cluster-verified canary references); any
     base-loss disagreement or 1-1 accept/reject split escalates to an
     independent 3rd broker, and ONLY a confirmed 2-vs-1 outlier receives a
     canary strike. Broker credit is awarded only after consensus.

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
STATE_SCHEMA_VERSION = 2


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
    release_cooldown_s: int = 120
    dispatch_delay_min_s: float = 5.0
    dispatch_delay_max_s: float = 20.0
    min_vram_gb: float = 3.5
    allow_cpu: bool = False
    require_auth_broker: bool = True
    min_broker_contributions: int = 5
    max_jobs: int = 64
    max_jobs_per_trainer: int = 4
    required_accepts: int = 2
    require_dispute_confirm: bool = True
    max_attempts: int = 4
    per_job_eval_windows: bool = True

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
            "releaseCooldownSeconds": self.release_cooldown_s,
            "dispatchDelayMinSeconds": self.dispatch_delay_min_s,
            "dispatchDelayMaxSeconds": self.dispatch_delay_max_s,
            "minVramGb": self.min_vram_gb,
            "requireAuthBroker": self.require_auth_broker,
            "minBrokerContributions": self.min_broker_contributions,
            "maxJobs": self.max_jobs,
            "maxJobsPerTrainer": self.max_jobs_per_trainer,
            "requiredAccepts": self.required_accepts,
            "requireDisputeConfirm": self.require_dispute_confirm,
            "perJobEvalWindows": self.per_job_eval_windows,
        }


def config_from_env(env: Optional[dict] = None) -> BrokerVerifyConfig:
    src = os.environ if env is None else env
    scope = str(src.get("CROWDGPT_BROKER_VERIFY_SCOPE") or "adaptive_solo").strip().lower()
    if scope not in VALID_SCOPES:
        scope = "adaptive_solo"
    fallback = str(src.get("CROWDGPT_BROKER_VERIFY_FALLBACK") or "adaptive_stats").strip().lower()
    if fallback not in VALID_FALLBACKS:
        fallback = "adaptive_stats"
    d_min = _parse_float(src.get("CROWDGPT_BROKER_VERIFY_DELAY_MIN_S"), 5.0, lo=0.0, hi=120.0)
    d_max = _parse_float(src.get("CROWDGPT_BROKER_VERIFY_DELAY_MAX_S"), 20.0, lo=d_min, hi=180.0)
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
        release_cooldown_s=_parse_int(src.get("CROWDGPT_BROKER_VERIFY_RELEASE_COOLDOWN_S"), 120, lo=0, hi=3600),
        dispatch_delay_min_s=d_min,
        dispatch_delay_max_s=d_max,
        min_vram_gb=_parse_float(src.get("CROWDGPT_BROKER_VERIFY_MIN_VRAM_GB"), 3.5, lo=0.0, hi=256.0),
        allow_cpu=_parse_bool(src.get("CROWDGPT_BROKER_VERIFY_ALLOW_CPU"), False),
        require_auth_broker=_parse_bool(src.get("CROWDGPT_BROKER_VERIFY_REQUIRE_AUTH"), True),
        min_broker_contributions=_parse_int(src.get("CROWDGPT_BROKER_VERIFY_MIN_CONTRIB"), 5, lo=0, hi=10000),
        max_jobs=_parse_int(src.get("CROWDGPT_BROKER_VERIFY_MAX_JOBS"), 64, lo=1, hi=512),
        max_jobs_per_trainer=_parse_int(src.get("CROWDGPT_BROKER_VERIFY_MAX_PER_TRAINER"), 4, lo=1, hi=64),
        required_accepts=_parse_int(src.get("CROWDGPT_BROKER_VERIFY_REQUIRED_ACCEPTS"), 2, lo=1, hi=3),
        require_dispute_confirm=_parse_bool(src.get("CROWDGPT_BROKER_VERIFY_DISPUTE_CONFIRM"), True),
        max_attempts=_parse_int(src.get("CROWDGPT_BROKER_VERIFY_MAX_ATTEMPTS"), 4, lo=1, hi=6),
        per_job_eval_windows=_parse_bool(src.get("CROWDGPT_BROKER_VERIFY_PER_JOB_EVAL"), True),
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


def build_bvd1_header(
    *,
    model_size: int,
    base_codec: str,
    base_bytes: int,
    engram_tail_bytes: int,
    engram_dim: int,
    engram_buckets: int,
) -> bytes:
    """Build the anonymized BVD1 prefix (trainer identity/IP/pool stripped)."""
    hdr = {
        "protocol": PROTOCOL,
        "version": 1,
        "modelSize": int(model_size),
        "baseCodec": str(base_codec),
        "baseBytes": int(base_bytes),
        "engramTailBytes": int(engram_tail_bytes),
        "engramDim": int(engram_dim),
        "engramBuckets": int(engram_buckets),
    }
    raw_hdr = json.dumps(hdr, separators=(",", ":"), sort_keys=True).encode("utf-8")
    return BVD1_MAGIC + struct.pack("<I", len(raw_hdr)) + raw_hdr


def iter_bvd1_chunks(
    delta_path: str,
    *,
    model_size: int,
    engram_dim: int,
    engram_buckets: int,
    chunk_size: int = 1024 * 1024,
) -> Iterator[bytes]:
    """Stream an anonymized BVD1 payload straight from a saved coordinator delta."""
    layout = read_saved_delta_layout(delta_path, model_size)
    prefix = build_bvd1_header(
        model_size=model_size,
        base_codec=layout["baseCodec"],
        base_bytes=layout["baseBytes"],
        engram_tail_bytes=layout["engramTailBytes"],
        engram_dim=engram_dim,
        engram_buckets=engram_buckets,
    )
    yield prefix
    remaining = layout["baseBytes"] + layout["engramTailBytes"]
    with open(delta_path, "rb") as f:
        f.seek(layout["baseOffset"])
        while remaining > 0:
            buf = f.read(min(chunk_size, remaining))
            if not buf:
                break
            remaining -= len(buf)
            yield buf


def describe_bvd1_stream(
    delta_path: str,
    *,
    model_size: int,
    engram_dim: int,
    engram_buckets: int,
) -> dict:
    """Compute SHA-256 and exact byte length of the anonymized BVD1 stream."""
    layout = read_saved_delta_layout(delta_path, model_size)
    prefix = build_bvd1_header(
        model_size=model_size,
        base_codec=layout["baseCodec"],
        base_bytes=layout["baseBytes"],
        engram_tail_bytes=layout["engramTailBytes"],
        engram_dim=engram_dim,
        engram_buckets=engram_buckets,
    )
    h = hashlib.sha256()
    h.update(prefix)
    total_bytes = len(prefix)
    remaining = layout["baseBytes"] + layout["engramTailBytes"]
    with open(delta_path, "rb") as f:
        f.seek(layout["baseOffset"])
        while remaining > 0:
            buf = f.read(min(1024 * 1024, remaining))
            if not buf:
                break
            remaining -= len(buf)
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
    job_salt: Optional[str] = None,
) -> dict:
    """Derive secret-salted held-out eval windows.

    When ``job_salt`` is supplied (default in ``BrokerVerifyManager`` with
    ``per_job_eval_windows=True``), every verification job gets its own
    unpredictable held-out chunk, slice slot, and window indices so disclosing
    ``eval`` to a broker on job #1 reveals nothing about future jobs on the
    same revision. When ``job_salt`` is ``None``, windows remain per-revision
    deterministic for explicit cache-shared deployments.
    """
    scope_tag = f"{model_version}:{revision}:{job_salt}" if job_salt else f"{model_version}:{revision}"
    digest = hmac.new(
        secret_key,
        f"broker-eval:{scope_tag}".encode("utf-8"),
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
    window_count = max(1, min(int(window_count), approx_n))
    chosen: list[int] = []
    seen: set[int] = set()
    ctr = 0
    while len(chosen) < window_count and ctr < window_count * 16:
        b = hmac.new(
            secret_key,
            f"broker-win:{scope_tag}:{chunk_idx}:{ctr}".encode("utf-8"),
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
        "sliceSlot": int(eval_seed),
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
    slice_steps: Optional[int] = None,
    slice_batch_size: Optional[int] = None,
    rng: Optional[Any] = None,
) -> Optional[dict]:
    """Select random post-upload probe windows from the trainer's own shard.

    ``steps`` and ``batch_size`` bound the windows the trainer actually visited,
    while ``slice_steps`` / ``slice_batch_size`` record the exact cohort slice
    sizing parameters (``target_steps``, ``target_bs``) used by
    ``StreamingShardDataset.cohort_slice_bytes`` so the broker opens the exact
    same byte slice even when actual steps differ from target steps.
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
        for s in range(k):
            lo = (s * total_windows) // k
            hi = max(lo + 1, ((s + 1) * total_windows) // k)
            cand = int(r.randrange(lo, hi))
            while cand in seen and cand + 1 < total_windows:
                cand += 1
            seen.add(cand)
            indices.append(cand)
        indices.sort()
    eff_slice_steps = int(max(1, (slice_steps if slice_steps is not None else steps) or 1))
    eff_slice_bs = int(max(1, (slice_batch_size if slice_batch_size is not None else batch_size) or 1))
    return {
        "repoId": str(repo_id),
        "chunkIdx": int(chunk_idx),
        "subChunkSize": int(sub_chunk_size),
        "tokensPerSample": int(tokens_per_sample),
        "tokenBytes": 2 if int(token_bytes or 2) == 2 else 4,
        "seqLen": int(seq_len),
        "slot": int(slot),
        "sliceSlot": int(slot),
        "cohortMode": bool(cohort_mode),
        "steps": eff_slice_steps,
        "batchSize": eff_slice_bs,
        "trainedSteps": int(max(1, steps or 1)),
        "trainedBatchSize": int(max(1, batch_size or 1)),
        "windowCount": len(indices),
        "windowIndices": indices,
    }


# ---------------------------------------------------------------------------
# Cluster-consensus CanaryStore (zero trust-on-first-use / median-of-2 wedging)
# ---------------------------------------------------------------------------

def _vec_max_diff(a: Sequence[float], b: Sequence[float]) -> float:
    return max(abs(float(x) - float(y)) for x, y in zip(a, b))


def _largest_agreeing_cluster(
    obs: Sequence[tuple[str, tuple[float, ...]]],
    tol: float,
) -> list[tuple[str, tuple[float, ...]]]:
    """Find the largest cluster of distinct-actor vectors mutually within ``tol``."""
    best: list[tuple[str, tuple[float, ...]]] = []
    for i, (_, vi) in enumerate(obs):
        cluster = [
            (a, v) for a, v in obs
            if len(v) == len(vi) and _vec_max_diff(vi, v) <= tol
        ]
        # Deduplicate by actor
        seen_a: set[str] = set()
        uniq = []
        for a, v in cluster:
            if a not in seen_a:
                seen_a.add(a)
                uniq.append((a, v))
        if len(uniq) > len(best):
            best = uniq
    return best


class CanaryStore:
    """Cluster-consensus base-loss store that never penalizes on n < 2 agreeing refs.

    Unlike naive median-of-all, a single malicious actor seeding observation #1
    cannot poison the reference or wedge honest brokers: a reference median is
    only established once >= 2 distinct actors agree within ``tol``.
    """

    def __init__(self, max_keys: int = 32, max_obs_per_key: int = 16):
        self.max_keys = max(2, int(max_keys))
        self.max_obs_per_key = max(3, int(max_obs_per_key))
        self._obs: OrderedDict[tuple, list[tuple[str, tuple[float, ...]]]] = OrderedDict()

    @staticmethod
    def make_key(revision: str, eval_spec: dict, precision: str = "") -> tuple:
        return (
            str(revision),
            int(eval_spec["chunkIdx"]),
            int(eval_spec["seed"]),
            tuple(int(i) for i in eval_spec["windowIndices"]),
            str(precision or "").strip().lower(),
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
        prior = [(a, v) for a, v in existing if len(v) == len(vals)]
        cluster = _largest_agreeing_cluster(prior, float(tol))

        # No >=2 agreeing reference cluster yet: record observation without
        # falsely flagging anyone, then check whether this observation just
        # formed a valid agreeing pair with an earlier honest observation.
        if len(cluster) < 2:
            if not any(a == broker_actor for a, _ in existing):
                existing.append((broker_actor, vals))
                if len(existing) > self.max_obs_per_key:
                    del existing[:-self.max_obs_per_key]
            new_cluster = _largest_agreeing_cluster(
                [(a, v) for a, v in existing if len(v) == len(vals)],
                float(tol),
            )
            if len(new_cluster) >= 2:
                med = [
                    float(statistics.median(v[i] for _, v in new_cluster))
                    for i in range(len(vals))
                ]
                diff = _vec_max_diff(vals, med)
                return {"ok": True, "status": "consensus_formed", "maxDiff": round(diff, 6), "refs": len(new_cluster)}
            # Still no agreeing pair (e.g. 1 fake + 1 honest): never penalize!
            diff = min((_vec_max_diff(vals, v) for _, v in prior), default=0.0)
            return {"ok": True, "status": "collecting_no_consensus", "maxDiff": round(diff, 6), "refs": len(prior)}

        # >= 2 distinct prior actors agree within `tol`: compare strictly against
        # the agreeing cluster median (immune to any lone earlier fake seed!).
        med = [
            float(statistics.median(v[i] for _, v in cluster))
            for i in range(len(vals))
        ]
        max_diff = _vec_max_diff(vals, med)
        if max_diff <= float(tol):
            if not any(a == broker_actor for a, _ in existing):
                existing.append((broker_actor, vals))
                if len(existing) > self.max_obs_per_key:
                    del existing[:-self.max_obs_per_key]
            return {"ok": True, "status": "ok", "maxDiff": round(max_diff, 6), "refs": len(cluster)}

        return {"ok": False, "status": "canary_mismatch", "maxDiff": round(max_diff, 6), "refs": len(cluster)}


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
    base_losses: tuple[float, ...] = ()
    cand_losses: tuple[float, ...] = ()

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

    def serialize(self) -> dict:
        return {
            "broker_key": self.broker_key,
            "broker_user": self.broker_user,
            "broker_ip": self.broker_ip,
            "accepted": self.accepted,
            "mean_delta": self.mean_delta,
            "margin": self.margin,
            "base_mean": self.base_mean,
            "cand_mean": self.cand_mean,
            "train_delta": self.train_delta,
            "eval_seconds": self.eval_seconds,
            "backend": self.backend,
            "precision": self.precision,
            "engine": self.engine,
            "canary_status": self.canary_status,
            "submitted_at": self.submitted_at,
            "base_losses": list(self.base_losses),
            "cand_losses": list(self.cand_losses),
        }

    @classmethod
    def deserialize(cls, d: dict) -> "BrokerVote":
        return cls(
            broker_key=str(d["broker_key"]),
            broker_user=d.get("broker_user"),
            broker_ip=str(d.get("broker_ip") or ""),
            accepted=bool(d["accepted"]),
            mean_delta=float(d["mean_delta"]),
            margin=float(d["margin"]),
            base_mean=float(d["base_mean"]),
            cand_mean=float(d["cand_mean"]),
            train_delta=float(d["train_delta"]) if d.get("train_delta") is not None else None,
            eval_seconds=float(d.get("eval_seconds") or 0.0),
            backend=str(d.get("backend") or ""),
            precision=str(d.get("precision") or ""),
            engine=str(d.get("engine") or ""),
            canary_status=str(d.get("canary_status") or "ok"),
            submitted_at=float(d.get("submitted_at") or 0.0),
            base_losses=tuple(float(x) for x in (d.get("base_losses") or ())),
            cand_losses=tuple(float(x) for x in (d.get("cand_losses") or ())),
        )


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
    eligible_at: float = 0.0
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
        if self.eligible_at <= 0.0:
            self.eligible_at = self.created_at
        if self.trainer_key:
            self.excluded_clients.add(self.trainer_key)
        if self.trainer_user:
            self.excluded_users.add(self.trainer_user)
        if self.trainer_ip:
            self.excluded_ips.add(self.trainer_ip)

    @property
    def revision(self) -> str:
        return str((self.weights_meta or {}).get("revision") or "")

    def trainer_identity(self) -> str:
        if self.trainer_user:
            return f"u:{self.trainer_user}"
        if self.trainer_ip:
            return f"ip:{self.trainer_ip}"
        return f"k:{self.trainer_key}"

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

    def serialize(self) -> dict:
        return {
            "job_id": self.job_id,
            "pool_id": self.pool_id,
            "pool_snapshot": self.pool_snapshot,
            "trainer_key": self.trainer_key,
            "trainer_user": self.trainer_user,
            "trainer_ip": self.trainer_ip,
            "delta_path": self.delta_path,
            "delta_weight": self.delta_weight,
            "delta_sha256": self.delta_sha256,
            "delta_info": self.delta_info,
            "weights_meta": self.weights_meta,
            "model_version": self.model_version,
            "model_size": self.model_size,
            "engram_params": self.engram_params,
            "model_config": self.model_config,
            "round_num": self.round_num,
            "global_step": self.global_step,
            "eval_spec": self.eval_spec,
            "train_eval_spec": self.train_eval_spec,
            "cpu_stats_metrics": self.cpu_stats_metrics,
            "created_at": self.created_at,
            "eligible_at": self.eligible_at,
            "attempts": self.attempts,
            "excluded_clients": sorted(self.excluded_clients),
            "excluded_users": sorted(self.excluded_users),
            "excluded_ips": sorted(self.excluded_ips),
            "votes": [v.serialize() for v in self.votes],
        }

    @classmethod
    def deserialize(cls, d: dict) -> "BrokerVerifyJob":
        job = cls(
            job_id=str(d["job_id"]),
            pool_id=str(d.get("pool_id") or ""),
            pool_snapshot=dict(d.get("pool_snapshot") or {}),
            trainer_key=str(d.get("trainer_key") or ""),
            trainer_user=d.get("trainer_user"),
            trainer_ip=str(d.get("trainer_ip") or ""),
            delta_path=str(d["delta_path"]),
            delta_weight=float(d.get("delta_weight", 1.0)),
            delta_sha256=str(d["delta_sha256"]),
            delta_info=dict(d.get("delta_info") or {}),
            weights_meta=dict(d.get("weights_meta") or {}),
            model_version=str(d.get("model_version") or "v1.7"),
            model_size=int(d["model_size"]),
            engram_params=int(d.get("engram_params") or 0),
            model_config=dict(d.get("model_config") or {}),
            round_num=int(d.get("round_num") or 0),
            global_step=int(d.get("global_step") or 0),
            eval_spec=dict(d["eval_spec"]),
            train_eval_spec=dict(d["train_eval_spec"]) if d.get("train_eval_spec") else None,
            cpu_stats_metrics=dict(d.get("cpu_stats_metrics") or {}),
            created_at=float(d.get("created_at") or 0.0),
            eligible_at=float(d.get("eligible_at") or d.get("created_at") or 0.0),
            status="pending",
            attempts=int(d.get("attempts") or 0),
            excluded_clients=set(d.get("excluded_clients") or ()),
            excluded_users=set(d.get("excluded_users") or ()),
            excluded_ips=set(d.get("excluded_ips") or ()),
            votes=[BrokerVote.deserialize(v) for v in (d.get("votes") or ())],
        )
        return job


class BrokerVerifyManager:
    """Persistent queue, randomized veteran-broker leasing, canary consensus, and verdict engine."""

    def __init__(
        self,
        cfg: Optional[BrokerVerifyConfig] = None,
        *,
        secret_key: Optional[bytes] = None,
        clock: Optional[Any] = None,
        rng: Optional[Any] = None,
        state_path: Optional[str] = None,
    ):
        self.cfg = cfg if cfg is not None else config_from_env()
        self._secret_key = secret_key if secret_key is not None else secrets.token_bytes(32)
        self._clock = clock if clock is not None else time.time
        self._rng = rng if rng is not None else secrets.SystemRandom()
        self._state_path = str(state_path) if state_path else None
        self._lock = threading.RLock()
        self._jobs: OrderedDict[str, BrokerVerifyJob] = OrderedDict()
        self._canary = CanaryStore()
        # Cooldown expiry timestamps keyed across all 3 axes: u:<user>, ip:<ip>, k:<key>
        self._cooldown_until: dict[str, float] = {}
        self._broker_canary_mismatches: dict[str, int] = {}
        self._stats = {
            "enqueued": 0,
            "accepted": 0,
            "rejected": 0,
            "disputed": 0,
            "canaryDisputes": 0,
            "timedOutFallback": 0,
            "timedOutRejected": 0,
            "canaryMismatches": 0,
            "leasesExpired": 0,
            "leasesReleased": 0,
            "skippedQueueFull": 0,
            "skippedTrainerCap": 0,
            "skippedUnpinned": 0,
            "skippedCodec": 0,
            "skippedError": 0,
        }
        self._recent_eval_s: list[float] = []
        self._recent_heldout_deltas: list[float] = []
        self._recent_train_deltas: list[float] = []

    def set_state_path(self, state_path: Optional[str]) -> None:
        with self._lock:
            self._state_path = str(state_path) if state_path else None

    def _persist_locked(self) -> None:
        if not self._state_path:
            return
        try:
            parent = os.path.dirname(self._state_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            data = {
                "schemaVersion": STATE_SCHEMA_VERSION,
                "secretKeyHex": self._secret_key.hex(),
                "jobs": [j.serialize() for j in self._jobs.values()],
                "brokerCanaryMismatches": dict(self._broker_canary_mismatches),
                "stats": dict(self._stats),
            }
            tmp = f"{self._state_path}.{os.getpid()}.tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, separators=(",", ":"))
            os.replace(tmp, self._state_path)
        except Exception:
            pass

    def restore_state(self) -> int:
        """Restore surviving verify jobs (whose delta file still exists) after restart."""
        if not self._state_path or not os.path.exists(self._state_path):
            return 0
        with self._lock:
            try:
                with open(self._state_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
            except Exception:
                return 0
            if not isinstance(data, dict) or data.get("schemaVersion") != STATE_SCHEMA_VERSION:
                return 0
            sk_hex = data.get("secretKeyHex")
            if isinstance(sk_hex, str) and len(sk_hex) >= 32:
                try:
                    self._secret_key = bytes.fromhex(sk_hex)
                except ValueError:
                    pass
            mism = data.get("brokerCanaryMismatches")
            if isinstance(mism, dict):
                for k, v in mism.items():
                    try:
                        self._broker_canary_mismatches[str(k)] = int(v)
                    except (TypeError, ValueError):
                        pass
            restored = 0
            for raw_j in data.get("jobs") or ():
                try:
                    job = BrokerVerifyJob.deserialize(raw_j)
                except Exception:
                    continue
                if not job.delta_path or not os.path.exists(job.delta_path):
                    continue
                if job.job_id not in self._jobs and len(self._jobs) < self.cfg.max_jobs:
                    self._jobs[job.job_id] = job
                    restored += 1
            return restored

    def record_skip(self, reason: str) -> None:
        key_map = {
            "queue_full": "skippedQueueFull",
            "trainer_cap": "skippedTrainerCap",
            "unpinned": "skippedUnpinned",
            "codec": "skippedCodec",
            "error": "skippedError",
        }
        stat_key = key_map.get(reason)
        if stat_key:
            with self._lock:
                self._stats[stat_key] = self._stats.get(stat_key, 0) + 1

    def update_config(self, cfg: BrokerVerifyConfig) -> None:
        with self._lock:
            self.cfg = cfg

    def protected_paths(self) -> set[str]:
        with self._lock:
            return {j.delta_path for j in self._jobs.values() if j.delta_path}

    def can_enqueue(self) -> bool:
        with self._lock:
            return self.cfg.enabled and len(self._jobs) < self.cfg.max_jobs

    def should_verify_pool(self, pool: dict) -> bool:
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

    def _actor_axes(self, broker_key: str, broker_user: Optional[str], broker_ip: str) -> list[str]:
        axes: list[str] = []
        if broker_user:
            axes.append(f"u:{broker_user}")
        if broker_ip:
            axes.append(f"ip:{broker_ip}")
        if broker_key:
            axes.append(f"k:{broker_key}")
        return axes

    def _broker_actor_id(self, broker_key: str, broker_user: Optional[str], broker_ip: str) -> str:
        if broker_user:
            return f"u:{broker_user}"
        if broker_ip:
            return f"ip:{broker_ip}"
        return f"k:{broker_key}"

    def _set_cooldown_locked(
        self,
        broker_key: str,
        broker_user: Optional[str],
        broker_ip: str,
        until: float,
    ) -> None:
        for ax in self._actor_axes(broker_key, broker_user, broker_ip):
            prev = self._cooldown_until.get(ax, 0.0)
            if until > prev:
                self._cooldown_until[ax] = until

    def _is_on_cooldown_locked(
        self,
        broker_key: str,
        broker_user: Optional[str],
        broker_ip: str,
        now: float,
    ) -> bool:
        return any(self._cooldown_until.get(ax, 0.0) > now for ax in self._actor_axes(broker_key, broker_user, broker_ip))

    def _is_canary_banned_locked(
        self,
        broker_key: str,
        broker_user: Optional[str],
        broker_ip: str,
    ) -> bool:
        limit = self.cfg.canary_max_mismatches
        return any(
            self._broker_canary_mismatches.get(ax, 0) >= limit
            for ax in self._actor_axes(broker_key, broker_user, broker_ip)
        )

    def _add_canary_strike_locked(
        self,
        broker_key: str,
        broker_user: Optional[str],
        broker_ip: str,
    ) -> int:
        actor = self._broker_actor_id(broker_key, broker_user, broker_ip)
        self._broker_canary_mismatches[actor] = self._broker_canary_mismatches.get(actor, 0) + 1
        self._stats["canaryMismatches"] += 1
        return self._broker_canary_mismatches[actor]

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
        slice_steps: Optional[int] = None,
        slice_batch_size: Optional[int] = None,
        cpu_stats_metrics: Optional[dict] = None,
    ) -> Optional[BrokerVerifyJob]:
        with self._lock:
            if not self.cfg.enabled:
                return None
            if len(self._jobs) >= self.cfg.max_jobs:
                self._stats["skippedQueueFull"] += 1
                return None
            trainer_id = (
                f"u:{trainer_user}" if trainer_user else (f"ip:{trainer_ip}" if trainer_ip else f"k:{trainer_key}")
            )
            trainer_pending = sum(1 for j in self._jobs.values() if j.trainer_identity() == trainer_id)
            if trainer_pending >= self.cfg.max_jobs_per_trainer:
                self._stats["skippedTrainerCap"] += 1
                return None
            cfg = self.cfg
        revision = str((weights_meta or {}).get("revision") or "")
        if not revision:
            self.record_skip("unpinned")
            return None
        delta_info = describe_bvd1_stream(
            delta_path,
            model_size=model_size,
            engram_dim=engram_dim,
            engram_buckets=engram_buckets,
        )
        now = float(self._clock())
        job_id = f"bv_{int(now * 1000)}_{secrets.token_hex(4)}"
        train_chunk_idx = pool.get("chunk_idx")
        job_salt = f"{job_id}:{secrets.token_hex(8)}" if cfg.per_job_eval_windows else None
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
            job_salt=job_salt,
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
                slice_steps=slice_steps,
                slice_batch_size=slice_batch_size,
                rng=self._rng,
            )
        if cfg.dispatch_delay_max_s > 0.0:
            span = max(0.0, cfg.dispatch_delay_max_s - cfg.dispatch_delay_min_s)
            delay = cfg.dispatch_delay_min_s + (self._rng.random() * span if span > 0.0 else 0.0)
        else:
            delay = 0.0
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
            eligible_at=now + delay,
        )
        with self._lock:
            if len(self._jobs) >= self.cfg.max_jobs:
                self._stats["skippedQueueFull"] += 1
                return None
            self._jobs[job_id] = job
            self._stats["enqueued"] += 1
            self._persist_locked()
        return job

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
        broker_contributions: Optional[int] = None,
    ) -> bool:
        with self._lock:
            cfg = self.cfg
            if not cfg.enabled or not self._jobs:
                return False
            if str(protocol_header or "").strip().lower() != PROTOCOL:
                return False
            if cfg.require_auth_broker and not broker_user:
                return False
            if cfg.min_broker_contributions > 0:
                if broker_contributions is None or int(broker_contributions) < cfg.min_broker_contributions:
                    return False
            if int(byzantine_flags or 0) > 0:
                return False
            if self._is_canary_banned_locked(broker_key, broker_user, broker_ip):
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
            if self._is_on_cooldown_locked(broker_key, broker_user, broker_ip, now):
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
        broker_contributions: Optional[int] = None,
    ) -> Optional[dict]:
        """Randomly assign an eligible pending job to this veteran volunteer broker."""
        with self._lock:
            if not self.broker_eligible(
                broker_key=broker_key,
                broker_user=broker_user,
                broker_ip=broker_ip,
                backend=backend,
                vram_gb=vram_gb,
                protocol_header=protocol_header,
                byzantine_flags=byzantine_flags,
                broker_contributions=broker_contributions,
            ):
                return None
            now = float(self._clock())
            self._expire_leases_locked(now)
            priority_pool: list[BrokerVerifyJob] = []
            fresh_pool: list[BrokerVerifyJob] = []
            for job in self._jobs.values():
                if job.status != "pending":
                    continue
                if now < job.eligible_at and not job.votes:
                    continue
                if broker_key in job.excluded_clients:
                    continue
                if broker_user and broker_user in job.excluded_users:
                    continue
                if broker_ip and broker_ip in job.excluded_ips:
                    continue
                if job.votes:
                    priority_pool.append(job)
                else:
                    fresh_pool.append(job)
            candidates = priority_pool if priority_pool else fresh_pool
            if not candidates:
                return None
            job = self._rng.choice(candidates)
            job.status = "leased"
            job.leased_to = broker_key
            job.leased_user = broker_user
            job.leased_ip = broker_ip
            job.lease_expires_at = now + self.cfg.lease_s
            job.attempts += 1
            # Anti-spin: rate-limit across all 3 axes immediately on lease acquisition.
            if self.cfg.broker_cooldown_s > 0:
                self._set_cooldown_locked(
                    broker_key, broker_user, broker_ip, now + self.cfg.broker_cooldown_s
                )
            return job.build_task_payload(self.cfg.lease_s)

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
            now = float(self._clock())
            l_user = job.leased_user
            l_ip = job.leased_ip or ""
            job.status = "pending"
            job.leased_to = None
            job.leased_user = None
            job.leased_ip = None
            job.lease_expires_at = 0.0
            # Exclude ALL identity axes (key + user + IP) and enforce release cooldown
            # so a malicious actor cannot spin lease/release to fish for its own delta.
            job.excluded_clients.add(broker_key)
            if l_user:
                job.excluded_users.add(l_user)
            if l_ip:
                job.excluded_ips.add(l_ip)
            cd = max(self.cfg.broker_cooldown_s, self.cfg.release_cooldown_s)
            if cd > 0:
                self._set_cooldown_locked(broker_key, l_user, l_ip, now + cd)
            self._stats["leasesReleased"] += 1
            return True

    def _resolve_job_votes_locked(self, job: BrokerVerifyJob, last_vote: BrokerVote) -> dict:
        """Evaluate cross-broker canary consistency and accept/reject consensus."""
        tol = float(self.cfg.canary_tol)
        req_acc = max(1, int(self.cfg.required_accepts))
        req_rej = 2 if (self.cfg.require_dispute_confirm and self.cfg.max_attempts >= 2) else 1

        # Cross-broker base-loss consistency across independent brokers on THIS job.
        # Only once >= 2 brokers agree within `tol` can any third vote be flagged as a
        # confirmed canary outlier (eliminating median-of-2 false strikes).
        valid_votes = list(job.votes)
        canary_outliers: list[BrokerVote] = []
        if len(job.votes) >= 2:
            obs = [
                (self._broker_actor_id(v.broker_key, v.broker_user, v.broker_ip), v.base_losses)
                for v in job.votes
                if v.base_losses
            ]
            if len(obs) >= 2:
                cluster = _largest_agreeing_cluster(obs, tol)
                if len(cluster) < 2:
                    # 2 (or more) brokers disagree on baseLosses -> need tie-breaker!
                    if len(job.votes) < self.cfg.max_attempts:
                        job.status = "pending"
                        job.leased_to = None
                        job.leased_user = None
                        job.leased_ip = None
                        job.lease_expires_at = 0.0
                        self._stats["canaryDisputes"] += 1
                        self._persist_locked()
                        return {"outcome": "disputed", "job": job, "vote": last_vote, "reason": "canary_dispute"}
                else:
                    agreeing_actors = {a for a, _ in cluster}
                    valid_votes = [
                        v for v in job.votes
                        if self._broker_actor_id(v.broker_key, v.broker_user, v.broker_ip) in agreeing_actors
                    ]
                    canary_outliers = [
                        v for v in job.votes
                        if self._broker_actor_id(v.broker_key, v.broker_user, v.broker_ip) not in agreeing_actors
                    ]
                    for out_v in canary_outliers:
                        self._add_canary_strike_locked(out_v.broker_key, out_v.broker_user, out_v.broker_ip)

        n_acc = sum(1 for v in valid_votes if v.accepted)
        n_rej = sum(1 for v in valid_votes if not v.accepted)

        # Confirmed accept: reached required independent agreeing accepts.
        if n_acc >= req_acc and n_rej == 0:
            job.status = "accepted"
            self._jobs.pop(job.job_id, None)
            self._stats["accepted"] += 1
            self._persist_locked()
            credited = [v.broker_user for v in valid_votes if v.accepted and v.broker_user]
            return {
                "outcome": "accepted",
                "job": job,
                "vote": valid_votes[-1],
                "creditedUsers": credited,
                "canaryOutliers": [v.broker_key for v in canary_outliers],
            }

        # Confirmed reject: reached required independent agreeing rejects.
        if n_rej >= req_rej and (n_acc == 0 or n_rej > n_acc):
            job.status = "rejected"
            self._jobs.pop(job.job_id, None)
            self._stats["rejected"] += 1
            self._persist_locked()
            credited = [v.broker_user for v in valid_votes if not v.accepted and v.broker_user]
            return {
                "outcome": "rejected",
                "job": job,
                "vote": valid_votes[-1],
                "creditedUsers": credited,
                "canaryOutliers": [v.broker_key for v in canary_outliers],
            }

        # Still need another independent broker (2nd accept, 2nd reject, or 3rd tie-breaker).
        if len(job.votes) < self.cfg.max_attempts:
            job.status = "pending"
            job.leased_to = None
            job.leased_user = None
            job.leased_ip = None
            job.lease_expires_at = 0.0
            if n_rej > 0:
                self._stats["disputed"] += 1
            self._persist_locked()
            return {"outcome": "disputed", "job": job, "vote": last_vote}

        # Reached max_attempts: majority decides (ties give benefit of doubt to trainer).
        if n_acc >= n_rej:
            job.status = "accepted"
            self._jobs.pop(job.job_id, None)
            self._stats["accepted"] += 1
            self._persist_locked()
            credited = [v.broker_user for v in valid_votes if v.accepted and v.broker_user]
            return {
                "outcome": "accepted",
                "job": job,
                "vote": valid_votes[-1] if valid_votes else last_vote,
                "creditedUsers": credited,
                "canaryOutliers": [v.broker_key for v in canary_outliers],
            }
        job.status = "rejected"
        self._jobs.pop(job.job_id, None)
        self._stats["rejected"] += 1
        self._persist_locked()
        credited = [v.broker_user for v in valid_votes if not v.accepted and v.broker_user]
        return {
            "outcome": "rejected",
            "job": job,
            "vote": valid_votes[-1] if valid_votes else last_vote,
            "creditedUsers": credited,
            "canaryOutliers": [v.broker_key for v in canary_outliers],
        }

    def submit_result(
        self,
        *,
        job_id: str,
        broker_key: str,
        broker_user: Optional[str],
        broker_ip: str,
        payload: dict,
    ) -> dict:
        """Process a broker's evaluation report and decide next state."""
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
                return {
                    "outcome": "error",
                    "httpStatus": 400,
                    "detail": f"baseLosses and candLosses must be finite arrays of length {n_win}",
                }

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
            canary_key = CanaryStore.make_key(job.revision, job.eval_spec, precision=precision)
            canary = self._canary.check_and_record(
                canary_key, actor, base_losses, tol=self.cfg.canary_tol
            )
            if not canary["ok"]:
                mism = self._add_canary_strike_locked(broker_key, broker_user, broker_ip)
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
                cd = max(self.cfg.broker_cooldown_s, self.cfg.release_cooldown_s)
                if cd > 0:
                    self._set_cooldown_locked(broker_key, broker_user, broker_ip, now + cd)
                self._persist_locked()
                return {
                    "outcome": "canary_rejected",
                    "job": job,
                    "canary": canary,
                    "brokerMismatches": mism,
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
                base_losses=tuple(base_losses),
                cand_losses=tuple(cand_losses),
            )
            job.votes.append(vote)
            job.excluded_clients.add(broker_key)
            if broker_user:
                job.excluded_users.add(broker_user)
            if broker_ip:
                job.excluded_ips.add(broker_ip)
            if self.cfg.broker_cooldown_s > 0:
                self._set_cooldown_locked(broker_key, broker_user, broker_ip, now + self.cfg.broker_cooldown_s)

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

            return self._resolve_job_votes_locked(job, vote)

    def _expire_leases_locked(self, now: float) -> int:
        expired = 0
        for job in self._jobs.values():
            if job.status == "leased" and now >= job.lease_expires_at:
                l_key = job.leased_to
                l_user = job.leased_user
                l_ip = job.leased_ip or ""
                if l_key:
                    job.excluded_clients.add(l_key)
                if l_user:
                    job.excluded_users.add(l_user)
                if l_ip:
                    job.excluded_ips.add(l_ip)
                cd = max(self.cfg.broker_cooldown_s, self.cfg.release_cooldown_s)
                if cd > 0 and (l_key or l_user or l_ip):
                    self._set_cooldown_locked(l_key or "", l_user, l_ip, now + cd)
                job.status = "pending"
                job.leased_to = None
                job.leased_user = None
                job.leased_ip = None
                job.lease_expires_at = 0.0
                expired += 1
                self._stats["leasesExpired"] += 1
        return expired

    def _timeout_action_for_job(self, job: BrokerVerifyJob) -> str:
        """Never allow a single unconfirmed reject to grief an honest delta at timeout/round-end."""
        n_rej = sum(1 for v in job.votes if not v.accepted)
        confirmed_rej = n_rej >= 2 or (n_rej == 1 and not self.cfg.require_dispute_confirm)
        if self.cfg.fallback == "adaptive_stats" and not confirmed_rej:
            self._stats["timedOutFallback"] += 1
            return "fallback_accept"
        self._stats["timedOutRejected"] += 1
        return "timeout_reject"

    def tick(self) -> list[dict]:
        """Expire stale leases and resolve timed-out pending jobs."""
        actions: list[dict] = []
        with self._lock:
            now = float(self._clock())
            self._expire_leases_locked(now)
            changed = False
            for job_id in list(self._jobs.keys()):
                job = self._jobs[job_id]
                if (now - job.created_at) < self.cfg.timeout_s:
                    continue
                self._jobs.pop(job_id, None)
                job.status = "timed_out"
                act = self._timeout_action_for_job(job)
                actions.append({"action": act, "job": job})
                changed = True
            if changed:
                self._persist_locked()
        return actions

    def drain_round_end(self) -> list[dict]:
        """Resolve all outstanding jobs cleanly at round boundary."""
        actions: list[dict] = []
        with self._lock:
            changed = bool(self._jobs)
            for job_id in list(self._jobs.keys()):
                job = self._jobs.pop(job_id)
                job.status = "timed_out"
                act = self._timeout_action_for_job(job)
                actions.append({"action": act, "job": job})
            if changed:
                self._persist_locked()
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
