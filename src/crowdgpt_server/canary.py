"""Single-process Canary Server Mode policy, sticky solo-client leases, and registry.

Allows a single CrowdGPT-Server coordinator to run one canonical training run
(e.g. Crowd-v1.7) alongside one or more experimental candidate tracks (e.g.
Crowd-v1.8 candidates) while keeping canonical matchmaking, weights, and loss
history strictly isolated.

Design invariants:
  * **Solo-only experimental routing:** Canary tracks only admit authenticated,
    non-banned volunteers who are already solo-eligible on the canonical run
    (graduated via ``adaptive_replication`` with ``adaptive_must_pair == False``,
    or designated power users) — or explicitly admin-pinned accounts. Legacy
    clients and untrusted/anonymous clients stay 100% on canonical.
  * **Zero small-pool starvation:** Every canary task runs as ``poolSize=1``
    (solo), activating immediately without waiting for cross-check peers.
  * **Sticky client leases & anti-reroll:** Eligible clients are leased to a
    canary track for ``lease_tasks`` consecutive tasks (default 5) at the round
    boundary (``GET /fl/round_status``), amortizing the ~2 GB weight download
    even under client ``MAX_CACHED_REVISIONS = 1``. Anti-reroll canonical holds
    and per-account concurrency limits are keyed by ``user_id`` so rotating
    ``X-Client-Device`` headers cannot re-roll or monopolize canary slots.
  * **Disjoint round-number namespaces:** Each canary track offsets its reported
    ``current_round`` by ``ordinal * 100_000`` so a client's ``HeartbeatManager``
    immediately detects lease transitions (pause, retire, promote) without
    round-number collisions against canonical or sibling tracks.
  * **Distinct-user solo calibration:** Because canary tracks run 100% solo,
    ``SoloRefStats`` calibrates norm/profile envelopes from distinct trusted
    accounts (at most one active calibration slot per user), preventing a single
    compromised veteran from shifting the median baseline.
  * **Atomic durable promotion:** Promoting a winning canary writes
    ``canonical_override.json`` atomically so container restarts boot directly
    into the promoted run as canonical.

Pure stdlib so stdlib-only CI tests can import and verify every invariant
without Torch or FastAPI.
"""

from __future__ import annotations

import ipaddress
import json
import math
import os
import re
import secrets
import statistics
import threading
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
from urllib.parse import urlsplit

from crowdgpt_server import adaptive_replication as ADAPTIVE_POLICY

CANARY_TASK_PREFIX = "cn_"
CANARY_TASK_SEP = "__"
CANARY_ROUND_STRIDE = 100_000
MAX_TOTAL_TRAFFIC_SHARE = 0.50
MAX_TRACK_TRAFFIC_SHARE = 0.50
DEFAULT_TRAFFIC_SHARE = 0.10
DEFAULT_LEASE_TASKS = 5
MIN_LEASE_TASKS = 1
MAX_LEASE_TASKS = 20
DEFAULT_LEASE_TTL_S = 4 * 3600
MIN_LEASE_TTL_S = 300
MAX_LEASE_TTL_S = 24 * 3600
DEFAULT_CANONICAL_HOLD_S = 30 * 60
DEFAULT_MAX_LEASES_PER_USER = 1
VALID_TRACK_STATUSES = ("initializing", "active", "paused", "draining", "promoting", "promoted", "retired")
VALID_INIT_MODES = ("ln_identity", "flat", "clone_canonical")
SOLO_REF_VERSION = 1

_TRACK_ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{1,47}$")
_MODEL_VERSION_RE = re.compile(r"^v?[0-9]+(?:\.[0-9]+){1,2}(?:-[a-z0-9][a-z0-9._-]{0,23})?$")
_RESERVED_TRACK_IDS = frozenset({"canonical", "default", "main", "all", "none", "status"})


def _write_json_atomic(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.{secrets.token_hex(4)}.tmp")
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(obj, f, indent=2, sort_keys=True)
            f.flush()
            try:
                os.fsync(f.fileno())
            except OSError:
                pass
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def validate_track_id(raw: Any) -> str:
    if not isinstance(raw, str):
        raise ValueError("track_id must be a string")
    tid = raw.strip().lower()
    if not tid or not _TRACK_ID_RE.match(tid):
        raise ValueError("track_id must match ^[a-z0-9][a-z0-9._-]{1,47}$")
    if tid in _RESERVED_TRACK_IDS or CANARY_TASK_SEP in tid:
        raise ValueError(f"track_id {tid!r} is reserved or contains '{CANARY_TASK_SEP}'")
    return tid


def normalize_track_model_version(raw: Any) -> str:
    if not isinstance(raw, str) or not raw.strip():
        raise ValueError("model_version must be a non-empty string (e.g. 'v1.8')")
    v = raw.strip().lower()
    if not _MODEL_VERSION_RE.match(v):
        raise ValueError(f"Invalid model_version {raw!r} (expected e.g. 'v1.7', 'v1.8', 'v1.8-cand1')")
    return v if v.startswith("v") else f"v{v}"


def validate_eval_url(raw: Any, *, allowed_hosts: Optional[Sequence[str]] = None) -> str:
    """Validate an optional evaluator sidecar URL to prevent SSRF.

    Empty string is allowed (disables per-track evaluator override). Non-empty
    URLs must use ``http`` or ``https`` without embedded credentials, must not
    point to link-local / metadata / unspecified IP ranges, and must target
    loopback or an explicitly allowlisted host (``CROWDGPT_EVAL_ALLOWED_HOSTS``
    or the hostname already configured in ``CROWDGPT_EVAL_URL``).
    """
    s = str(raw or "").strip()
    if not s:
        return ""
    try:
        parsed = urlsplit(s)
    except ValueError as exc:
        raise ValueError(f"Invalid eval_url: {exc}") from exc
    if parsed.scheme not in ("http", "https"):
        raise ValueError("eval_url must use http or https scheme")
    if parsed.username or parsed.password:
        raise ValueError("eval_url must not contain credentials")
    if "?" in s or "#" in s or parsed.query or parsed.fragment:
        raise ValueError("eval_url must not contain query or fragment")
    host = (parsed.hostname or "").strip().lower()
    if not host:
        raise ValueError("eval_url must include a hostname")

    # Build allowlist: loopback + explicit allowed_hosts + env CROWDGPT_EVAL_ALLOWED_HOSTS + CROWDGPT_EVAL_URL host.
    allow: Set[str] = {"localhost", "127.0.0.1", "::1"}
    for h in (allowed_hosts or ()):
        hl = str(h or "").strip().lower()
        if hl:
            allow.add(hl)
    for h in (os.getenv("CROWDGPT_EVAL_ALLOWED_HOSTS") or "").split(","):
        hl = h.strip().lower()
        if hl:
            allow.add(hl)
    env_eval = (os.getenv("CROWDGPT_EVAL_URL") or "").strip()
    if env_eval:
        try:
            eh = (urlsplit(env_eval).hostname or "").strip().lower()
            if eh:
                allow.add(eh)
        except ValueError:
            pass

    # Block link-local / metadata / multicast / unspecified IPs unconditionally (including IPv4-mapped IPv6).
    try:
        ip = ipaddress.ip_address(host)
        ip_eff = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None else ip
        if ip_eff.is_link_local or ip_eff.is_multicast or ip_eff.is_unspecified:
            raise ValueError(f"eval_url host {host!r} is in a forbidden IP range")
        if not ip_eff.is_loopback and host not in allow and str(ip_eff) not in allow:
            raise ValueError(
                f"eval_url host {host!r} is not allowlisted (set CROWDGPT_EVAL_ALLOWED_HOSTS)"
            )
    except ValueError as exc:
        # Distinguish invalid-IP (hostname string) from our own security ValueError above.
        if "eval_url" in str(exc):
            raise
        if host not in allow:
            raise ValueError(
                f"eval_url host {host!r} is not allowlisted (set CROWDGPT_EVAL_ALLOWED_HOSTS)"
            )
    return s


def extract_user_id_from_client_key(client_key: str) -> Optional[str]:
    """Extract ``user_id`` from ``user:<uid>`` or ``user:<uid>:dev:<dev>``."""
    ck = str(client_key or "")
    if not ck.startswith("user:"):
        return None
    rest = ck[5:]
    if ":dev:" in rest:
        rest = rest.split(":dev:", 1)[0]
    return rest or None


def actor_key_for(client_key: str, user_id: Optional[str] = None) -> str:
    """Stable per-account key immune to ``X-Client-Device`` header rotation."""
    uid = user_id or extract_user_id_from_client_key(client_key)
    return f"user:{uid}" if uid else str(client_key or "")


def make_canary_task_id(track_id: str, round_no: int, pool_id: str) -> str:
    tid = validate_track_id(track_id)
    return f"{CANARY_TASK_PREFIX}{tid}{CANARY_TASK_SEP}r{int(round_no)}_{pool_id}"


def is_canary_task_id(task_id: Any) -> bool:
    if not isinstance(task_id, str):
        return False
    return parse_canary_task_id(task_id) is not None


def parse_canary_task_id(task_id: Any) -> Optional[str]:
    """Return ``track_id`` if ``task_id`` belongs to a canary track, else ``None``."""
    if not isinstance(task_id, str) or not task_id.startswith(CANARY_TASK_PREFIX):
        return None
    rest = task_id[len(CANARY_TASK_PREFIX):]
    if CANARY_TASK_SEP not in rest:
        return None
    track_id, tail = rest.split(CANARY_TASK_SEP, 1)
    if not track_id or not tail or not _TRACK_ID_RE.match(track_id):
        return None
    return track_id


def parse_version_tuple(raw: Any) -> Tuple[int, ...]:
    parts: List[int] = []
    for tok in str(raw or "").strip().split("."):
        digits = ""
        for ch in tok:
            if ch.isdigit():
                digits += ch
            else:
                break
        if digits:
            parts.append(int(digits))
        else:
            break
    return tuple(parts)


def version_at_least(client_ver: Any, min_ver: Any) -> bool:
    req = parse_version_tuple(min_ver)
    if not req:
        return True
    got = parse_version_tuple(client_ver)
    if not got:
        return False
    n = max(len(got), len(req))
    return (got + (0,) * (n - len(got))) >= (req + (0,) * (n - len(req)))


def _markov_grant_prob(f_eff: float, lease_tasks: int) -> float:
    f = float(f_eff)
    if not math.isfinite(f) or f <= 0.0:
        return 0.0
    if f >= 1.0:
        return 1.0
    k = max(1, int(lease_tasks))
    denom = f + k * (1.0 - f)
    return max(0.0, min(1.0, f / denom))


def lease_grant_probability(traffic_share: float, lease_tasks: int,
                            *, eligible_fraction: float = 1.0) -> float:
    """Exact per-decision probability so sticky leases of length ``K`` achieve ``traffic_share``.

    Steady-state fraction of an eligible client's tasks on the canary is:

        f_eff = (p * K) / (p * K + (1 - p))
        => p  = f_eff / (f_eff + K * (1 - f_eff))

    When only ``eligible_fraction`` of the fleet is eligible (e.g. during a
    rolling client upgrade to ``v1.8``), ``f_eff`` scales up to
    ``min(MAX_TRACK_TRAFFIC_SHARE, traffic_share / max(0.20, eligible_fraction))``.
    """
    f = float(traffic_share)
    if not math.isfinite(f) or f <= 0.0:
        return 0.0
    ef = max(0.20, min(1.0, float(eligible_fraction)))
    f_eff = min(MAX_TRACK_TRAFFIC_SHARE, f / ef)
    return _markov_grant_prob(f_eff, lease_tasks)


def max_concurrent_leases(fleet_size: int, traffic_share: float,
                          *, explicit_cap: int = 0) -> int:
    """Upper bound on simultaneously leased clients for one canary track."""
    if explicit_cap and int(explicit_cap) > 0:
        return int(explicit_cap)
    f = float(traffic_share)
    if not math.isfinite(f) or f <= 0.0:
        return 0
    n = max(1, int(fleet_size))
    return max(1, int(math.ceil(n * f)))


def is_solo_eligible_user(user_record: Optional[dict], cfg: ADAPTIVE_POLICY.AdaptiveConfig,
                          *, verified_submissions: int = 0, banned: bool = False) -> Tuple[bool, str]:
    """Return ``(eligible, reason)`` for routing an authenticated user to canary solo tasks."""
    if banned:
        return False, "banned"
    if not isinstance(user_record, dict):
        return False, "unauthenticated"
    if user_record.get("power"):
        return True, "power_user"
    stats = user_record.get("stats") or {}
    if not cfg.enabled:
        return False, "adaptive_disabled"
    if stats.get("adaptive_must_pair"):
        return False, "sticky_audit"
    streak = ADAPTIVE_POLICY.effective_streak(stats, verified_submissions=verified_submissions)
    flags = max(0, int(stats.get("byzantine_flags", 0) or 0))
    rate = ADAPTIVE_POLICY.pairing_rate(
        streak, min_streak=cfg.min_streak, min_rate=cfg.min_rate, byzantine_flags=flags
    )
    if rate >= 1.0:
        return False, "not_solo_graduated"
    return True, "adaptive_solo_eligible"


class SoloRefStats:
    """Rolling statistical baseline calibrated from *distinct trusted solo users*.

    Each ``user_id`` holds at most one active calibration entry in the rolling
    window so one compromised veteran can never dominate the median.
    """

    def __init__(self, *, model_size: int = 0, max_entries: int = 32,
                 profile_bands: int = ADAPTIVE_POLICY.PROFILE_BANDS):
        self.model_size = int(model_size)
        self.max_entries = max(4, int(max_entries))
        self.profile_bands = max(1, int(profile_bands))
        self.entries: List[dict] = []

    @property
    def count(self) -> int:
        return len(self.entries)

    def reset(self, model_size: int) -> None:
        self.model_size = int(model_size)
        self.entries.clear()

    def remove_user(self, user_id: str) -> bool:
        uid = str(user_id or "").strip()
        if not uid:
            return False
        before = len(self.entries)
        self.entries = [e for e in self.entries if e.get("userId") != uid]
        return len(self.entries) != before

    def record(self, *, user_id: str, norm: float, opt_steps: int,
               band_norms: Sequence[float], warmup_steps: int = 0,
               target_lr: Optional[float] = None,
               model_size: Optional[int] = None) -> bool:
        uid = str(user_id or "").strip()
        if not uid:
            return False
        if model_size is not None and int(model_size) != self.model_size:
            self.reset(int(model_size))
        if not math.isfinite(norm) or norm <= 0.0:
            return False
        scale = ADAPTIVE_POLICY.effective_step_scale(
            opt_steps, warmup_steps=warmup_steps, target_lr=target_lr
        )
        prof = ADAPTIVE_POLICY.normalize_profile(band_norms)
        if prof is None or len(prof) != self.profile_bands:
            return False
        rate = float(norm) / scale
        self.entries = [e for e in self.entries if e.get("userId") != uid]
        self.entries.append({"userId": uid, "rate": rate, "profile": [round(v, 6) for v in prof]})
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]
        return True

    def median_rate(self) -> Optional[float]:
        if not self.entries:
            return None
        return float(statistics.median(e["rate"] for e in self.entries))

    def median_profile(self) -> Optional[List[float]]:
        if not self.entries:
            return None
        med = [
            float(statistics.median(e["profile"][i] for e in self.entries))
            for i in range(self.profile_bands)
        ]
        return ADAPTIVE_POLICY.normalize_profile(med)

    def as_paired_ref_view(self) -> ADAPTIVE_POLICY.PairedRefStats:
        view = ADAPTIVE_POLICY.PairedRefStats(
            model_size=self.model_size,
            max_entries=self.max_entries,
            profile_bands=self.profile_bands,
        )
        view.entries = [{"rate": e["rate"], "profile": list(e["profile"])} for e in self.entries]
        return view

    def to_dict(self) -> dict:
        return {
            "version": SOLO_REF_VERSION,
            "modelSize": self.model_size,
            "profileBands": self.profile_bands,
            "entries": list(self.entries),
        }

    def save(self, path: Path) -> None:
        _write_json_atomic(Path(path), self.to_dict())

    @classmethod
    def load(cls, path: Path, *, model_size: int, max_entries: int = 32,
             profile_bands: int = ADAPTIVE_POLICY.PROFILE_BANDS) -> "SoloRefStats":
        inst = cls(model_size=model_size, max_entries=max_entries, profile_bands=profile_bands)
        path = Path(path)
        if not path.exists():
            return inst
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return inst
        if not isinstance(data, dict):
            return inst
        if data.get("version") != SOLO_REF_VERSION:
            return inst
        if data.get("modelSize") != int(model_size) or data.get("profileBands") != int(profile_bands):
            return inst
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, list):
            return inst
        seen: Set[str] = set()
        for entry in raw_entries:
            if not isinstance(entry, dict):
                continue
            uid = str(entry.get("userId") or "").strip()
            rate = entry.get("rate")
            prof = entry.get("profile")
            if (uid and uid not in seen
                    and isinstance(rate, (int, float)) and not isinstance(rate, bool)
                    and math.isfinite(rate) and rate > 0.0
                    and isinstance(prof, list) and len(prof) == profile_bands
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in prof)):
                normed = ADAPTIVE_POLICY.normalize_profile(prof)
                if normed is not None:
                    seen.add(uid)
                    inst.entries.append({"userId": uid, "rate": float(rate), "profile": normed})
        if len(inst.entries) > inst.max_entries:
            inst.entries = inst.entries[-inst.max_entries:]
        return inst


@dataclass
class CanaryTrack:
    track_id: str
    ordinal: int
    label: str
    model_version: str
    model_config: dict
    model_size: int
    engram_buckets: int
    engram_dim: int
    engram_params: int
    hf_repo_id: str = ""
    dataset_repo_id: str = ""
    status: str = "initializing"
    traffic_share: float = DEFAULT_TRAFFIC_SHARE
    lease_tasks: int = DEFAULT_LEASE_TASKS
    lease_ttl_s: int = DEFAULT_LEASE_TTL_S
    max_concurrent_leases: int = 0
    max_leases_per_user: int = DEFAULT_MAX_LEASES_PER_USER
    min_client_version: str = ""
    required_capabilities: List[str] = field(default_factory=list)
    init_mode: str = "ln_identity"
    target_lr: float = 4e-4
    target_warmup_steps: int = 10
    target_local_steps: int = 500
    target_batch_size: int = 2
    target_accum_steps: int = 8
    target_optimizer: str = "any"
    target_autocast: str = "any"
    server_lr: float = 0.7
    outer_momentum: float = 0.5
    wte_outer_momentum: float = 0.0
    outer_mla_alpha: float = 0.0
    weight_decay: float = 0.0
    online_step_tokens: int = 75_000_000
    min_agg_deltas: int = 1
    max_delta_apply_norm: float = 500.0
    max_weight_norm: float = 2000.0
    solo_weight: float = 1.0
    use_spk3: bool = False
    eval_url: str = ""
    round_duration_hours: float = 6.0
    local_round: int = 1
    round_start_time: float = field(default_factory=time.time)
    last_aggregation_time: float = 0.0
    global_step: int = 0
    total_tokens: int = 0
    total_steps: int = 0
    total_submissions: int = 0
    accepted_submissions: int = 0
    rejected_submissions: int = 0
    last_loss: float = 0.0
    loss_history: List[float] = field(default_factory=list)
    weight_norm: float = 0.0
    heldout_eval: Optional[dict] = None
    hf_revision: Optional[str] = None
    hf_revision_step: int = -1
    hf_files_info: Dict[str, dict] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    promoted_at: Optional[float] = None
    retired_at: Optional[float] = None

    @property
    def round_number(self) -> int:
        return int(self.ordinal) * CANARY_ROUND_STRIDE + int(self.local_round)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CanaryTrack":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in known}
        return cls(**filtered)

    def public_summary(self, *, active_leases: int = 0, active_tasks: int = 0,
                       queued_deltas: int = 0) -> dict:
        recent = self.loss_history[-10:]
        avg_loss = (sum(recent) / len(recent)) if recent else 0.0
        return {
            "trackId": self.track_id,
            "label": self.label,
            "status": self.status,
            "modelVersion": self.model_version,
            "architecture": str(self.model_config.get("architecture") or ""),
            "modelSize": int(self.model_size),
            "engramParams": int(self.engram_params),
            "hfRepoId": self.hf_repo_id or None,
            "hfRevision": self.hf_revision,
            "hfRevisionStep": int(self.hf_revision_step),
            "datasetRepoId": self.dataset_repo_id or None,
            "trafficShare": round(float(self.traffic_share), 4),
            "leaseTasks": int(self.lease_tasks),
            "leaseTtlSeconds": int(self.lease_ttl_s),
            "maxLeasesPerUser": int(self.max_leases_per_user),
            "minClientVersion": self.min_client_version or None,
            "requiredCapabilities": list(self.required_capabilities),
            "useSpk3": bool(self.use_spk3),
            "currentRound": self.round_number,
            "localRound": int(self.local_round),
            "globalStep": int(self.global_step),
            "totalTokens": int(self.total_tokens),
            "totalSteps": int(self.total_steps),
            "totalSubmissions": int(self.total_submissions),
            "acceptedSubmissions": int(self.accepted_submissions),
            "rejectedSubmissions": int(self.rejected_submissions),
            "lastLoss": float(self.last_loss),
            "avgLoss": round(float(avg_loss), 6),
            "lossHistory": list(self.loss_history[-20:]),
            "weightNorm": round(float(self.weight_norm), 4),
            "heldoutEval": dict(self.heldout_eval) if isinstance(self.heldout_eval, dict) else None,
            "activeLeases": int(active_leases),
            "activeTasks": int(active_tasks),
            "queuedDeltas": int(queued_deltas),
            "minAggDeltas": int(self.min_agg_deltas),
            "targetLr": float(self.target_lr),
            "targetLocalSteps": int(self.target_local_steps),
            "serverLr": float(self.server_lr),
            "outerMomentum": float(self.outer_momentum),
            "outerMlaAlpha": round(float(self.outer_mla_alpha), 4),
            "createdAt": float(self.created_at),
            "updatedAt": float(self.updated_at),
            "promotedAt": self.promoted_at,
            "retiredAt": self.retired_at,
        }


@dataclass
class ClientLease:
    client_key: str
    track_id: str
    tasks_remaining: int
    granted_at: float
    expires_at: float
    active_task_id: Optional[str] = None
    pinned: bool = False
    last_seen: float = field(default_factory=time.time)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "ClientLease":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in known})


@dataclass
class CanonicalOverride:
    """Durable record written when a canary track is promoted to canonical."""
    track_id: str
    model_version: str
    model_config: dict
    state_dir: str
    hf_repo_id: str
    dataset_repo_id: str
    target_lr: float
    target_warmup_steps: int
    target_local_steps: int
    target_batch_size: int = 2
    target_accum_steps: int = 8
    target_optimizer: str = "any"
    target_autocast: str = "any"
    server_lr: float = 0.7
    outer_momentum: float = 0.5
    wte_outer_momentum: float = 0.0
    outer_mla_alpha: float = 0.0
    weight_decay: float = 0.0
    online_step_tokens: int = 75_000_000
    max_delta_apply_norm: float = 500.0
    max_weight_norm: float = 2000.0
    model_size: int = 0
    use_spk3: bool = False
    promoted_at: float = field(default_factory=time.time)
    previous_model_version: str = ""
    previous_state_dir: str = ""
    previous_hf_repo_id: str = ""

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "CanonicalOverride":
        known = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in known})


def load_canonical_override(canary_root: Path) -> Optional[CanonicalOverride]:
    path = Path(canary_root) / "canonical_override.json"
    if not path.exists():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        if not raw.get("track_id") or not raw.get("state_dir") or not isinstance(raw.get("model_config"), dict):
            return None
        return CanonicalOverride.from_dict(raw)
    except (OSError, ValueError, TypeError):
        return None


def save_canonical_override(canary_root: Path, override: CanonicalOverride) -> Path:
    path = Path(canary_root) / "canonical_override.json"
    _write_json_atomic(path, override.to_dict())
    return path


def clear_canonical_override(canary_root: Path) -> bool:
    path = Path(canary_root) / "canonical_override.json"
    if not path.exists():
        return False
    try:
        path.unlink()
        return True
    except OSError:
        return False


def _validate_float(raw: Any, name: str, *, lo: float, hi: float) -> float:
    if isinstance(raw, bool) or not isinstance(raw, (int, float)):
        raise ValueError(f"{name} must be a number in [{lo}, {hi}]")
    v = float(raw)
    if not math.isfinite(v) or v < lo or v > hi:
        raise ValueError(f"{name} must be finite and in [{lo}, {hi}]")
    return v


def _validate_int(raw: Any, name: str, *, lo: int, hi: int) -> int:
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
    if raw < lo or raw > hi:
        raise ValueError(f"{name} must be in [{lo}, {hi}]")
    return int(raw)


class CanaryRegistry:
    """Thread-safe durable registry of canary tracks, sticky client leases, and pins."""

    def __init__(self, root_dir: Path, *, enabled: bool = False,
                 canonical_hold_s: float = DEFAULT_CANONICAL_HOLD_S,
                 env_hard_disable: bool = False):
        self.root_dir = Path(root_dir)
        self.registry_file = self.root_dir / "registry.json"
        self._env_hard_disable = bool(env_hard_disable)
        self.enabled = False if env_hard_disable else bool(enabled)
        self._enabled_explicit: Optional[bool] = None
        self.canonical_hold_s = max(60.0, float(canonical_hold_s))
        self._lock = threading.RLock()
        self.next_ordinal: int = 1
        self.tracks: Dict[str, CanaryTrack] = {}
        self.leases: Dict[str, ClientLease] = {}         # client_key -> ClientLease
        self._leased_clients: frozenset = frozenset()    # lock-free snapshot for async event loop
        self.pins: Dict[str, str] = {}                   # client_key or "user:<uid>" -> track_id
        self.canonical_holds: Dict[str, float] = {}      # actor_key ("user:<uid>" or client_key) -> expires_at
        self.recent_assignments: List[str] = []
        self.promotion_history: List[dict] = []
        self._load()
        self._refresh_lease_snapshot()

    def _refresh_lease_snapshot(self) -> None:
        self._leased_clients = frozenset(self.leases.keys())

    def has_leased_client_fast(self, client_key: str) -> bool:
        """Lock-free O(1) check safe on the asyncio event loop."""
        return client_key in self._leased_clients

    def _load(self) -> None:
        if not self.registry_file.exists():
            return
        try:
            data = json.loads(self.registry_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(data, dict):
            return
        if isinstance(data.get("enabled"), bool):
            self._enabled_explicit = bool(data["enabled"])
            if not self._env_hard_disable:
                self.enabled = self._enabled_explicit
        self.next_ordinal = max(1, int(data.get("next_ordinal", 1) or 1))
        for _tid, tdata in (data.get("tracks") or {}).items():
            if isinstance(tdata, dict):
                try:
                    t = CanaryTrack.from_dict(tdata)
                    # Clean up interrupted init/promotion states left by a hard crash.
                    if t.status == "initializing":
                        continue
                    if t.status == "promoting":
                        t.status = "paused"
                    self.tracks[t.track_id] = t
                    self.next_ordinal = max(self.next_ordinal, int(t.ordinal) + 1)
                except Exception:
                    pass
        for ck, ldata in (data.get("leases") or {}).items():
            if isinstance(ldata, dict):
                try:
                    lease = ClientLease.from_dict(ldata)
                    if lease.track_id in self.tracks:
                        self.leases[ck] = lease
                except Exception:
                    pass
        raw_pins = data.get("pins") or {}
        if isinstance(raw_pins, dict):
            for k, tid in raw_pins.items():
                if isinstance(k, str) and isinstance(tid, str) and tid in self.tracks:
                    self.pins[k] = tid
        raw_hist = data.get("promotion_history") or []
        if isinstance(raw_hist, list):
            self.promotion_history = [h for h in raw_hist if isinstance(h, dict)]

    def save(self) -> None:
        with self._lock:
            self._refresh_lease_snapshot()
            payload = {
                "version": 2,
                "enabled": self._enabled_explicit,
                "next_ordinal": self.next_ordinal,
                "tracks": {tid: t.to_dict() for tid, t in self.tracks.items()},
                "leases": {ck: l.to_dict() for ck, l in self.leases.items()},
                "pins": dict(self.pins),
                "promotion_history": list(self.promotion_history[-50:]),
            }
            _write_json_atomic(self.registry_file, payload)

    def has_tracks(self) -> bool:
        with self._lock:
            return bool(self.tracks)

    def list_tracks(self) -> List[CanaryTrack]:
        with self._lock:
            return sorted(self.tracks.values(), key=lambda x: x.ordinal)

    def get_track(self, track_id: str) -> Optional[CanaryTrack]:
        with self._lock:
            return self.tracks.get(track_id)

    def get_lease(self, client_key: str) -> Optional[ClientLease]:
        with self._lock:
            return self.leases.get(client_key)

    def set_enabled(self, enabled: bool) -> bool:
        with self._lock:
            val = bool(enabled)
            if val and self._env_hard_disable:
                raise ValueError("Canary mode is hard-disabled by CROWDGPT_CANARY_ENABLED=0")
            self.enabled = val
            self._enabled_explicit = val
            self.save()
            return self.enabled

    def _active_traffic_total(self, *, exclude_track_id: Optional[str] = None) -> float:
        return sum(
            float(t.traffic_share)
            for tid, t in self.tracks.items()
            if tid != exclude_track_id and t.status == "active"
        )

    def create_track(
        self,
        *,
        track_id: str,
        model_version: str,
        model_config: dict,
        model_size: int,
        engram_buckets: int,
        engram_dim: int,
        canonical_hf_repo_id: str = "",
        label: str = "",
        hf_repo_id: str = "",
        dataset_repo_id: str = "",
        status: str = "active",
        traffic_share: float = DEFAULT_TRAFFIC_SHARE,
        lease_tasks: int = DEFAULT_LEASE_TASKS,
        lease_ttl_s: int = DEFAULT_LEASE_TTL_S,
        max_concurrent_leases_cap: int = 0,
        max_leases_per_user: int = DEFAULT_MAX_LEASES_PER_USER,
        min_client_version: str = "",
        required_capabilities: Optional[Sequence[str]] = None,
        init_mode: str = "ln_identity",
        target_lr: float = 4e-4,
        target_warmup_steps: int = 10,
        target_local_steps: int = 500,
        target_batch_size: int = 2,
        target_accum_steps: int = 8,
        target_optimizer: str = "any",
        target_autocast: str = "any",
        server_lr: float = 0.7,
        outer_momentum: float = 0.5,
        wte_outer_momentum: float = 0.0,
        outer_mla_alpha: Optional[float] = None,
        weight_decay: float = 0.0,
        online_step_tokens: int = 75_000_000,
        min_agg_deltas: int = 1,
        max_delta_apply_norm: float = 500.0,
        max_weight_norm: float = 2000.0,
        solo_weight: float = 1.0,
        use_spk3: bool = False,
        eval_url: str = "",
        round_duration_hours: float = 6.0,
        now: Optional[float] = None,
    ) -> CanaryTrack:
        tid = validate_track_id(track_id)
        mv = normalize_track_model_version(model_version)
        if status not in ("initializing", "active", "paused"):
            raise ValueError("initial status must be 'active', 'paused', or 'initializing'")
        if init_mode not in VALID_INIT_MODES:
            raise ValueError(f"init_mode must be one of {VALID_INIT_MODES}")
        share = _validate_float(traffic_share, "traffic_share", lo=0.0, hi=MAX_TRACK_TRAFFIC_SHARE)
        ltasks = _validate_int(lease_tasks, "lease_tasks", lo=MIN_LEASE_TASKS, hi=MAX_LEASE_TASKS)
        lttl = _validate_int(lease_ttl_s, "lease_ttl_s", lo=MIN_LEASE_TTL_S, hi=MAX_LEASE_TTL_S)
        mcap = _validate_int(max_concurrent_leases_cap, "max_concurrent_leases", lo=0, hi=10000)
        mlpu = _validate_int(max_leases_per_user, "max_leases_per_user", lo=1, hi=100)
        tlr = _validate_float(target_lr, "target_lr", lo=1e-7, hi=1.0)
        twu = _validate_int(target_warmup_steps, "target_warmup_steps", lo=0, hi=10000)
        tsteps = _validate_int(target_local_steps, "target_local_steps", lo=1, hi=50000)
        tbs = _validate_int(target_batch_size, "target_batch_size", lo=0, hi=512)
        tacc = _validate_int(target_accum_steps, "target_accum_steps", lo=1, hi=1024)
        slr = _validate_float(server_lr, "server_lr", lo=1e-4, hi=10.0)
        omom = _validate_float(outer_momentum, "outer_momentum", lo=0.0, hi=0.99)
        wmom = _validate_float(wte_outer_momentum, "wte_outer_momentum", lo=0.0, hi=0.99)
        if outer_mla_alpha is None:
            _arch = str((model_config or {}).get("architecture") or "").strip()
            _is_v18 = (_arch == "CrowdV18") if _arch else (mv == "v1.8" or mv.startswith("v1.8-"))
            omla = 0.9 if _is_v18 else 0.0
        else:
            omla = _validate_float(outer_mla_alpha, "outer_mla_alpha", lo=0.0, hi=2.0)
        wd = _validate_float(weight_decay, "weight_decay", lo=0.0, hi=1.0)
        ost = _validate_int(online_step_tokens, "online_step_tokens", lo=0, hi=10_000_000_000)
        mad = _validate_int(min_agg_deltas, "min_agg_deltas", lo=1, hi=256)
        mdan = _validate_float(max_delta_apply_norm, "max_delta_apply_norm", lo=0.0, hi=1e6)
        mwn = _validate_float(max_weight_norm, "max_weight_norm", lo=1.0, hi=1e7)
        sw = _validate_float(solo_weight, "solo_weight", lo=0.05, hi=1.0)
        rdh = _validate_float(round_duration_hours, "round_duration_hours", lo=0.05, hi=168.0)
        msize = _validate_int(model_size, "model_size", lo=1, hi=100_000_000_000)
        ebuck = _validate_int(engram_buckets, "engram_buckets", lo=0, hi=100_000_000)
        edim = _validate_int(engram_dim, "engram_dim", lo=0, hi=65536)
        hf_clean = str(hf_repo_id or "").strip()
        if hf_clean and canonical_hf_repo_id and hf_clean.lower() == canonical_hf_repo_id.strip().lower():
            raise ValueError("Canary hf_repo_id must differ from canonical HF_REPO_ID")
        eval_clean = validate_eval_url(eval_url)
        caps = sorted({str(c).strip().lower() for c in (required_capabilities or ()) if str(c).strip()})
        if use_spk3 and "spk3" not in caps:
            caps = sorted(set(caps) | {"spk3"})
        ts = float(time.time() if now is None else now)

        with self._lock:
            if tid in self.tracks:
                raise ValueError(f"Track {tid!r} already exists")
            if hf_clean:
                for existing in self.tracks.values():
                    if existing.status != "retired" and existing.hf_repo_id.lower() == hf_clean.lower():
                        raise ValueError(f"hf_repo_id {hf_clean!r} is already used by track {existing.track_id!r}")
            if status == "active":
                total_share = self._active_traffic_total() + share
                if total_share > MAX_TOTAL_TRAFFIC_SHARE + 1e-9:
                    raise ValueError(
                        f"Total active canary traffic_share ({total_share:.3f}) exceeds cap "
                        f"({MAX_TOTAL_TRAFFIC_SHARE:.2f})"
                    )
            ordinal = self.next_ordinal
            self.next_ordinal += 1
            cfg_copy = dict(model_config)
            cfg_copy["modelVersion"] = mv
            track = CanaryTrack(
                track_id=tid,
                ordinal=ordinal,
                label=str(label or tid).strip()[:120],
                model_version=mv,
                model_config=cfg_copy,
                model_size=msize,
                engram_buckets=ebuck,
                engram_dim=edim,
                engram_params=ebuck * edim,
                hf_repo_id=hf_clean,
                dataset_repo_id=str(dataset_repo_id or "").strip(),
                status=status,
                traffic_share=share,
                lease_tasks=ltasks,
                lease_ttl_s=lttl,
                max_concurrent_leases=mcap,
                max_leases_per_user=mlpu,
                min_client_version=str(min_client_version or "").strip(),
                required_capabilities=caps,
                init_mode=init_mode,
                target_lr=tlr,
                target_warmup_steps=twu,
                target_local_steps=tsteps,
                target_batch_size=tbs,
                target_accum_steps=tacc,
                target_optimizer=str(target_optimizer or "any").strip().lower(),
                target_autocast=str(target_autocast or "any").strip().lower(),
                server_lr=slr,
                outer_momentum=omom,
                wte_outer_momentum=wmom,
                outer_mla_alpha=omla,
                weight_decay=wd,
                online_step_tokens=ost,
                min_agg_deltas=mad,
                max_delta_apply_norm=mdan,
                max_weight_norm=mwn,
                solo_weight=sw,
                use_spk3=bool(use_spk3),
                eval_url=eval_clean,
                round_duration_hours=rdh,
                local_round=1,
                round_start_time=ts,
                created_at=ts,
                updated_at=ts,
            )
            self.tracks[tid] = track
            self.save()
            return track

    def finish_initializing(self, track_id: str, target_status: str, *, now: Optional[float] = None) -> CanaryTrack:
        if target_status not in ("active", "paused"):
            raise ValueError("target_status must be 'active' or 'paused'")
        ts = float(time.time() if now is None else now)
        with self._lock:
            track = self.tracks.get(track_id)
            if track is None:
                raise KeyError(f"Unknown track {track_id!r}")
            if target_status == "active":
                total_share = self._active_traffic_total(exclude_track_id=track_id) + track.traffic_share
                if total_share > MAX_TOTAL_TRAFFIC_SHARE + 1e-9:
                    raise ValueError(
                        f"Total active canary traffic_share ({total_share:.3f}) exceeds cap "
                        f"({MAX_TOTAL_TRAFFIC_SHARE:.2f})"
                    )
            track.status = target_status
            track.updated_at = ts
            self.save()
            return track

    def update_track(self, track_id: str, patch: dict, *, now: Optional[float] = None,
                     reset_flags: Optional[dict] = None) -> Tuple[CanaryTrack, bool]:
        """Update track config live. Returns ``(track, reset_momentum)``."""
        tid = validate_track_id(track_id)
        if not isinstance(patch, dict) or not patch:
            raise ValueError("patch must be a non-empty object")
        ts = float(time.time() if now is None else now)
        with self._lock:
            track = self.tracks.get(tid)
            if track is None:
                raise KeyError(f"Unknown track {tid!r}")
            if track.status in ("promoted", "retired", "promoting", "initializing"):
                raise ValueError(f"Track {tid!r} in status {track.status!r} cannot be updated")
            new_status = patch.get("status", track.status)
            if new_status not in ("active", "paused", "draining", "retired"):
                raise ValueError("status must be active, paused, draining, or retired")
            new_share = (
                _validate_float(patch["traffic_share"], "traffic_share", lo=0.0, hi=MAX_TRACK_TRAFFIC_SHARE)
                if "traffic_share" in patch and patch["traffic_share"] is not None
                else track.traffic_share
            )
            if new_status == "active":
                total_share = self._active_traffic_total(exclude_track_id=tid) + new_share
                if total_share > MAX_TOTAL_TRAFFIC_SHARE + 1e-9:
                    raise ValueError(
                        f"Total active canary traffic_share ({total_share:.3f}) exceeds cap "
                        f"({MAX_TOTAL_TRAFFIC_SHARE:.2f})"
                    )
            reset_mom = False
            reset_mla = False
            if "label" in patch and patch["label"] is not None:
                track.label = str(patch["label"]).strip()[:120] or track.track_id
            if "lease_tasks" in patch and patch["lease_tasks"] is not None:
                track.lease_tasks = _validate_int(patch["lease_tasks"], "lease_tasks", lo=MIN_LEASE_TASKS, hi=MAX_LEASE_TASKS)
            if "lease_ttl_s" in patch and patch["lease_ttl_s"] is not None:
                track.lease_ttl_s = _validate_int(patch["lease_ttl_s"], "lease_ttl_s", lo=MIN_LEASE_TTL_S, hi=MAX_LEASE_TTL_S)
            if "max_concurrent_leases" in patch and patch["max_concurrent_leases"] is not None:
                track.max_concurrent_leases = _validate_int(patch["max_concurrent_leases"], "max_concurrent_leases", lo=0, hi=10000)
            if "max_leases_per_user" in patch and patch["max_leases_per_user"] is not None:
                track.max_leases_per_user = _validate_int(patch["max_leases_per_user"], "max_leases_per_user", lo=1, hi=100)
            if "min_client_version" in patch and patch["min_client_version"] is not None:
                track.min_client_version = str(patch["min_client_version"]).strip()
            if "required_capabilities" in patch and patch["required_capabilities"] is not None:
                caps = {str(c).strip().lower() for c in patch["required_capabilities"] if str(c).strip()}
                if track.use_spk3:
                    caps.add("spk3")
                track.required_capabilities = sorted(caps)
            if "target_lr" in patch and patch["target_lr"] is not None:
                val = _validate_float(patch["target_lr"], "target_lr", lo=1e-7, hi=1.0)
                if abs(val - track.target_lr) > 1e-12:
                    reset_mom = True
                track.target_lr = val
            if "target_warmup_steps" in patch and patch["target_warmup_steps"] is not None:
                track.target_warmup_steps = _validate_int(patch["target_warmup_steps"], "target_warmup_steps", lo=0, hi=10000)
            if "target_local_steps" in patch and patch["target_local_steps"] is not None:
                track.target_local_steps = _validate_int(patch["target_local_steps"], "target_local_steps", lo=1, hi=50000)
            if "server_lr" in patch and patch["server_lr"] is not None:
                track.server_lr = _validate_float(patch["server_lr"], "server_lr", lo=1e-4, hi=10.0)
            if "outer_momentum" in patch and patch["outer_momentum"] is not None:
                val = _validate_float(patch["outer_momentum"], "outer_momentum", lo=0.0, hi=0.99)
                if abs(val - track.outer_momentum) > 1e-9:
                    reset_mom = True
                track.outer_momentum = val
            if "wte_outer_momentum" in patch and patch["wte_outer_momentum"] is not None:
                val = _validate_float(patch["wte_outer_momentum"], "wte_outer_momentum", lo=0.0, hi=0.99)
                if abs(val - track.wte_outer_momentum) > 1e-9:
                    reset_mom = True
                track.wte_outer_momentum = val
            if "outer_mla_alpha" in patch and patch["outer_mla_alpha"] is not None:
                val = _validate_float(patch["outer_mla_alpha"], "outer_mla_alpha", lo=0.0, hi=2.0)
                if abs(val - track.outer_mla_alpha) > 1e-9:
                    reset_mla = True
                track.outer_mla_alpha = val
            if "min_agg_deltas" in patch and patch["min_agg_deltas"] is not None:
                track.min_agg_deltas = _validate_int(patch["min_agg_deltas"], "min_agg_deltas", lo=1, hi=256)
            if "eval_url" in patch and patch["eval_url"] is not None:
                track.eval_url = validate_eval_url(patch["eval_url"])
            if "round_duration_hours" in patch and patch["round_duration_hours"] is not None:
                track.round_duration_hours = _validate_float(patch["round_duration_hours"], "round_duration_hours", lo=0.05, hi=168.0)

            track.traffic_share = new_share
            track.status = new_status
            track.updated_at = ts
            if new_status == "retired":
                track.retired_at = ts
                for ck in list(self.leases.keys()):
                    l = self.leases[ck]
                    if l.track_id == tid and not l.active_task_id:
                        self.leases.pop(ck, None)
                for pk in [k for k, v in self.pins.items() if v == tid]:
                    self.pins.pop(pk, None)
            elif new_status in ("paused", "draining"):
                for ck in list(self.leases.keys()):
                    l = self.leases[ck]
                    if l.track_id == tid and not l.active_task_id and not l.pinned:
                        self.leases.pop(ck, None)
            self.save()
            if isinstance(reset_flags, dict):
                reset_flags["reset_mom"] = bool(reset_mom)
                reset_flags["reset_mla"] = bool(reset_mom or reset_mla)
            return track, reset_mom

    def set_pin(self, target_key: str, track_id: Optional[str]) -> dict:
        """Pin or unpin a ``client_key`` (or ``user:<uuid>``) to a canary track."""
        key = str(target_key or "").strip()
        if not key:
            raise ValueError("target_key required")
        with self._lock:
            if not track_id:
                removed = self.pins.pop(key, None)
                # Match exact key, canonical device keys (`user:<uid>:dev:<dev>`), and bare uid.
                uid = extract_user_id_from_client_key(key) or (key if ":" not in key else None)
                for ck in list(self.leases.keys()):
                    l = self.leases[ck]
                    matches = (
                        ck == key
                        or ck.startswith(key + ":dev:")
                        or (uid is not None and extract_user_id_from_client_key(ck) == uid)
                    )
                    if matches:
                        l.pinned = False
                        if not l.active_task_id:
                            self.leases.pop(ck, None)
                self.save()
                return {"status": "unpinned" if removed else "not_pinned", "target": key}
            tid = validate_track_id(track_id)
            track = self.tracks.get(tid)
            if track is None:
                raise KeyError(f"Unknown track {tid!r}")
            if track.status not in ("active", "paused"):
                raise ValueError(f"Cannot pin to track in status {track.status!r}")
            self.pins[key] = tid
            self.canonical_holds.pop(actor_key_for(key), None)
            self.save()
            return {"status": "pinned", "target": key, "trackId": tid}

    def _pinned_track_for(self, client_key: str, user_id: Optional[str] = None) -> Optional[str]:
        if client_key in self.pins:
            return self.pins[client_key]
        uid = user_id or extract_user_id_from_client_key(client_key)
        if uid:
            uk = f"user:{uid}"
            if uk in self.pins:
                return self.pins[uk]
            if uid in self.pins:
                return self.pins[uid]
        return None

    def _client_supports_track(
        self,
        track: CanaryTrack,
        *,
        supported_versions: Set[str],
        client_version: str = "",
        capabilities: Optional[Set[str]] = None,
    ) -> bool:
        if track.model_version not in supported_versions:
            return False
        if track.min_client_version and not version_at_least(client_version, track.min_client_version):
            return False
        if track.required_capabilities:
            have = capabilities or set()
            if not all(c in have for c in track.required_capabilities):
                return False
        return True

    def active_lease_counts(self, *, now: Optional[float] = None) -> Dict[str, int]:
        ts = float(time.time() if now is None else now)
        counts: Dict[str, int] = {}
        with self._lock:
            for l in self.leases.values():
                if l.active_task_id or (l.tasks_remaining > 0 and l.expires_at > ts):
                    counts[l.track_id] = counts.get(l.track_id, 0) + 1
        return counts

    def user_lease_count(self, track_id: str, user_id: Optional[str], *, now: Optional[float] = None) -> int:
        if not user_id:
            return 0
        ts = float(time.time() if now is None else now)
        n = 0
        with self._lock:
            for ck, l in self.leases.items():
                if l.track_id != track_id:
                    continue
                if extract_user_id_from_client_key(ck) == user_id:
                    if l.active_task_id or (l.tasks_remaining > 0 and l.expires_at > ts):
                        n += 1
        return n

    def prune_expired(self, *, now: Optional[float] = None) -> int:
        ts = float(time.time() if now is None else now)
        removed = 0
        with self._lock:
            for ck in list(self.leases.keys()):
                l = self.leases[ck]
                track = self.tracks.get(l.track_id)
                if l.active_task_id:
                    continue
                if track is None or track.status not in ("active", "paused") or l.tasks_remaining <= 0 or l.expires_at <= ts:
                    self.leases.pop(ck, None)
                    removed += 1
            for ak in list(self.canonical_holds.keys()):
                if self.canonical_holds[ak] <= ts:
                    self.canonical_holds.pop(ak, None)
            if removed:
                self.save()
        return removed

    def clear_canonical_hold(self, client_key: str, *, user_id: Optional[str] = None) -> None:
        with self._lock:
            self.canonical_holds.pop(actor_key_for(client_key, user_id), None)
            self.canonical_holds.pop(client_key, None)

    def record_canonical_task(self, client_key: str) -> None:
        with self._lock:
            self.recent_assignments.append("canonical")
            if len(self.recent_assignments) > 400:
                self.recent_assignments = self.recent_assignments[-400:]

    def resolve_track_for_client(
        self,
        client_key: str,
        *,
        user_id: Optional[str],
        solo_eligible: bool,
        canonical_locked: bool,
        supported_versions: Set[str],
        client_version: str = "",
        capabilities: Optional[Set[str]] = None,
        fleet_size: int = 1,
        eligible_fraction: float = 1.0,
        eligible_fractions: Optional[Dict[str, float]] = None,
        allow_new_lease: bool = True,
        now: Optional[float] = None,
        rand: Optional[Callable[[], float]] = None,
    ) -> Tuple[Optional[CanaryTrack], str]:
        """Decide whether ``client_key`` should route to a canary track or canonical."""
        ts = float(time.time() if now is None else now)
        ak = actor_key_for(client_key, user_id)
        with self._lock:
            lease = self.leases.get(client_key)
            if lease is not None:
                track = self.tracks.get(lease.track_id)
                if lease.active_task_id and track is not None:
                    lease.last_seen = ts
                    return track, "active_task"
                pin_tid = self._pinned_track_for(client_key, user_id)
                is_pinned_here = bool(track is not None and pin_tid == track.track_id and track.status in ("active", "paused"))
                still_allowed = (
                    self.enabled
                    and track is not None
                    and not canonical_locked
                    and (
                        is_pinned_here
                        or (solo_eligible and track.status == "active" and track.traffic_share > 0.0)
                    )
                    and lease.tasks_remaining > 0
                    and lease.expires_at > ts
                    and self._client_supports_track(
                        track,
                        supported_versions=supported_versions,
                        client_version=client_version,
                        capabilities=capabilities,
                    )
                )
                if still_allowed:
                    lease.last_seen = ts
                    lease.pinned = is_pinned_here
                    return track, ("admin_pin" if is_pinned_here else "sticky_lease")
                self.leases.pop(client_key, None)
                self.save()

            if canonical_locked:
                return None, "canonical_locked"

            if not self.enabled:
                return None, "canary_disabled"

            # Admin pin takes priority over traffic share (still gated by client version/model support).
            pin_tid = self._pinned_track_for(client_key, user_id)
            if pin_tid:
                ptrack = self.tracks.get(pin_tid)
                if (ptrack is not None and ptrack.status in ("active", "paused")
                        and self._client_supports_track(
                            ptrack,
                            supported_versions=supported_versions,
                            client_version=client_version,
                            capabilities=capabilities,
                        )):
                    if allow_new_lease:
                        self.leases[client_key] = ClientLease(
                            client_key=client_key,
                            track_id=ptrack.track_id,
                            tasks_remaining=ptrack.lease_tasks,
                            granted_at=ts,
                            expires_at=ts + ptrack.lease_ttl_s,
                            active_task_id=None,
                            pinned=True,
                            last_seen=ts,
                        )
                        self.save()
                        return ptrack, "admin_pin"
                    # Without allow_new_lease (e.g. /fl/task after canonical /fl/round_status),
                    # never flip a client mid-round to a disjoint canary round number.
                    return None, "wait_next_round_for_pin"

            if not allow_new_lease:
                return None, "canary_disabled"
            if not solo_eligible:
                return None, "not_solo_eligible"

            # Anti-reroll keyed by actor_key (user:<uid>) so X-Client-Device rotation cannot re-roll.
            hold_until = self.canonical_holds.get(ak, 0.0)
            if hold_until > ts:
                return None, "canonical_hold"

            eligible_tracks = [
                t for t in sorted(self.tracks.values(), key=lambda x: x.ordinal)
                if t.status == "active"
                and t.traffic_share > 0.0
                and self._client_supports_track(
                    t,
                    supported_versions=supported_versions,
                    client_version=client_version,
                    capabilities=capabilities,
                )
            ]
            if not eligible_tracks:
                return None, "no_compatible_track"

            counts = self.active_lease_counts(now=ts)
            raw_admissible: List[Tuple[CanaryTrack, float]] = []
            for t in eligible_tracks:
                cap = max_concurrent_leases(
                    fleet_size, t.traffic_share, explicit_cap=t.max_concurrent_leases
                )
                if counts.get(t.track_id, 0) >= cap:
                    continue
                if user_id and self.user_lease_count(t.track_id, user_id, now=ts) >= int(t.max_leases_per_user):
                    continue
                ef = float((eligible_fractions or {}).get(t.track_id, eligible_fraction))
                ef = max(0.20, min(1.0, ef))
                f_eff = min(MAX_TRACK_TRAFFIC_SHARE, float(t.traffic_share) / ef)
                if f_eff > 0.0:
                    raw_admissible.append((t, f_eff))

            if not raw_admissible:
                self.canonical_holds[ak] = ts + self.canonical_hold_s
                return None, "concurrency_cap"

            # Cap aggregate effective share across all admissible tracks at MAX_TOTAL_TRAFFIC_SHARE
            # so low eligible_fraction across multiple tracks never starves canonical or sums > 1.0.
            total_f_eff = sum(fe for _, fe in raw_admissible)
            scale = (MAX_TOTAL_TRAFFIC_SHARE / total_f_eff) if total_f_eff > MAX_TOTAL_TRAFFIC_SHARE else 1.0
            admissible = [(t, _markov_grant_prob(fe * scale, t.lease_tasks)) for t, fe in raw_admissible]

            draw = float(rand() if rand is not None else secrets.SystemRandom().random())
            acc = 0.0
            chosen: Optional[CanaryTrack] = None
            for t, p in admissible:
                acc += p
                if draw < acc:
                    chosen = t
                    break

            if chosen is None:
                self.canonical_holds[ak] = ts + self.canonical_hold_s
                return None, "canonical_roll"

            self.leases[client_key] = ClientLease(
                client_key=client_key,
                track_id=chosen.track_id,
                tasks_remaining=chosen.lease_tasks,
                granted_at=ts,
                expires_at=ts + chosen.lease_ttl_s,
                active_task_id=None,
                pinned=False,
                last_seen=ts,
            )
            self.canonical_holds.pop(ak, None)
            self.save()
            return chosen, "granted_lease"

    def mark_task_started(self, client_key: str, track_id: str, task_id: str,
                          *, now: Optional[float] = None) -> None:
        ts = float(time.time() if now is None else now)
        with self._lock:
            lease = self.leases.get(client_key)
            is_pin = (self._pinned_track_for(client_key) == track_id)
            if lease is not None and lease.track_id == track_id:
                lease.active_task_id = task_id
                lease.pinned = is_pin
                lease.last_seen = ts
            else:
                track = self.tracks.get(track_id)
                ltasks = track.lease_tasks if track else DEFAULT_LEASE_TASKS
                lttl = track.lease_ttl_s if track else DEFAULT_LEASE_TTL_S
                self.leases[client_key] = ClientLease(
                    client_key=client_key,
                    track_id=track_id,
                    tasks_remaining=ltasks,
                    granted_at=ts,
                    expires_at=ts + lttl,
                    active_task_id=task_id,
                    pinned=is_pin,
                    last_seen=ts,
                )
            self.recent_assignments.append(track_id)
            if len(self.recent_assignments) > 400:
                self.recent_assignments = self.recent_assignments[-400:]
            self.save()

    def mark_task_finished(self, client_key: str, task_id: str,
                           *, accepted: bool, consume_task: bool = True,
                           revoke_lease: bool = False) -> None:
        with self._lock:
            lease = self.leases.get(client_key)
            if lease is None:
                return
            other_active = bool(lease.active_task_id and lease.active_task_id != task_id)
            if lease.active_task_id == task_id:
                lease.active_task_id = None
            if consume_task:
                lease.tasks_remaining = max(0, int(lease.tasks_remaining) - 1)
            # Never pop a lease while a newer in-flight task (e.g. background upload finishing
            # after round rollover) is actively running, unless explicitly revoked/rejected.
            if other_active and accepted and not revoke_lease:
                self.save()
                return
            is_pin = (self._pinned_track_for(client_key) == lease.track_id)
            lease.pinned = is_pin
            if revoke_lease or not accepted or lease.tasks_remaining <= 0:
                if not is_pin or revoke_lease or not accepted:
                    self.leases.pop(client_key, None)
                else:
                    track = self.tracks.get(lease.track_id)
                    lease.tasks_remaining = track.lease_tasks if track else DEFAULT_LEASE_TASKS
            self.save()

    def clear_active_task_on_lease(self, client_key: str, task_id: Optional[str] = None) -> None:
        with self._lock:
            lease = self.leases.get(client_key)
            if lease is None:
                return
            if task_id is None or lease.active_task_id == task_id:
                lease.active_task_id = None
                self.save()

    def revoke_client_lease(self, client_key: str) -> bool:
        with self._lock:
            had = self.leases.pop(client_key, None) is not None
            if had:
                self.save()
            return had

    def revoke_user(self, user_id: str, *, clear_pins: bool = False) -> int:
        """Revoke all canary leases (and optionally pins) for every device of ``user_id``."""
        uid = str(user_id or "").strip()
        if not uid:
            return 0
        removed = 0
        with self._lock:
            for ck in list(self.leases.keys()):
                if extract_user_id_from_client_key(ck) == uid:
                    self.leases.pop(ck, None)
                    removed += 1
            if clear_pins:
                for pk in list(self.pins.keys()):
                    if pk == uid or pk == f"user:{uid}" or extract_user_id_from_client_key(pk) == uid:
                        self.pins.pop(pk, None)
            self.canonical_holds.pop(f"user:{uid}", None)
            if removed or clear_pins:
                self.save()
        return removed

    def begin_promotion(self, track_id: str) -> Tuple[CanaryTrack, str]:
        """Atomically fence ``track_id`` in ``"promoting"`` status; returns ``(track, prev_status)``."""
        tid = validate_track_id(track_id)
        with self._lock:
            track = self.tracks.get(tid)
            if track is None:
                raise KeyError(f"Unknown track {tid!r}")
            if track.status not in ("active", "paused", "draining"):
                raise ValueError(f"Track {tid!r} in status {track.status!r} cannot be promoted")
            prev = track.status
            track.status = "promoting"
            track.updated_at = time.time()
            # Drop idle leases on this track so no new tasks can start during promotion.
            for ck in list(self.leases.keys()):
                if self.leases[ck].track_id == tid and not self.leases[ck].active_task_id:
                    self.leases.pop(ck, None)
            self.save()
            return track, prev

    def abort_promotion(self, track_id: str, prev_status: str) -> None:
        with self._lock:
            track = self.tracks.get(track_id)
            if track is not None and track.status == "promoting":
                track.status = prev_status
                track.updated_at = time.time()
                self.save()

    def mark_promoted(self, track_id: str, *, retire_others: bool = True,
                      previous_summary: Optional[dict] = None,
                      now: Optional[float] = None) -> CanaryTrack:
        tid = validate_track_id(track_id)
        ts = float(time.time() if now is None else now)
        with self._lock:
            track = self.tracks.get(tid)
            if track is None:
                raise KeyError(f"Unknown track {tid!r}")
            track.status = "promoted"
            track.promoted_at = ts
            track.updated_at = ts
            for ck in list(self.leases.keys()):
                if self.leases[ck].track_id == tid:
                    self.leases.pop(ck, None)
            for pk in [k for k, v in self.pins.items() if v == tid]:
                self.pins.pop(pk, None)
            if retire_others:
                for other_id, other in self.tracks.items():
                    if other_id != tid and other.status in ("active", "paused", "draining"):
                        other.status = "retired"
                        other.retired_at = ts
                        other.updated_at = ts
                        for ck in list(self.leases.keys()):
                            if self.leases[ck].track_id == other_id and not self.leases[ck].active_task_id:
                                self.leases.pop(ck, None)
                        for pk in [k for k, v in self.pins.items() if v == other_id]:
                            self.pins.pop(pk, None)
            self.canonical_holds.clear()
            self.promotion_history.append({
                "trackId": tid,
                "modelVersion": track.model_version,
                "globalStep": int(track.global_step),
                "totalTokens": int(track.total_tokens),
                "promotedAt": ts,
                "previous": previous_summary or {},
            })
            self.save()
            return track

    def traffic_snapshot(self) -> dict:
        with self._lock:
            total = len(self.recent_assignments)
            counts: Dict[str, int] = {}
            for a in self.recent_assignments:
                counts[a] = counts.get(a, 0) + 1
            shares = {k: round(v / total, 4) for k, v in counts.items()} if total else {}
            return {
                "windowSize": total,
                "counts": counts,
                "shares": shares,
            }
