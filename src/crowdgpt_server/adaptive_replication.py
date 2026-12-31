"""BOINC-style adaptive replication and CPU statistical guardrails.

Every volunteer starts at 100% paired cross-checking. Once an authenticated
account builds a clean streak of verified paired passes (seeded on upgrade from
its already-verified ``contributions`` when ``byzantine_flags == 0``), its
pairing probability decays smoothly toward a tunable spot-check floor
(default 25%, adjustable via
``POST /api/admin/adaptive_replication`` or ``CROWDGPT_ADAPTIVE_MIN_RATE``):

    P_pair(k) = 1.0                                      if k < threshold
              = max(min_rate, threshold / (k + 1))       otherwise

where ``threshold = min_streak * (1 + byzantine_flags)``.

Anti-gaming invariants:
  * Anonymous (unauthenticated) clients never graduate to solo.
  * Coin-flip outcomes are sticky per user: rolling a spot-check sets
    ``adaptive_must_pair = True`` until a paired cross-check actually passes,
    so disconnecting or re-polling cannot re-roll for a solo task.
  * Only a *paired* cross-check pass advances ``consecutive_valid``; solo
    passes credit leaderboard ``contributions`` without inflating trust.
  * Every solo delta still passes CPU statistical checks (finiteness, step-
    normalized norm envelope, 16-band coarse layer-norm fingerprint, and fleet
    velocity cosine against outer momentum) calibrated strictly from recent
    *paired* pools. Any failure rejects the delta, resets ``consecutive_valid``
    to 0, and forces ``adaptive_must_pair = True``.
  * On an ambiguous n=2 mismatch, the first mismatch forces a single paired
    re-check without wiping a veteran's streak (preventing griefing by a new
    malicious partner); a second consecutive n=2 mismatch resets the streak.

Pure stdlib so both the coordinator and stdlib-only tests can import it without
Torch or FastAPI.
"""

from __future__ import annotations

import json
import math
import os
import secrets
import statistics
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

PROFILE_BANDS = 16
REF_STATS_VERSION = 2
DEFAULT_REF_LR = 1e-4
MIN_RATE_LO = 0.01
MIN_RATE_HI = 1.0
DEFAULT_MIN_RATE = 0.25
MIN_STREAK_LO = 1
MIN_STREAK_HI = 10_000
SOLO_WEIGHT_LO = 0.05
SOLO_WEIGHT_HI = 1.0


def _parse_bool(raw, default: bool) -> bool:
    if raw is None or str(raw).strip() == "":
        return default
    return str(raw).strip().lower() not in ("0", "false", "no", "off")


def _parse_int(raw, default: int, *, lo: int, hi: int) -> int:
    if raw is None or str(raw).strip() == "":
        return default
    try:
        v = int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return default
    return max(lo, min(hi, v))


def _parse_float(raw, default: float, *, lo: float, hi: float) -> float:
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
class AdaptiveConfig:
    enabled: bool = True
    min_streak: int = 5
    min_rate: float = DEFAULT_MIN_RATE
    solo_weight: float = 1.0
    max_norm_ratio: float = 4.0
    min_profile_cos: float = 0.70
    min_fleet_cos: float = -0.02
    max_fleet_cos: float = 0.95
    min_ref_pools: int = 2
    ref_window: int = 32
    profile_bands: int = PROFILE_BANDS

    def describe(self) -> dict:
        return {
            "enabled": self.enabled,
            "minStreak": self.min_streak,
            "minPairingRate": self.min_rate,
            "soloWeight": self.solo_weight,
            "maxNormRatio": self.max_norm_ratio,
            "minProfileCos": self.min_profile_cos,
            "minFleetCos": self.min_fleet_cos,
            "maxFleetCos": self.max_fleet_cos,
            "minRefPools": self.min_ref_pools,
            "refWindow": self.ref_window,
            "profileBands": self.profile_bands,
        }


def config_from_env(env: Optional[dict] = None) -> AdaptiveConfig:
    src = os.environ if env is None else env
    rate = src.get("CROWDGPT_ADAPTIVE_MIN_RATE")
    # Keep full pairing on an unparseable or non-finite value. An omitted or
    # blank value selects the rollout default.
    floor = DEFAULT_MIN_RATE if rate is None or not str(rate).strip() else _parse_float(
        rate, 1.0, lo=MIN_RATE_LO, hi=MIN_RATE_HI)
    return AdaptiveConfig(
        enabled=_parse_bool(src.get("CROWDGPT_ADAPTIVE_REPLICATION"), True),
        min_streak=_parse_int(src.get("CROWDGPT_ADAPTIVE_MIN_STREAK"), 5, lo=MIN_STREAK_LO, hi=MIN_STREAK_HI),
        min_rate=floor,
        solo_weight=_parse_float(src.get("CROWDGPT_ADAPTIVE_SOLO_WEIGHT"), 1.0, lo=SOLO_WEIGHT_LO, hi=SOLO_WEIGHT_HI),
        max_norm_ratio=_parse_float(src.get("CROWDGPT_ADAPTIVE_MAX_NORM_RATIO"), 4.0, lo=1.1, hi=100.0),
        min_profile_cos=_parse_float(src.get("CROWDGPT_ADAPTIVE_MIN_PROFILE_COS"), 0.70, lo=0.0, hi=0.99),
        min_fleet_cos=_parse_float(src.get("CROWDGPT_ADAPTIVE_MIN_FLEET_COS"), -0.02, lo=-1.0, hi=0.5),
        max_fleet_cos=_parse_float(src.get("CROWDGPT_ADAPTIVE_MAX_FLEET_COS"), 0.95, lo=0.5, hi=1.01),
        min_ref_pools=_parse_int(src.get("CROWDGPT_ADAPTIVE_MIN_REF_POOLS"), 2, lo=1, hi=64),
        ref_window=_parse_int(src.get("CROWDGPT_ADAPTIVE_REF_WINDOW"), 32, lo=4, hi=256),
        profile_bands=PROFILE_BANDS,
    )


def validate_override_fields(*, min_rate: Any = None, enabled: Any = None,
                             min_streak: Any = None, solo_weight: Any = None) -> dict:
    """Validate runtime-tunable adaptive-replication overrides strictly.

    Raises ``ValueError`` instead of silently clamping so operator typos (e.g.
    passing ``min_rate=50`` instead of ``0.50``) fail loudly with HTTP 400.
    """
    out: dict[str, Any] = {}
    if enabled is not None:
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be a boolean")
        out["enabled"] = enabled
    if min_rate is not None:
        if isinstance(min_rate, bool) or not isinstance(min_rate, (int, float)):
            raise ValueError("min_rate must be a number between 0.01 and 1.0")
        v = float(min_rate)
        if not math.isfinite(v) or v < MIN_RATE_LO or v > MIN_RATE_HI:
            raise ValueError(f"min_rate must be between {MIN_RATE_LO} and {MIN_RATE_HI}")
        out["min_rate"] = v
    if min_streak is not None:
        if isinstance(min_streak, bool) or not isinstance(min_streak, int):
            raise ValueError(f"min_streak must be an integer between {MIN_STREAK_LO} and {MIN_STREAK_HI}")
        if min_streak < MIN_STREAK_LO or min_streak > MIN_STREAK_HI:
            raise ValueError(f"min_streak must be between {MIN_STREAK_LO} and {MIN_STREAK_HI}")
        out["min_streak"] = int(min_streak)
    if solo_weight is not None:
        if isinstance(solo_weight, bool) or not isinstance(solo_weight, (int, float)):
            raise ValueError(f"solo_weight must be a number between {SOLO_WEIGHT_LO} and {SOLO_WEIGHT_HI}")
        v = float(solo_weight)
        if not math.isfinite(v) or v < SOLO_WEIGHT_LO or v > SOLO_WEIGHT_HI:
            raise ValueError(f"solo_weight must be between {SOLO_WEIGHT_LO} and {SOLO_WEIGHT_HI}")
        out["solo_weight"] = v
    return out


def apply_overrides(base: AdaptiveConfig, overrides: Optional[dict]) -> AdaptiveConfig:
    """Overlay validated runtime overrides onto ``base``."""
    if not isinstance(overrides, dict) or not overrides:
        return base
    clean = validate_override_fields(
        min_rate=overrides.get("min_rate"),
        enabled=overrides.get("enabled"),
        min_streak=overrides.get("min_streak"),
        solo_weight=overrides.get("solo_weight"),
    )
    return replace(base, **clean) if clean else base


def load_overrides(path: Path) -> dict:
    """Load persisted runtime overrides from JSON; empty dict if missing/corrupt."""
    try:
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        raw = data.get("overrides", data)
        if not isinstance(raw, dict):
            return {}
        out: dict[str, Any] = {}
        for k in ("enabled", "min_rate", "min_streak", "solo_weight"):
            if k in raw and raw[k] is not None:
                try:
                    out.update(validate_override_fields(**{k: raw[k]}))
                except ValueError:
                    pass
        return out
    except Exception:
        return {}


def save_overrides(path: Path, overrides: dict) -> None:
    """Persist runtime overrides atomically; remove the file when cleared."""
    if not overrides:
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass
        return
    clean = validate_override_fields(
        min_rate=overrides.get("min_rate"),
        enabled=overrides.get("enabled"),
        min_streak=overrides.get("min_streak"),
        solo_weight=overrides.get("solo_weight"),
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps({"overrides": clean}, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def load_config(path: Path, env: Optional[dict] = None) -> tuple[AdaptiveConfig, dict]:
    """Load env config overlaid with any persisted admin overrides."""
    base = config_from_env(env)
    overrides = load_overrides(path)
    return apply_overrides(base, overrides), overrides


def effective_streak(stats: Optional[dict], *, verified_submissions: int = 0) -> int:
    """Return a volunteer's consecutive verified paired streak.

    Accounts created before adaptive replication existed lack a persisted
    ``consecutive_valid`` counter; we seed them from verified work already on
    record (``stats["contributions"]`` and any verified orchestrator count),
    provided they have zero historical ``byzantine_flags``.
    """
    if not isinstance(stats, dict):
        return 0
    if "consecutive_valid" in stats and stats["consecutive_valid"] is not None:
        try:
            return max(0, int(stats["consecutive_valid"]))
        except (TypeError, ValueError):
            return 0
    try:
        flags = max(0, int(stats.get("byzantine_flags", 0) or 0))
    except (TypeError, ValueError):
        flags = 0
    if flags > 0:
        return 0
    try:
        prior = max(0, int(stats.get("contributions", 0) or 0))
    except (TypeError, ValueError):
        prior = 0
    try:
        orch_verified = max(0, int(verified_submissions or 0))
    except (TypeError, ValueError):
        orch_verified = 0
    return max(prior, orch_verified)


def effective_min_streak(byzantine_flags: int, *, min_streak: int) -> int:
    """Each historical Byzantine flag doubles the clean streak required for solo."""
    base = max(1, int(min_streak))
    flags = max(0, int(byzantine_flags or 0))
    return base * (1 + flags)


def pairing_rate(streak: int, *, min_streak: int = 5, min_rate: float = DEFAULT_MIN_RATE,
                 byzantine_flags: int = 0) -> float:
    """BOINC-style pairing probability in ``[min_rate, 1.0]``."""
    s = max(0, int(streak))
    floor = max(0.01, min(1.0, float(min_rate)))
    threshold = effective_min_streak(byzantine_flags, min_streak=min_streak)
    if s < threshold:
        return 1.0
    return max(floor, min(1.0, threshold / float(s + 1)))


def user_adaptive_summary(stats: Optional[dict], cfg: AdaptiveConfig, *,
                          verified_submissions: int = 0) -> dict:
    """Public/profile snapshot of a user's adaptive-replication status."""
    s = effective_streak(stats, verified_submissions=verified_submissions)
    flags = max(0, int((stats or {}).get("byzantine_flags", 0) or 0))
    rate = pairing_rate(s, min_streak=cfg.min_streak, min_rate=cfg.min_rate,
                        byzantine_flags=flags) if cfg.enabled else 1.0
    must_pair = bool((stats or {}).get("adaptive_must_pair", False))
    return {
        "consecutiveValid": s,
        "pairingRate": round(1.0 if must_pair else rate, 4),
        "basePairingRate": round(rate, 4),
        "mustPairNext": must_pair,
        "soloAccepted": max(0, int((stats or {}).get("adaptive_solo_accepted", 0) or 0)),
        "minStreakRequired": effective_min_streak(flags, min_streak=cfg.min_streak),
    }


def decide_assignment(stats: dict, cfg: AdaptiveConfig, *,
                      verified_submissions: int = 0,
                      rand: Optional[Callable[[], float]] = None,
                      ref_count: Optional[int] = None) -> tuple[str, dict]:
    """Choose ``"pair"`` or ``"solo"`` for an authenticated volunteer's next task.

    Mutates ``stats`` to persist sticky decisions so a volunteer cannot abort
    and re-poll to dodge a spot-check. Returns ``(mode, info)`` where
    ``info["changed"]`` tells the caller whether ``users_db`` needs saving.
    """
    streak = effective_streak(stats, verified_submissions=verified_submissions)
    flags = max(0, int(stats.get("byzantine_flags", 0) or 0))
    threshold = effective_min_streak(flags, min_streak=cfg.min_streak)
    rate = pairing_rate(streak, min_streak=cfg.min_streak, min_rate=cfg.min_rate,
                        byzantine_flags=flags)

    if not cfg.enabled:
        return "pair", {"streak": streak, "pairingRate": 1.0, "reason": "disabled", "changed": False}
    if stats.get("adaptive_must_pair"):
        return "pair", {"streak": streak, "pairingRate": rate, "reason": "sticky_audit", "changed": False}
    if rate >= 1.0:
        # Raising min_rate back to 1.0 (or raising min_streak) acts as an immediate
        # brake: cancel any unconsumed pending solo grant rather than letting it run solo.
        changed = bool(stats.get("adaptive_solo_granted"))
        if changed:
            stats["adaptive_solo_granted"] = False
        reason = "floor" if streak >= threshold else "warmup"
        return "pair", {"streak": streak, "pairingRate": 1.0, "reason": reason, "changed": changed}
    if ref_count is not None and ref_count < cfg.min_ref_pools:
        # Without enough paired pools to compare against, a solo delta could only be checked
        # for finite values, so everyone pairs until the reference is rebuilt. A pending solo
        # grant is kept for later.
        return "pair", {"streak": streak, "pairingRate": 1.0, "reason": "cold_start", "changed": False}
    if stats.get("adaptive_solo_granted"):
        return "solo", {"streak": streak, "pairingRate": rate, "reason": "sticky_solo", "changed": False}

    # Freeze any legacy-seeded streak before recording sticky flags so solo
    # credits never implicitly inflate consecutive_valid.
    stats["consecutive_valid"] = streak
    draw = float(rand() if rand is not None else secrets.SystemRandom().random())
    if draw < rate:
        stats["adaptive_must_pair"] = True
        stats["adaptive_solo_granted"] = False
        return "pair", {"streak": streak, "pairingRate": rate, "reason": "spot_check", "changed": True}
    stats["adaptive_solo_granted"] = True
    return "solo", {"streak": streak, "pairingRate": rate, "reason": "adaptive_solo", "changed": True}


def consume_solo_grant(stats: dict) -> bool:
    """Clear the sticky solo token once an adaptive-solo pool has activated."""
    if stats.get("adaptive_solo_granted"):
        stats["adaptive_solo_granted"] = False
        return True
    return False


def record_paired_pass(stats: dict, *, verified_submissions: int = 0) -> int:
    """Advance streak and clear any pending audit after a paired cross-check pass."""
    streak = effective_streak(stats, verified_submissions=verified_submissions) + 1
    stats["consecutive_valid"] = streak
    stats["adaptive_must_pair"] = False
    stats["adaptive_solo_granted"] = False
    stats["adaptive_n2_mismatch_pending"] = False
    return streak


def record_solo_pass(stats: dict, *, verified_submissions: int = 0) -> int:
    """Record an accepted adaptive-solo pool without inflating ``consecutive_valid``."""
    streak = effective_streak(stats, verified_submissions=verified_submissions)
    stats["consecutive_valid"] = streak
    stats["adaptive_solo_granted"] = False
    stats["adaptive_solo_accepted"] = int(stats.get("adaptive_solo_accepted", 0) or 0) + 1
    return streak


def record_paired_n2_mismatch(stats: dict, *, verified_submissions: int = 0) -> dict:
    """Handle an ambiguous n=2 cross-check mismatch without letting 1 bad peer
    immediately grief a veteran's streak.

    First mismatch: preserve streak, require a paired re-check on the next task.
    Second consecutive mismatch: reset streak to 0 and keep requiring pairing.
    """
    streak = effective_streak(stats, verified_submissions=verified_submissions)
    stats["adaptive_must_pair"] = True
    stats["adaptive_solo_granted"] = False
    if stats.get("adaptive_n2_mismatch_pending"):
        stats["consecutive_valid"] = 0
        stats["adaptive_n2_mismatch_pending"] = False
        return {"reset": True, "streak": 0}
    stats["consecutive_valid"] = streak
    stats["adaptive_n2_mismatch_pending"] = True
    return {"reset": False, "streak": streak}


def record_violation(stats: dict, reason: str = "") -> None:
    """Reset streak to 0 and force pairing after a confirmed fault or stat rejection."""
    stats["consecutive_valid"] = 0
    stats["adaptive_must_pair"] = True
    stats["adaptive_solo_granted"] = False
    stats["adaptive_n2_mismatch_pending"] = False
    if reason:
        stats["adaptive_last_rejection"] = str(reason)[:160]


def normalize_profile(band_norms: Sequence[float]) -> Optional[list[float]]:
    """Unit-normalize a coarse band-norm vector; None if empty or zero/non-finite."""
    vals = []
    sq = 0.0
    for x in band_norms:
        f = float(x)
        if not math.isfinite(f) or f < 0.0:
            return None
        vals.append(f)
        sq += f * f
    if not vals or sq <= 0.0:
        return None
    inv = 1.0 / math.sqrt(sq)
    return [v * inv for v in vals]


def cosine_lists(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return max(-1.0, min(1.0, dot / (na * nb)))


def effective_step_scale(opt_steps: int, *, warmup_steps: int = 0,
                         target_lr: Optional[float] = None,
                         ref_lr: float = DEFAULT_REF_LR) -> float:
    """Expected RMS norm scale for ``opt_steps`` AdamW steps under linear LR warmup.

    Clients apply linear warmup ``scale(k) = min(1.0, (k + 1) / warmup_steps)`` for
    0-based optimizer step ``k``. For independent step updates whose magnitudes scale
    with learning rate, the RMS delta norm scales with:

        sqrt(sum_{k=0}^{opt_steps-1} scale(k)^2) * (target_lr / ref_lr)

    When ``warmup_steps <= 0`` and ``target_lr is None`` this reduces exactly to
    ``sqrt(opt_steps)``. Accounting for warmup prevents false ``norm_envelope``
    rejections on slow GPUs running 2-3 optimizer steps under ``targetWarmupSteps=10``
    (where average LR is 5-7x below full LR), and accounting for ``target_lr`` keeps
    mixed-LR and WSD-decayed pools calibrated on a single scale.
    """
    steps = max(1, int(opt_steps or 1))
    ws = max(0, int(warmup_steps or 0))
    if ws <= 0:
        eff_steps = float(steps)
    else:
        w_n = min(steps, ws)
        # sum_{k=1}^{w_n} (k / ws)^2 = w_n * (w_n + 1) * (2*w_n + 1) / (6 * ws^2)
        warmup_sq = (w_n * (w_n + 1) * (2 * w_n + 1)) / (6.0 * ws * ws)
        eff_steps = warmup_sq + max(0, steps - ws)
    scale = math.sqrt(max(1e-12, eff_steps))
    if target_lr is not None:
        lr_val = float(target_lr)
        if math.isfinite(lr_val) and lr_val > 0.0 and math.isfinite(ref_lr) and ref_lr > 0.0:
            scale *= lr_val / float(ref_lr)
    return scale


class PairedRefStats:
    """Rolling statistical baseline calibrated solely from passed *paired* pools."""

    def __init__(self, *, model_size: int = 0, max_entries: int = 32,
                 profile_bands: int = PROFILE_BANDS):
        self.model_size = int(model_size)
        self.max_entries = max(4, int(max_entries))
        self.profile_bands = max(1, int(profile_bands))
        self.entries: list[dict] = []

    @property
    def count(self) -> int:
        return len(self.entries)

    def reset(self, model_size: int) -> None:
        self.model_size = int(model_size)
        self.entries.clear()

    def record(self, *, norm: float, opt_steps: int, band_norms: Sequence[float],
               warmup_steps: int = 0, target_lr: Optional[float] = None,
               model_size: Optional[int] = None) -> bool:
        if model_size is not None and int(model_size) != self.model_size:
            self.reset(int(model_size))
        if not math.isfinite(norm) or norm <= 0.0:
            return False
        scale = effective_step_scale(opt_steps, warmup_steps=warmup_steps, target_lr=target_lr)
        prof = normalize_profile(band_norms)
        if prof is None or len(prof) != self.profile_bands:
            return False
        rate = float(norm) / scale
        self.entries.append({"rate": rate, "profile": [round(v, 6) for v in prof]})
        if len(self.entries) > self.max_entries:
            self.entries = self.entries[-self.max_entries:]
        return True

    def median_rate(self) -> Optional[float]:
        if not self.entries:
            return None
        return float(statistics.median(e["rate"] for e in self.entries))

    def median_profile(self) -> Optional[list[float]]:
        if not self.entries:
            return None
        med = [
            float(statistics.median(e["profile"][i] for e in self.entries))
            for i in range(self.profile_bands)
        ]
        return normalize_profile(med)

    def to_dict(self) -> dict:
        return {
            "version": REF_STATS_VERSION,
            "modelSize": self.model_size,
            "profileBands": self.profile_bands,
            "entries": list(self.entries),
        }

    def save(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
        try:
            tmp.write_text(json.dumps(self.to_dict()), encoding="utf-8")
            os.replace(tmp, path)
        finally:
            if tmp.exists():
                try:
                    tmp.unlink()
                except OSError:
                    pass

    @classmethod
    def load(cls, path: Path, *, model_size: int, max_entries: int = 32,
             profile_bands: int = PROFILE_BANDS) -> "PairedRefStats":
        inst = cls(model_size=model_size, max_entries=max_entries,
                   profile_bands=profile_bands)
        path = Path(path)
        if not path.exists():
            return inst
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return inst
        if not isinstance(data, dict):
            return inst
        raw_version = data.get("version", 0)
        if isinstance(raw_version, bool):
            return inst
        try:
            version = int(raw_version)
        except (TypeError, ValueError):
            return inst
        if version != REF_STATS_VERSION:
            return inst
        raw_model_size = data.get("modelSize", -1)
        raw_profile_bands = data.get("profileBands", -1)
        if isinstance(raw_model_size, bool) or isinstance(raw_profile_bands, bool):
            return inst
        try:
            file_model_size = int(raw_model_size)
            file_profile_bands = int(raw_profile_bands)
        except (TypeError, ValueError):
            return inst
        if file_model_size != int(model_size):
            return inst
        if file_profile_bands != int(profile_bands):
            return inst
        raw_entries = data.get("entries")
        if not isinstance(raw_entries, list):
            return inst
        for entry in raw_entries:
            if not isinstance(entry, dict):
                continue
            rate = entry.get("rate")
            prof = entry.get("profile")
            if (isinstance(rate, (int, float)) and not isinstance(rate, bool)
                    and math.isfinite(rate) and rate > 0
                    and isinstance(prof, list) and len(prof) == profile_bands
                    and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in prof)):
                normed = normalize_profile(prof)
                if normed is not None:
                    inst.entries.append({"rate": float(rate), "profile": normed})
        if len(inst.entries) > inst.max_entries:
            inst.entries = inst.entries[-inst.max_entries:]
        return inst


def evaluate_solo_stats(*, norm: float, opt_steps: int,
                        band_norms: Optional[Sequence[float]],
                        fleet_cos: Optional[float],
                        ref_stats: PairedRefStats,
                        cfg: AdaptiveConfig,
                        warmup_steps: int = 0,
                        target_lr: Optional[float] = None) -> dict:
    """CPU statistical gate for an adaptive-solo delta.

    Returns ``{"accepted": bool, "reason": str, "metrics": dict}``.
    """
    steps = max(1, int(opt_steps or 1))
    ws = max(0, int(warmup_steps or 0))
    eff_scale = effective_step_scale(steps, warmup_steps=ws, target_lr=target_lr)
    metrics: dict = {
        "norm": float(norm) if math.isfinite(norm) else None,
        "optSteps": steps,
        "warmupSteps": ws,
        "stepScale": eff_scale,
        "refPools": ref_stats.count,
    }
    if target_lr is not None and math.isfinite(float(target_lr)) and float(target_lr) > 0.0:
        metrics["targetLr"] = float(target_lr)
    if not math.isfinite(norm) or norm <= 0.0:
        return {"accepted": False, "reason": "non_finite_or_zero", "metrics": metrics}

    step_rate = float(norm) / eff_scale
    metrics["stepRate"] = step_rate

    if fleet_cos is not None:
        if not math.isfinite(fleet_cos):
            return {"accepted": False, "reason": "non_finite_fleet_cos", "metrics": metrics}
        metrics["fleetCos"] = float(fleet_cos)
        if fleet_cos < cfg.min_fleet_cos:
            return {"accepted": False, "reason": "fleet_cos_low", "metrics": metrics}
        if fleet_cos > cfg.max_fleet_cos:
            return {"accepted": False, "reason": "fleet_cos_replay", "metrics": metrics}

    cand_profile = normalize_profile(band_norms) if band_norms is not None else None
    if ref_stats.count < cfg.min_ref_pools:
        # A solo task handed out before the reference was cleared. It can't be checked, so it
        # is dropped, but the account did nothing wrong, so it is not a violation.
        return {"accepted": False, "reason": "cold_start", "metrics": metrics, "penalize": False}

    med_rate = ref_stats.median_rate()
    if med_rate is not None and med_rate > 0.0:
        norm_ratio = max(step_rate, med_rate) / max(1e-12, min(step_rate, med_rate))
        metrics["medianStepRate"] = med_rate
        metrics["normRatio"] = norm_ratio
        if norm_ratio > cfg.max_norm_ratio:
            return {"accepted": False, "reason": "norm_envelope", "metrics": metrics}

    med_profile = ref_stats.median_profile()
    if med_profile is not None:
        if cand_profile is None or len(cand_profile) != len(med_profile):
            return {"accepted": False, "reason": "band_profile_missing", "metrics": metrics}
        pcos = cosine_lists(cand_profile, med_profile)
        metrics["profileCos"] = pcos
        if pcos < cfg.min_profile_cos:
            return {"accepted": False, "reason": "band_profile", "metrics": metrics}

    return {"accepted": True, "reason": "ok", "metrics": metrics}
