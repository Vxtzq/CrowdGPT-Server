"""Token-based Warmup-Stable-Decay for v1.7 client LR offers.

Clocked by committed training work, independent of the outer optimizer and
per-task AdamW warmup. No client protocol changes.
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Schedule:
    enabled: bool = False
    total: int = 600_000_000_000
    decay: int = 60_000_000_000
    warmup: int = 0
    floor: float = 0.1

    def __post_init__(self):
        if not (0 <= self.warmup < self.total and 0 < self.decay <= self.total - self.warmup):
            raise ValueError("Invalid WSD token budget: require warmup >= 0, decay > 0 and warmup + decay <= total")
        if not 0 < self.floor <= 1:
            raise ValueError("CROWDGPT_WSD_MIN_RATIO must be in (0, 1]")

    @classmethod
    def from_env(cls, env):
        flag = env.get("CROWDGPT_WSD", "0").strip()
        if flag not in ("0", "1"):
            raise ValueError("CROWDGPT_WSD must be 0 or 1")
        return cls(flag == "1", int(env.get("CROWDGPT_WSD_TOTAL_TOKENS", cls.total)),
                   int(env.get("CROWDGPT_WSD_DECAY_TOKENS", cls.decay)),
                   int(env.get("CROWDGPT_WSD_WARMUP_TOKENS", cls.warmup)),
                   float(env.get("CROWDGPT_WSD_MIN_RATIO", cls.floor)))

    def offer(self, tokens: int, peak: float) -> tuple[str, float]:
        if not self.enabled:
            return "off", peak
        if tokens < self.warmup:
            # Positive from the very first pool, whose optimizer also warms up.
            return "warmup", peak * (self.floor + (1 - self.floor) * tokens / self.warmup)
        if tokens >= self.total:
            return "floor", peak * self.floor
        start = self.total - self.decay
        if tokens < start:
            return "stable", peak
        t = (tokens - start) / self.decay
        return "decay", peak * (self.floor + (1 - self.floor) * 0.5 * (1 + math.cos(math.pi * t)))


@dataclass(frozen=True)
class Progress:
    tokens: int = 0
    # Positive if tracking began on an existing checkpoint with unknown history.
    since_step: int = 0

    def __post_init__(self):
        if any(type(n) is not int or n < 0 for n in (self.tokens, self.since_step)):
            raise ValueError("Invalid WSD progress")

    def snapshot(self):
        return {"appliedTokens": self.tokens, "untrackedThroughStep": self.since_step}

    @classmethod
    def restore(cls, metadata, step, enabled, prior=None):
        if type(step) is not int or step < 0 or not isinstance(metadata, dict):
            raise ValueError("Invalid WSD checkpoint")
        data = metadata.get("wsdProgress")
        if data is None:
            current = cls(0, step)
        else:
            if metadata.get("globalStep") != step:
                raise ValueError("WSD checkpoint step mismatch")
            current = cls(data["appliedTokens"], data["untrackedThroughStep"])
            if current.since_step > step:
                raise ValueError("WSD progress starts after this checkpoint")
        if current.since_step and prior is not None:
            # A one-time offset for a known prefix, never applied twice.
            offset = int(prior)
            if offset < 0:
                raise ValueError("CROWDGPT_WSD_PRIOR_TOKENS must be non-negative")
            current = cls(current.tokens + offset)
        if current.since_step and enabled:
            raise ValueError(f"Missing WSD token history through step {current.since_step}. "
                             "Supply CROWDGPT_WSD_PRIOR_TOKENS for that prefix or leave WSD off.")
        return current


def _identity(paths):
    # No extra multi-GB reads. A stale record must not describe a replacement file.
    return [[s.st_size, s.st_mtime_ns] for s in (p.stat() for p in paths)]


def save_latest(directory: Path, paths, step, progress):
    path = directory / "wsd_latest.json"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump({"globalStep": step, "weights": _identity(paths),
                   "wsdProgress": progress.snapshot()}, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_latest(directory: Path, paths, step, enabled, log, prior=None):
    path = directory / "wsd_latest.json"
    if not path.exists():
        return Progress.restore({}, step, enabled, prior)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if data["weights"] != _identity(paths):
            raise ValueError("WSD metadata does not match the saved weight files")
        saved_step = data["globalStep"]
        if type(saved_step) is not int or saved_step < 0 or not isinstance(data.get("wsdProgress"), dict):
            raise ValueError("Bad WSD checkpoint metadata")
        # Validate before trusting a stored offset, including in tracking-only mode.
        current = Progress.restore(data, saved_step, False)
    except (OSError, KeyError, TypeError, ValueError):
        if enabled:
            raise
        log.warning("WSD checkpoint mismatch. Marking previous work as untracked.", exc_info=True)
        return Progress(0, step)
    if saved_step != step:
        log.warning("WSD uses checkpoint step %d, global state reports %d", saved_step, step)
    if current.since_step:
        return Progress.restore(data, saved_step, enabled, prior)
    return current


def applied_tokens(pools, validated, *, batch_size, seq_len, fallback_steps, power_id):
    """Count only accepted deltas. Matching peers represent one token stream.

    A dense round may have combined multiple peers into one file. Power users
    in the shared solo bucket, on the other hand, contribute distinct work.
    """
    live = {path: int(df.tokens) for _, path, _, df, eff, _ in validated if eff > 0}
    total = 0
    for pool in pools:
        steps = max(1, int(pool.get("target_steps") or fallback_steps))
        bs = max(1, int(pool.get("target_bs") or batch_size or 1))
        cap = steps * bs * seq_len
        accepted = [max(0, live.pop(path)) for path, _ in pool["deltas"] if path in live]
        if not accepted:
            continue
        if pool["pool_id"] == power_id:
            total += min(sum(accepted), cap * pool.get("soloCount", len(accepted)))
        elif "mergedPeers" in pool:
            total += min(cap, sum(accepted) // max(1, pool["mergedPeers"]))
        else:
            total += sum(min(cap, n) for n in accepted) // len(accepted)
    return total
