"""Cohort policy for matchmaking: target size, and the rescue seat.

The coordinator used to gate on a fixed cohort of three, which was fine while
several volunteers were always online and painful the moment one was not: a
peer could sit in `Pool matchmaking 2 (waiting for peers)` for hours while the
work it could already do went undone.

This module holds the arithmetic of the replacement, kept separate and
stdlib-only so both the coordinator and the standard-library-only CI job can
test it without importing FastAPI or Torch:

* the cohort **target** is `pool_size` (two by default);
* a pool may grow to a hard cap of `pool_size + overflow_max`;
* a seat above the target is a **rescue seat**: it only opens for a peer that
  has itself been waiting at least `starved_admit_s`, so a fresh arrival can
  never pad an existing pair into a trio just by being fast;
* activation is allowed one seat past the target *only while* a compatible
  starved peer is actually waiting, and never past `forming_timeout_s` — a
  rescue that nobody takes must not hold the round open forever.

Everything here is pure arithmetic on numbers the coordinator passes in, so the
behaviour is testable without a server, a socket or a clock.
"""

from __future__ import annotations

import math

MAX_OVERFLOW = 8          # nobody needs more than a handful of rescue seats
MAX_STARVED_S = 24 * 60 * 60
DEFAULT_STEP_DEADLINE_FRAC = 0.75


def parse_tokens_per_sec(raw, *, max_tps: float = 1_000_000.0) -> float:
    """Parse `X-Client-Tokens-Per-Sec`. Returns 0.0 when absent, invalid, or non-positive."""
    if raw is None:
        return 0.0
    try:
        value = float(str(raw).strip())
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value) or value <= 0.0:
        return 0.0
    cap = float(max_tps) if (max_tps and math.isfinite(max_tps) and max_tps > 0) else 1_000_000.0
    return min(value, cap)


def cap_steps_for_throughput(
    vram_steps: int,
    reported_tps,
    *,
    pool_complete_s: float,
    tokens_per_step: int,
    accum_steps: int = 1,
    budget_frac: float = DEFAULT_STEP_DEADLINE_FRAC,
    min_steps: int | None = None,
) -> tuple[int, float | None]:
    """Lower a pool's VRAM-sized step count so its slowest peer can finish inside `pool_complete_s`.

    Only ever lowers `vram_steps`: fast GPUs and older clients that do not send
    `X-Client-Tokens-Per-Sec` are unaffected. Reserves `(1 - budget_frac)` of
    `pool_complete_s` for weight download, model prep, and delta upload.
    """
    base = max(1, int(vram_steps))
    rates = []
    for r in (reported_tps or ()):
        try:
            v = float(r)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v) and v > 0.0:
            rates.append(v)
    if not rates:
        return base, None
    slowest = min(rates)
    frac = max(0.1, min(0.95, float(budget_frac)))
    train_budget_s = max(60.0, float(pool_complete_s) * frac)
    tps_per_step = max(1, int(tokens_per_step))
    budget_steps = int((slowest * train_budget_s) // tps_per_step)
    accum = max(1, int(accum_steps))
    if budget_steps >= accum:
        budget_steps = (budget_steps // accum) * accum
    floor = max(1, int(min_steps)) if min_steps is not None else max(1, accum * 2)
    floor = min(base, floor)
    return min(base, max(floor, budget_steps)), slowest


def resolve_overflow_max(raw) -> int:
    """Parse `CROWDGPT_POOL_OVERFLOW_MAX`. Unset or junk means 1 seat."""
    default = 1
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    try:
        value = int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return default
    if value < 0:
        return 0
    return min(value, MAX_OVERFLOW)


def resolve_starved_s(raw) -> int:
    """Parse `CROWDGPT_STARVED_ADMIT_S`. Zero is legal: rescue immediately."""
    default = 600
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        return default
    try:
        value = int(float(str(raw).strip()))
    except (TypeError, ValueError):
        return default
    if value < 0:
        return 0
    return min(value, MAX_STARVED_S)


def hard_cap(pool_size: int, overflow_max: int) -> int:
    """Largest cohort a single pool may reach."""
    return max(0, int(pool_size)) + max(0, int(overflow_max))


def admits(n_pool: int, waited_s: float, *, pool_size: int, overflow_max: int,
           starved_s: int) -> bool:
    """May one more peer join a pool that already holds `n_pool` clients?

    Below the target: yes, as always. Between the target and the hard cap: only
    if *this* peer has been waiting long enough, which is what stops a pool from
    being padded by whoever happens to poll next.
    """
    n = int(n_pool)
    if n < int(pool_size):
        return True
    if n >= hard_cap(pool_size, overflow_max):
        return False
    return float(waited_s) >= float(max(0, int(starved_s)))


def activation_target(*, pool_size: int, overflow_max: int, starved_waiting: bool,
                      forming_age_s: float, forming_timeout_s: float) -> int:
    """How many clients a pool needs before the round may start.

    Defaults to the target. While a compatible starved peer is waiting, the bar
    rises by at most one so that peer's poll can land as a rescue seat; if the
    pool has already been forming for `forming_timeout_s`, the bar drops back so
    an absent peer cannot delay the cohort indefinitely.
    """
    target = max(0, int(pool_size))
    if not starved_waiting:
        return target
    if int(overflow_max) <= 0:
        return target
    if float(forming_age_s) >= float(forming_timeout_s):
        return target
    return target + 1


def describe(*, pool_size: int, overflow_max: int, starved_s: int) -> dict:
    """One-line policy summary for the startup log and `/fl/round_status`."""
    return {
        "poolSize": int(pool_size),
        "overflowMax": int(overflow_max),
        "hardCap": hard_cap(pool_size, overflow_max),
        "starvedAdmitSeconds": int(starved_s),
    }
