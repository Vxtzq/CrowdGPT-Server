"""DiLoCo's outer step, as the aggregator needs it.

DiLoCo differs from plain federated averaging by one thing: the *outer* optimizer
has Nesterov momentum across rounds (arXiv 2311.08105, Algorithm 1 / PyTorch
``SGD(lr, momentum=beta, nesterov=True)``).

Let ``g_t = theta_{t-1} - mean_client_weights = -s_t`` be round ``t``'s outer
pseudo-gradient, where ``s_t = sum_i eff_i * d_i`` is the weighted delta sum.
With velocity buffer ``v_t``:

    v_t = beta * v_{t-1} + g_t
    Nesterov:   theta_t = theta_{t-1} - lr * (g_t + beta * v_t)
                        = theta_{t-1} + lr * (1 + beta) * s_t - lr * beta^2 * v_{t-1}
    Heavy-ball: theta_t = theta_{t-1} - lr * v_t
                        = theta_{t-1} + lr * s_t - lr * beta * v_{t-1}

The complication is that the server never materialises the mean. It streams each
delta straight into ``global_weights`` with a scale (``stream_add_base_delta``).
Because both forms depend linearly on ``v_{t-1}`` and ``s_t``, the exact same
update is expressible in streaming form with one carried velocity vector ``v``:

    w += carry * v                        # once at the start of the step
    v *= decay                            # beta (NOT zero: preserves velocity EMA)
    for each delta:
        w += weight * eff * d
        v += buffer * eff * d             # buffer = -1.0, so v becomes beta*v + g_t
"""

from __future__ import annotations

import math

# Above this the update is not "momentum", it is divergence: 0.9-0.99 is the range
# every DiLoCo variant uses.
MAX_MOMENTUM = 0.99
DEFAULT_MOMENTUM = 0.9
MAX_MLA_ALPHA = 2.0


def resolve_mla_alpha(raw, *, default: float = 0.0) -> float:
    """Parse Momentum Lookahead (MLA) extrapolation factor ``alpha`` in ``[0.0, 2.0]``.

    ``default=0.0`` disables MLA so existing v1.6/v1.7 deployments remain bit-identical.
    """
    if raw is None or raw == "":
        return float(default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(value):
        return float(default)
    return max(0.0, min(MAX_MLA_ALPHA, value))


def mla_adjust_delta(delta, prev_delta, alpha: float):
    """Apply Momentum Lookahead ``d_eff = d + alpha * (d - d_prev)`` for async staleness compensation."""
    a = resolve_mla_alpha(alpha, default=0.0)
    if a <= 0.0 or prev_delta is None:
        return delta
    return delta + a * (delta - prev_delta)


def resolve_momentum(raw, *, default: float = 0.0) -> float:
    """Parse a configured/environment momentum value, clamped to a sane range.

    ``default=0.0`` means "off", which is the behaviour the server shipped with:
    a deployment that does not ask for DiLoCo semantics must not get them
    implicitly, because it changes every round's magnitude.
    """
    if raw is None or raw == "":
        return float(default)
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(value):            # NaN / +-inf
        return float(default)
    return max(0.0, min(MAX_MOMENTUM, value))


def nesterov_step(theta, grad, velocity=None, *, lr: float,
                  momentum: float = DEFAULT_MOMENTUM, nesterov: bool = True):
    """One outer step in vector form, returning ``(new_theta, new_velocity)``.

    Matches PyTorch ``torch.optim.SGD(lr=lr, momentum=momentum, nesterov=nesterov)``
    with ``grad = theta - mean_client_weights``.
    """
    beta = max(0.0, min(MAX_MOMENTUM, float(momentum)))
    v = grad if velocity is None else (beta * velocity + grad)
    step = (grad + beta * v) if nesterov else v
    return theta - lr * step, v


def nesterov_update(theta, grad, prev_grad=None, *, lr: float,
                    momentum: float = DEFAULT_MOMENTUM, nesterov: bool = True):
    """One outer step in vector form (returns ``new_theta`` only).

    ``prev_grad`` is the carried velocity ``v_{t-1}`` (or ``None`` on step 1).
    Callers that need to carry velocity across steps should use :func:`nesterov_step`.
    """
    new_theta, _ = nesterov_step(theta, grad, prev_grad, lr=lr,
                                 momentum=momentum, nesterov=nesterov)
    return new_theta


def streaming_scales(*, lr: float, momentum: float, nesterov: bool = True,
                     step_fraction: float = 1.0) -> dict:
    """Scales for the streaming form, which is what the aggregator can afford.

    Per step, with ``v`` the carried velocity vector (``v_0 = 0``) and ``d_i`` a
    delta with effective weight ``eff_i``::

        w += carry * v                        # apply carried velocity, once
        v *= decay                            # v <- b_eff * v_{t-1}
        for each delta:
            w += weight * eff * d
            v += buffer * eff * d             # v <- b_eff * v_{t-1} + g_t

    With ``s = sum(eff_i * d_i)`` and ``g = -s``, ``buffer = -1.0`` in both
    variants, stored lr-free so changing the LR schedule does not rescale history.

    ``step_fraction`` (``dt``, default ``1.0``) supports fractional-step online
    updates where each call applies a ``dt`` share of one full DiLoCo outer step
    (``s_sub`` already carries ``dt`` via ``eff_i``):

        ``b_eff = beta ** dt``
        ``v_t   = b_eff * v_{t-1} + g_sub``
        Nesterov:   ``theta_t = theta_{t-1} - lr * (g_sub + dt * b_eff * v_t)``
                    -> ``carry = -lr * dt * b_eff^2``, ``decay = b_eff``,
                       ``weight = lr * (1 + dt * b_eff)``.
        Heavy-ball: ``theta_t = theta_{t-1} - lr * dt * v_t``
                    -> ``carry = -lr * dt * b_eff``, ``decay = b_eff``,
                       ``weight = lr * dt``.

    At ``step_fraction == 1.0`` (round mode) this is bit-identical to PyTorch
    ``SGD(lr, momentum=beta, nesterov=nesterov)``. For ``0 < dt < 1`` (online
    mode), ``1/dt`` consecutive pools compound to ``(beta ** dt)^(1/dt) == beta``
    across a full step instead of decaying velocity by ``beta^(1/dt)``.
    """
    beta = max(0.0, min(MAX_MOMENTUM, float(momentum)))
    try:
        dt = float(step_fraction)
    except (TypeError, ValueError):
        dt = 1.0
    if not math.isfinite(dt) or dt < 0.0:
        dt = 0.0
    if beta == 0.0:
        return {
            "carry": 0.0,
            "decay": 0.0,
            "weight": float(lr),
            "buffer": -1.0,
            "factor": 1.0,
        }
    b_eff = beta ** dt
    return {
        "carry": -float(lr) * dt * (b_eff * b_eff) if nesterov else -float(lr) * dt * b_eff,
        "decay": b_eff,
        "weight": float(lr) * (1.0 + dt * b_eff) if nesterov else float(lr) * dt,
        "buffer": -1.0,
        "factor": (1.0 + dt * b_eff) if nesterov else dt,
    }


def buffer_bytes(model_size: int, dtype_size: int = 4) -> float:
    """Size of the carried velocity in GB, for the memory guard."""
    return model_size * dtype_size / (1024 ** 3)
