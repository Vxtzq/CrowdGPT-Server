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

# Above this the update is not "momentum", it is divergence: 0.9-0.99 is the range
# every DiLoCo variant uses.
MAX_MOMENTUM = 0.99
DEFAULT_MOMENTUM = 0.9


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
    if value != value:                      # NaN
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


def streaming_scales(*, lr: float, momentum: float, nesterov: bool = True) -> dict:
    """Scales for the streaming form, which is what the aggregator can afford.

    Per step, with ``v`` the carried velocity vector (``v_0 = 0``) and ``d_i`` a
    delta with effective weight ``eff_i``::

        w += carry * v                        # apply carried velocity, once
        v *= decay                            # v <- beta * v_{t-1}
        for each delta:
            w += weight * eff * d
            v += buffer * eff * d             # v <- beta * v_{t-1} + g_t

    With ``s = sum(eff_i * d_i)`` and ``g = -s``, ``buffer = -1.0`` in both
    variants, stored lr-free so changing the LR schedule does not rescale history.

    Nesterov:
        ``v_t = b*v_{t-1} + g_t``, ``theta - lr*(g_t + b*v_t)``
        ``= theta + lr*(1+b)*s_t - lr*(b^2)*v_{t-1}``
        -> ``carry = -lr * b^2``, ``decay = b``, ``weight = lr * (1 + b)``.
    Heavy-ball:
        ``v_t = b*v_{t-1} + g_t``, ``theta - lr*v_t``
        ``= theta + lr*s_t - lr*b*v_{t-1}``
        -> ``carry = -lr * b``, ``decay = b``, ``weight = lr``.
    """
    beta = max(0.0, min(MAX_MOMENTUM, float(momentum)))
    return {
        "carry": -float(lr) * (beta * beta) if nesterov else -float(lr) * beta,
        "decay": beta,
        "weight": float(lr) * (1.0 + beta) if nesterov else float(lr),
        "buffer": -1.0,
        "factor": (1.0 + beta) if nesterov else 1.0,
    }


def buffer_bytes(model_size: int, dtype_size: int = 4) -> float:
    """Size of the carried velocity in GB, for the memory guard."""
    return model_size * dtype_size / (1024 ** 3)
