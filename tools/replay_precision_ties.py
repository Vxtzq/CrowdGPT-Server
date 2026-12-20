"""Replay synthetic arrivals against the matchmaking unit-test harness.

Run from a server checkout with Python 3.11+. No coordinator, sockets, external
packages, production state, user records or accelerator are needed. This is a
design experiment. Nothing in the running server imports this file.
"""
import itertools
import re
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tests")]
from test_pool_stability_and_matchmaking import SafeMatchmakingFallbackTests

AGE_LIMIT_S = 30
CLOCK_START = 10_000.0


def project(ns, pool, incoming):
    # Compute both targets on a fresh list. The forming pool must stay unchanged.
    tentative = {**pool, "clients": [*pool["clients"], incoming]}
    return ns["_pool_target_autocast"](tentative), ns["_pool_target_optimizer"](tentative)


def proposed_winner(ns, incoming, now, candidates, key, incumbent):
    """Change only a short-wait, compatible, equal-priority precision tie."""
    old, fallback = incumbent
    mm = ns["MATCHMAKING"]
    if (fallback or ns.get("MODEL_VERSION", "v1.6") != "v1.6"
            or ns["POOL_BF16"] not in ("arch", "strict")
            or mm["POOL_SIZE"] != 2 or mm["FALLBACK_WAIT_S"] <= 0):
        return incumbent
    max_age = min(AGE_LIMIT_S, mm["FALLBACK_WAIT_S"])
    request = ns["_hw_signature"](incoming)
    if (request[0] != "CUDA" or request[2] != "bf16"
            or not re.fullmatch(r"sm_[1-9][0-9]{1,2}", request[6])
            or request[4] == "unknown" or request[5] == "unknown"
            or type(request[8]) is not bool or ns["_waited_s"](incoming) >= max_age):
        return incumbent

    def eligible(pool, precision):
        if (len(pool["clients"]) != 1 or pool.get("power") or pool.get("rescue")
                or pool.get("overflow") or pool.get("status") != "forming"
                or pool.get("round") != ns["round_state"]["current_round"]):
            return False
        member = pool["clients"][0]
        sig = pool["hardware_sig"]
        if len(sig) != 9 or sig != ns["_hw_signature"](member):
            return False
        # Only compare peers with known, matching capability, compile mode,
        # architecture, engram and explicit optimizer preference.
        if (sig[2] != precision or sig[6] != request[6] or sig[4] != request[4]
                or sig[7:] != request[7:] or sig[3] != request[3]
                or sig[3] not in ("adamw8bit", "adamw_fp32")
                or sig[5] == "unknown" or type(sig[8]) is not bool
                or (ns["POOL_BF16"] == "strict" and sig[5] != request[5])):
            return False
        for client in (incoming, member):
            hw = ns["client_hardware"][client]
            if any(type(hw.get(k)) is not bool
                   for k in ("engram", "optim_can_fp32", "optim_can_8bit")):
                return False
        return (0 <= now - pool["created_at"] < max_age
                and ns["_waited_s"](member) < max_age)

    if not eligible(old, "fp32"):
        return incumbent
    old_precision, old_opt = project(ns, old, incoming)
    if old_precision != "fp32":
        return incumbent
    prefix = key(incumbent)[:3]  # fallback, CC compatibility, optimizer preference
    alternatives = []
    for item in candidates:
        pool, used_fallback = item
        if used_fallback or key(item)[:3] != prefix or not eligible(pool, "bf16"):
            continue
        if pool["created_at"] > old["created_at"]:
            continue
        if project(ns, pool, incoming) == ("bf16", old_opt):
            alternatives.append(item)
    best = min(alternatives, key=key, default=incumbent)
    if best is incumbent or any(ns["_starved_peer_waiting"](p) for p in (old, best[0])):
        return incumbent
    return best


def device(symbol):
    # Synthetic declarations, not assertions about which precision a card needs.
    data = dict(backend="CUDA", bs=2, autocast="bf16", optim="adamw8bit",
                optim_can_fp32=True, optim_can_8bit=True, gpu="RTX 4090",
                compute_cap="sm_89", engram=True, compiled=False)
    data.update({
        "B": {}, "F": {"autocast": "fp32"},
        "G": {"gpu": "RTX 3090", "compute_cap": "sm_86"},
        "A": {"gpu": "RTX 4080"},
        "U": {"compute_cap": ""}, "L": {"compiled": None},
        "D": {"optim_can_8bit": None}, "X": {"compute_cap": "unknown"},
        "E": {"engram": False}, "C": {"compiled": True},
        "O": {"optim": "adamw_fp32", "optim_can_8bit": False},
        "R": {"backend": "ROCM", "compute_cap": "gfx1100", "gpu": "Radeon"},
    }[symbol])
    return data


def replay(trace, change=False, times=None, mode="arch", actors=None, fallback=90,
           model_version="v1.6"):
    """Run the real candidate scan and activation stubs on one short trace."""
    ns = SafeMatchmakingFallbackTests()._make_mm_ns(pool_bf16=mode, fallback_wait_s=fallback)
    # The test helper attaches a new NullHandler on each call.
    ns["log"].removeHandler(ns["log"].handlers[-1])
    ns["MODEL_VERSION"] = model_version
    now = CLOCK_START
    ns["time"] = SimpleNamespace(time=lambda: now)
    counter = itertools.count()
    ns["secrets"] = SimpleNamespace(token_hex=lambda _: f"{next(counter):06x}")
    changes = []
    arrived, waits = {}, []
    times = list(range(len(trace))) if times is None else times
    actors = list(range(len(trace))) if actors is None else actors

    # Scope this adapter to the unit harness namespace. All admission checks
    # and final activation stay inside the original _matchmake function.
    def compare(*args, **kwargs):
        winner = min(*args, **kwargs)
        key = kwargs.get("key")
        if getattr(key, "__name__", "") != "_priority":
            return winner
        alternate = proposed_winner(ns, incoming, now, args[0], key, winner)
        if alternate is not winner:
            changes.append((winner[0]["clients"][0], alternate[0]["clients"][0]))
        return alternate if change else winner

    if change:
        ns["min"] = compare
    for i, (symbol, tick, actor) in enumerate(zip(trace, times, actors, strict=True)):
        now = CLOCK_START + tick
        incoming = f"member{i}"
        arrived[incoming] = tick
        ns["client_hardware"][incoming] = dict(device(symbol), client_ip=f"actor{actor}")
        pool = ns["_matchmake"](incoming)
        if pool["status"] == "training":
            waits.extend(tick - arrived[c] for c in pool["clients"])

    groups = [(p["target_autocast"], p["target_optimizer"], tuple(p["clients"]))
              for p in ns["_activated"]]
    waiting = sorted(c for p in ns["pools"].values() if p["status"] == "forming"
                     for c in p["clients"])
    assert len(waiting) + len(waits) == len(trace)
    return groups, waiting, changes, waits


def verify():
    old, waiting, _, _ = replay("BFB")
    new, displaced, changes, _ = replay("BFB", True)
    assert old == [("fp32", "adamw8bit", ("member1", "member2"))]
    assert new == [("bf16", "adamw8bit", ("member0", "member2"))]
    assert waiting == ["member0"] and displaced == ["member1"] and len(changes) == 1
    assert replay("BFB", True, times=[0, 1, 29])[2]
    assert replay("BFB", True, times=[0, 1, 30])[0] == old
    assert replay("BFB", True, times=[0, 1, 10], fallback=10)[0] == old
    assert replay("BFB", True, mode="strict")[0] == new
    assert replay("AFB", True)[0] == new
    assert replay("AFB", True, mode="strict")[0] == old
    assert replay("BG", True)[0] == []
    assert replay("BG", True, times=[0, 90])[0][0][:2] == ("fp32", "adamw8bit")
    assert replay("BO", True, times=[0, 90])[0][0][:2] == ("bf16", "adamw_fp32")
    assert replay("BR", True, times=[0, 120])[0] == []
    assert replay("BE", True, times=[0, 120])[0] == []
    assert replay("BB", True, times=[0, 120], actors=[1, 1])[0] == []
    for trace in ("BB", "FB", "BF", "FF", "BFL", "BFC", "BFU", "BFO",
                  "BFF", "GFB", "LFB", "BFD", "DFB", "BFX"):
        assert replay(trace) == replay(trace, True), trace
    for opts in (dict(mode="off"), dict(mode="on"), dict(fallback=0),
                 dict(model_version="v1.7"), dict(actors=[1, 2, 1])):
        assert replay("BFB", **opts) == replay("BFB", True, **opts)
    assert replay("BFBF", True)[1] == []
    print("Guard checks passed. BFB selects FP32 today and BF16 in the proposed tie.")


def summarize():
    # Each symbol is a different person. No retries, departures or task completions.
    traces = ["".join(chars) for chars in itertools.product("BFG", repeat=6)]
    totals = []
    starts = []
    for change in (False, True):
        results = [replay(trace, change) for trace in traces]
        starts.append([len(r[0]) for r in results])
        pools = [pool for groups, *_ in results for pool in groups]
        queued = Counter(trace[int(w.removeprefix("member"))]
                         for trace, r in zip(traces, results) for w in r[1])
        assert queued == ({"B": 283, "F": 202, "G": 283} if change
                          else {"B": 339, "F": 197, "G": 298})
        row = (len(results), len(pools), sum(p[0] == "bf16" for p in pools),
               sum(len(r[1]) for r in results), sum(len(r[2]) for r in results))
        totals.append(row)
        print("proposed" if change else "current", "traces, starts, BF16 starts, waiting, swaps", row)
        print("  still waiting by declaration", dict(sorted(queued.items())))
    assert totals == [(729, 1770, 848, 834, 0), (729, 1803, 910, 768, 98)]
    differences = [b - a for a, b in zip(*starts)]
    assert Counter(differences) == {-1: 3, 0: 690, 1: 36}
    print("Change in starts per trace", dict(sorted(Counter(differences).items())))
    print("Fewer starts", [trace for trace, delta in zip(traces, differences) if delta < 0])
    print("These deterministic counts describe only the fixtures.")
    return totals


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Run without -O so that the checks execute.")
    verify()
    summarize()
