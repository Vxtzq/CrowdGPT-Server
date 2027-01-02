"""Regression tests for per-pool snapshot pinning, HF staleness window, and safe matchmaking fallback."""

import ast
import gc
import logging
import secrets
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, Optional

from crowdgpt_server import pool_policy as POOL_POLICY
from server_source import SERVER_PY as SERVER
SOURCE = SERVER.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE)


def _load(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            node.decorator_list = []
            body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER), "exec"), ns)
    return ns


class _FakeTensor:
    def __init__(self, tag):
        self.tag = tag

    def to(self, dtype=None):
        return _FakeTensor((self.tag, dtype))


class SnapshotRingBufferTests(unittest.TestCase):
    def _make_ns(self, ring_max=3, mem_gb=16.0):
        log = logging.getLogger("test_snap")
        log.addHandler(logging.NullHandler())
        mem = {"gb": mem_gb}
        ns = {
            "Optional": Optional, "Dict": Dict, "gc": gc, "log": log,
            "shard_lock": threading.Lock(),
            "torch": SimpleNamespace(bfloat16="bf16"),
            "global_weights": _FakeTensor("w0"),
            "global_engram_weights": _FakeTensor("e0"),
            "global_step": 100,
            "_WEIGHT_SNAPSHOT": {"model": None, "engram": None, "step": None},
            "_WEIGHT_SNAPSHOTS": {},
            "SNAPSHOT_RING_MAX": ring_max,
            "_avail_mem_gb": lambda: mem["gb"],
            "_mem": mem,
        }
        return _load(("_publish_weight_snapshot", "_weight_snapshot_for"), ns)

    def test_pinned_pool_snapshot_survives_online_step_advances(self):
        ns = self._make_ns(ring_max=3)
        self.assertTrue(ns["_publish_weight_snapshot"]())
        ns["global_weights"] = _FakeTensor("w1")
        ns["global_step"] = 101
        self.assertTrue(ns["_publish_weight_snapshot"]())
        ns["global_weights"] = _FakeTensor("w2")
        ns["global_step"] = 102
        self.assertTrue(ns["_publish_weight_snapshot"]())

        # Peer B downloading for a pool activated at step 100 still gets step 100!
        s100 = ns["_weight_snapshot_for"]("bf16", target_step=100)
        self.assertEqual(s100["step"], 100)
        self.assertEqual(s100["model"].tag[0], "w0")

        # Advancing to step 103 evicts step 100 and falls back to latest (103)
        ns["global_weights"] = _FakeTensor("w3")
        ns["global_step"] = 103
        self.assertTrue(ns["_publish_weight_snapshot"]())
        self.assertNotIn(100, ns["_WEIGHT_SNAPSHOTS"])
        self.assertEqual(sorted(ns["_WEIGHT_SNAPSHOTS"].keys()), [101, 102, 103])
        fallback = ns["_weight_snapshot_for"]("bf16", target_step=100)
        self.assertEqual(fallback["step"], 103)

    def test_no_snapshot_is_built_while_an_aggregation_runs(self):
        ns = self._make_ns(ring_max=1)
        ns["_apply_lock"] = threading.Lock()
        self.assertTrue(ns["_apply_lock"].acquire())     # an online batch is being applied
        self.assertIsNone(ns["_weight_snapshot_for"]("bf16"))
        self.assertEqual(ns["_WEIGHT_SNAPSHOTS"], {})
        self.assertIsNone(ns["_WEIGHT_SNAPSHOT"]["step"])
        ns["_apply_lock"].release()
        snap = ns["_weight_snapshot_for"]("bf16")
        self.assertEqual(snap["step"], 100)
        self.assertTrue(ns["_apply_lock"].acquire(blocking=False), "the lock must be released after the copy")
        ns["_apply_lock"].release()

    def test_reset_clears_stale_higher_step_snapshots(self):
        ns = self._make_ns(ring_max=3)
        ns["_publish_weight_snapshot"]()
        ns["global_step"] = 101
        ns["_publish_weight_snapshot"]()
        ns["global_step"] = 0
        ns["global_weights"] = _FakeTensor("w_reset")
        ns["_publish_weight_snapshot"]()
        self.assertEqual(list(ns["_WEIGHT_SNAPSHOTS"].keys()), [0])
        self.assertEqual(ns["_weight_snapshot_for"]("bf16", target_step=0)["model"].tag[0], "w_reset")

    def test_low_ram_evicts_old_snapshots_before_failing(self):
        ns = self._make_ns(ring_max=3, mem_gb=16.0)
        ns["_publish_weight_snapshot"]()
        ns["global_step"] = 101
        # Simulate tight RAM until old snapshot is evicted
        calls = {"n": 0}

        def avail():
            calls["n"] += 1
            return 1.5 if ns["_WEIGHT_SNAPSHOTS"] else 4.0

        ns["_avail_mem_gb"] = avail
        self.assertTrue(ns["_publish_weight_snapshot"]())
        self.assertEqual(list(ns["_WEIGHT_SNAPSHOTS"].keys()), [101])


class TaskPayloadAndHfStalenessTests(unittest.TestCase):
    def test_build_task_payload_has_no_duplicate_createdAt_key(self):
        fn = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "_build_task_payload")
        for node in ast.walk(fn):
            if isinstance(node, ast.Dict):
                keys = [k.value for k in node.keys if isinstance(k, ast.Constant) and isinstance(k.value, str)]
                self.assertEqual(keys.count("createdAt"), min(1, keys.count("createdAt")),
                                 f"Duplicate createdAt key in dict: {keys}")

    def test_hf_stale_steps_window(self):
        ns = {
            "Optional": Optional,
            "HF_ENABLED": True,
            "HF_REPO_ID": "org/model",
            "current_hf_revision": "abcdef123456",
            "hf_revision_global_step": 100,
            "global_step": 103,
            "HF_STALE_STEPS": 0,
            "hf_info_lock": threading.Lock(),
            "hf_files_info": {
                "model_bf16.safetensors": {"size": 100, "sha256": "a" * 64},
                "engram_bf16.safetensors": {"size": 50, "sha256": "b" * 64},
            },
            "_hf_resolve_url": lambda rev, fn: f"https://hf/{rev}/{fn}",
            "_HF_REVISIONS": [], "_WEIGHT_SNAPSHOTS": {},
        }
        _load(("_hf_metadata_from_entry", "_build_hf_weights_metadata"), ns)
        # Default HF_STALE_STEPS=0 requires exact step match
        self.assertIsNone(ns["_build_hf_weights_metadata"]("bf16"))
        self.assertIsNotNone(ns["_build_hf_weights_metadata"]("bf16", target_step=100))

        # With bounded staleness window of 5 steps, lag=3 succeeds and reports step=100
        ns["HF_STALE_STEPS"] = 5
        meta = ns["_build_hf_weights_metadata"]("bf16")
        self.assertIsNotNone(meta)
        self.assertEqual(meta["step"], 100)

        # Lag beyond window still returns None
        ns["global_step"] = 106
        self.assertIsNone(ns["_build_hf_weights_metadata"]("bf16"))


class SafeMatchmakingFallbackTests(unittest.TestCase):
    def _make_mm_ns(self, pool_bf16="arch", fallback_wait_s=90):
        log = logging.getLogger("test_mm")
        log.addHandler(logging.NullHandler())
        activated = []
        ns = {
            "Optional": Optional, "Dict": Dict, "time": time, "secrets": secrets, "log": log,
            "POOL_BF16": pool_bf16,
            "POOL_POLICY": POOL_POLICY,
            "ORCH": None,
            "pool_lock": threading.Lock(),
            "pools": {},
            "client_pool_map": {},
            "client_hardware": {},
            "round_state": {"current_round": 1},
            "db": {"tasks": {}},
            "_WAITERS": {},
            "MATCHMAKING": {
                "POOL_SIZE": 2,
                "POOL_OVERFLOW_MAX": 0,
                "STARVED_ADMIT_S": 600,
                "FORMING_TIMEOUT_S": 1800,
                "FALLBACK_WAIT_S": fallback_wait_s,
            },
            "POWER": {"JOIN_ANY_POOL": False},
            "_persist_pool_created": lambda p: None,
            "_persist_pool_join": lambda p, c: None,
            "_persist_pool_removed": lambda pid: None,
            "_starved_peer_waiting": lambda p: False,
            "_activated": activated,
        }
        _load((
            "_gpu_arch_class", "_gpu_card_class", "_compute_cap_for",
            "_pool_ccs", "_pool_archs", "_pool_cards",
            "_client_opt_caps", "_norm_opt", "_pool_target_optimizer",
            "_hw_signature", "_pools_compatible", "_autocast_rank",
            "_pool_target_autocast", "_pool_target_deltanet_kernel", "_v17_match_cost",
            "_mark_waiting", "_clear_waiting", "_waited_s",
            "_matchmake",
        ), ns)

        def same_actor(pool, ck):
            my_ip = (ns["client_hardware"].get(ck) or {}).get("client_ip")
            for c in pool["clients"]:
                if c == ck:
                    return True
                if my_ip and (ns["client_hardware"].get(c) or {}).get("client_ip") == my_ip:
                    return True
            return False

        def activate(pool):
            pool["status"] = "training"
            pool["target_autocast"] = ns["_pool_target_autocast"](pool)
            pool["target_optimizer"] = ns["_pool_target_optimizer"](pool)
            pool["task_id"] = f"t_{pool['pool_id']}"
            ns["db"]["tasks"][pool["task_id"]] = {"round": 1}
            activated.append(pool)

        ns["_pool_contains_same_actor"] = same_actor
        ns["_activate_pool"] = activate
        return ns

    def test_cross_gen_bf16_waits_then_falls_back_to_fp32(self):
        ns = self._make_mm_ns(pool_bf16="arch", fallback_wait_s=90)
        ns["client_hardware"]["user:a"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "optim_can_fp32": True, "optim_can_8bit": True,
            "gpu": "RTX 4090", "compute_cap": "sm_89", "engram": True, "client_ip": "1.1.1.1",
        }
        ns["client_hardware"]["user:b"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "optim_can_fp32": True, "optim_can_8bit": True,
            "gpu": "RTX 3090", "compute_cap": "sm_86", "engram": True, "client_ip": "2.2.2.2",
        }
        # Immediately: strict matching keeps 4090 and 3090 separate
        pa = ns["_matchmake"]("user:a")
        pb = ns["_matchmake"]("user:b")
        self.assertNotEqual(pa["pool_id"], pb["pool_id"])
        self.assertEqual(pa["status"], "forming")
        self.assertEqual(pb["status"], "forming")

        # After waiting > 90s: 3090 joins 4090 via safe fallback and pool activates in fp32
        pa["created_at"] = time.time() - 120
        ns["_WAITERS"]["user:b"]["since"] = time.time() - 120
        joined = ns["_matchmake"]("user:b")
        self.assertEqual(joined["pool_id"], pa["pool_id"])
        self.assertEqual(joined["status"], "training")
        self.assertEqual(joined["target_autocast"], "fp32")
        self.assertEqual(joined["target_optimizer"], "adamw8bit")

    def test_adamw8bit_and_fp32_fall_back_to_adamw_fp32(self):
        ns = self._make_mm_ns(pool_bf16="arch", fallback_wait_s=60)
        ns["client_hardware"]["user:a"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "optim_can_fp32": True, "optim_can_8bit": True,
            "gpu": "RTX 4090", "compute_cap": "sm_89", "engram": True, "client_ip": "1.1.1.1",
        }
        ns["client_hardware"]["user:b"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw_fp32",
            "optim_can_fp32": True, "optim_can_8bit": False,
            "gpu": "RTX 4090", "compute_cap": "sm_89", "engram": True, "client_ip": "2.2.2.2",
        }
        pa = ns["_matchmake"]("user:a")
        pa["created_at"] = time.time() - 100
        joined = ns["_matchmake"]("user:b")
        self.assertEqual(joined["pool_id"], pa["pool_id"])
        self.assertEqual(joined["status"], "training")
        self.assertEqual(joined["target_optimizer"], "adamw_fp32")
        self.assertEqual(joined["target_autocast"], "bf16")

    def test_same_actor_guard_still_blocks_under_fallback(self):
        ns = self._make_mm_ns(pool_bf16="arch", fallback_wait_s=10)
        ns["client_hardware"]["user:a:gpu0"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "optim_can_fp32": True, "optim_can_8bit": True,
            "gpu": "RTX 4090", "compute_cap": "sm_89", "engram": True, "client_ip": "9.9.9.9",
        }
        ns["client_hardware"]["user:a:gpu1"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "optim_can_fp32": True, "optim_can_8bit": True,
            "gpu": "RTX 3090", "compute_cap": "sm_86", "engram": True, "client_ip": "9.9.9.9",
        }
        p0 = ns["_matchmake"]("user:a:gpu0")
        p0["created_at"] = time.time() - 600
        p1 = ns["_matchmake"]("user:a:gpu1")
        self.assertNotEqual(p0["pool_id"], p1["pool_id"])
        self.assertEqual(p0["status"], "forming")
        self.assertEqual(p1["status"], "forming")

    def test_strict_match_beats_older_fallback_and_fifo_breaks_ties(self):
        ns = self._make_mm_ns(pool_bf16="arch", fallback_wait_s=30)
        base = {"backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
                "optim_can_fp32": True, "optim_can_8bit": True, "engram": True}
        ns["client_hardware"]["user:old3090"] = {**base, "gpu": "RTX 3090", "compute_cap": "sm_86", "client_ip": "1.0.0.1"}
        ns["client_hardware"]["user:old4090"] = {**base, "gpu": "RTX 4090", "compute_cap": "sm_89", "client_ip": "1.0.0.2"}
        ns["client_hardware"]["user:new4090"] = {**base, "gpu": "RTX 4090", "compute_cap": "sm_89", "client_ip": "1.0.0.3"}
        ns["client_hardware"]["user:joiner"]  = {**base, "gpu": "RTX 4090", "compute_cap": "sm_89", "client_ip": "1.0.0.4"}

        # Create three forming pools directly (e.g., two 4090 solo pools waiting alongside an older 3090)
        now = time.time()
        p_3090 = {
            "pool_id": "p_3090", "clients": ["user:old3090"],
            "hardware_sig": ns["_hw_signature"]("user:old3090"),
            "status": "forming", "created_at": now - 500, "last_activity": now,
            "round": 1, "deltas": {},
        }
        p_old4090 = {
            "pool_id": "p_old4090", "clients": ["user:old4090"],
            "hardware_sig": ns["_hw_signature"]("user:old4090"),
            "status": "forming", "created_at": now - 200, "last_activity": now,
            "round": 1, "deltas": {},
        }
        p_new4090 = {
            "pool_id": "p_new4090", "clients": ["user:new4090"],
            "hardware_sig": ns["_hw_signature"]("user:new4090"),
            "status": "forming", "created_at": now - 10, "last_activity": now,
            "round": 1, "deltas": {},
        }
        for p in (p_3090, p_old4090, p_new4090):
            ns["pools"][p["pool_id"]] = p
            ns["client_pool_map"][p["clients"][0]] = p["pool_id"]
        # Joiner (4090) must prefer strict 4090 match over older 3090 fallback,
        # and among the two 4090 pools pick the older one (FIFO)!
        joined = ns["_matchmake"]("user:joiner")
        self.assertEqual(joined["pool_id"], p_old4090["pool_id"])
        self.assertEqual(joined["target_autocast"], "bf16")

    def _rocm_join(self, peers, version="v1.7", wait=0, left=7200, waited=0, fallback=90,
                   grace=0, joiner=None, capture=None):
        ns = self._make_mm_ns(fallback_wait_s=fallback)
        ns.update(MODEL_VERSION=version, ROUND_END_MARGIN_S=300, ROUND_END_MIN_TRAIN_S=600,
                  _round_time_left_s=lambda: left)
        ns["MATCHMAKING"]["V17_FAST_WAIT_S"] = wait
        ns["MATCHMAKING"]["V17_PEER_GRACE_S"] = grace
        if capture is not None:
            capture.update(ns)
        ns["_WAITERS"]["me"] = {"since": time.time() - waited}
        base = dict(backend="ROCM", gpu="AMD Radeon AI PRO R9700", compute_cap="gfx_unknown",
                    autocast="bf16", bs=2, engram=True, optim="adamw8bit", optim_can_fp32=True,
                    optim_can_8bit=True, compiled=False, deltanet_kernel="fla")
        ns["client_hardware"]["me"] = {**base, **(joiner or {})}
        for key, age, hw in peers:
            ns["client_hardware"][key] = {**base, **hw}
            ns["pools"][key] = dict(pool_id=key, clients=[key], status="forming", round=1, deltas={},
                                    hardware_sig=ns["_hw_signature"](key), created_at=time.time()-age)
            ns["client_pool_map"][key] = key
        joined = ns["_matchmake"]("me")
        if joined["status"] == "forming":
            return "waiting", None
        return joined["pool_id"], ns["_pool_target_deltanet_kernel"](joined)

    def test_cuda_prefers_a_legal_fla_pair_and_never_relaxes_other_rules(self):
        ns = self._make_mm_ns()
        ns.update(MODEL_VERSION="v1.7", ROUND_END_MARGIN_S=300, ROUND_END_MIN_TRAIN_S=600,
                  _round_time_left_s=lambda: 7200)
        ns["MATCHMAKING"].update(V17_FAST_WAIT_S=180, V17_PEER_GRACE_S=90)
        base = dict(backend="CUDA", gpu="RTX 5080", compute_cap="sm_120", autocast="bf16",
                    bs=2, engram=True, optim="adamw8bit", optim_can_fp32=True, optim_can_8bit=True,
                    compiled=True, deltanet_kernel="fla", client_ip="192.0.2.1")
        ns["client_hardware"]["me"] = base
        for key, extra in (("slow", dict(deltanet_kernel="torch")), ("own", dict(client_ip="192.0.2.1")),
                           ("other", dict(backend="ROCM")), ("rs", dict(engine="crowdgpt-rs/1")),
                           ("missing", dict(engram=False)), ("mixed", dict(gpu="RTX 4080", compute_cap="sm_89"))):
            ns["client_hardware"][key] = {**base, "client_ip": "192.0.2.2", **extra}
            ns["pools"][key] = dict(pool_id=key, clients=[key], status="forming", round=1,
                                    hardware_sig=ns["_hw_signature"](key), created_at=time.time()-220)
        self.assertEqual(ns["_matchmake"]("me")["status"], "forming")
        ns["client_hardware"]["legal"] = {**base, "client_ip": "192.0.2.3"}
        ns["pools"]["legal"] = dict(pool_id="legal", clients=["legal"], status="forming", round=1,
                                     hardware_sig=ns["_hw_signature"]("legal"), created_at=time.time())
        pool = ns["_matchmake"]("me")
        self.assertEqual(set(pool["clients"]), {"me", "legal"})
        self.assertEqual(pool["target_autocast"], "bf16")
        self.assertEqual(ns["_pool_target_deltanet_kernel"](pool), "fla")

    def test_fla_window_applies_from_either_poll_direction_and_expires(self):
        slow = dict(deltanet_kernel="torch")
        for elapsed in (0, 60, 89, 90, 150):
            with self.subTest(elapsed=elapsed):
                want = ("waiting", None) if elapsed < 90 else ("other", "torch")
                self.assertEqual(self._rocm_join([("other", 210, slow)], wait=180, grace=90, waited=elapsed), want)
                self.assertEqual(self._rocm_join([("other", elapsed, {})], wait=180, grace=90,
                                                waited=210, joiner=slow), want)

    def test_preserving_fla_cannot_push_fresh_bf16_torch_peers_straight_to_fp32(self):
        peer = ("other", 210, dict(compute_cap="other", deltanet_kernel="torch"))
        me = dict(deltanet_kernel="torch")
        self.assertEqual(self._rocm_join([peer], wait=180, grace=90, joiner=me), ("waiting", None))
        self.assertEqual(self._rocm_join([peer], wait=180, grace=90, joiner=me, waited=91), ("other", "torch"))

    def test_real_polls_keep_the_original_clock_and_match_the_next_fla_peer(self):
        ns = {}
        self.assertEqual(self._rocm_join([("slow", 250, dict(deltanet_kernel="torch"))],
                                         wait=180, grace=90, capture=ns), ("waiting", None))
        self.assertEqual(ns["_matchmake"]("slow")["status"], "forming")
        self.assertEqual(ns["_matchmake"]("me")["status"], "forming")
        ns["client_hardware"]["fresh"] = ns["client_hardware"]["me"].copy()
        pair = ns["_matchmake"]("fresh")
        self.assertEqual(set(pair["clients"]), {"me", "fresh"})
        self.assertEqual(ns["_pool_target_deltanet_kernel"](pair), "fla")
        self.assertEqual(ns["pools"]["slow"]["clients"], ["slow"])

    def test_no_extra_hold_when_urgent_disabled_or_not_fla(self):
        for kwargs in (dict(left=950), dict(wait=0), dict(grace=0), dict(wait=45, waited=46),
                       dict(joiner=dict(autocast="fp32")), dict(joiner=dict(deltanet_kernel="torch")),
                       dict(waited=605)):
            with self.subTest(**kwargs):
                settings = dict(wait=180, grace=90)
                settings.update(kwargs)
                self.assertEqual(self._rocm_join([("other", 210, dict(deltanet_kernel="torch"))],
                                                 **settings), ("other", "torch"))
        self.assertEqual(self._rocm_join([("old", 610, dict(deltanet_kernel="torch"))],
                                         wait=180, grace=90), ("old", "torch"))
        self.assertEqual(self._rocm_join([("other", 210, dict(deltanet_kernel="torch"))],
                                         wait=180, grace=90, version="v1.6"), ("other", None))

    def test_starved_fallback_yields_to_an_eligible_fla_pair_only_once(self):
        ns = {}
        peers = [("old", 650, dict(deltanet_kernel="torch")), ("fast", 120, dict(compiled=True))]
        self.assertEqual(self._rocm_join(peers, wait=180, grace=90, capture=ns), ("fast", "fla"))
        self.assertTrue(ns["pools"]["old"]["fla_yielded"])
        ns["client_hardware"]["next"] = ns["client_hardware"]["me"].copy()
        ns["client_hardware"]["another"] = ns["client_hardware"]["fast"].copy()
        ns["pools"]["another"] = dict(pool_id="another", clients=["another"], status="forming",
                                      hardware_sig=ns["_hw_signature"]("another"), created_at=time.time()-110)
        self.assertEqual(ns["_matchmake"]("next")["pool_id"], "old")
        self.assertEqual(self._rocm_join(peers, wait=180, grace=90, left=920), ("old", "torch"))
        self.assertEqual(self._rocm_join(peers, wait=180, grace=0), ("old", "torch"))
        self.assertEqual(self._rocm_join([peers[0], ("fresh", 1, dict(compiled=True))],
                                         wait=180, grace=90), ("old", "torch"))

    def test_fla_preserved_across_eligible_fallbacks(self):
        slow = ("torch", 160, dict(deltanet_kernel="torch"))
        fast = ("fla", 120, dict(compiled=True))
        self.assertEqual(self._rocm_join([slow, fast]), ("fla", "fla"))
        self.assertEqual(self._rocm_join([slow]), ("torch", "torch"))
        self.assertEqual(self._rocm_join([slow, fast], "v1.6"), ("torch", None))

    def test_kernel_preference_respects_precision_age_and_strict_matches(self):
        slow = ("torch", 160, dict(deltanet_kernel="torch"))
        fast = ("fla", 120, dict(compiled=True))
        other = ("other", 170, dict(compiled=True, compute_cap="other"))
        self.assertEqual(self._rocm_join([other, fast]), ("fla", "fla"))
        self.assertEqual(self._rocm_join([other]), ("other", "torch"))
        self.assertEqual(self._rocm_join([slow, ("fresh", 1, dict(compiled=True))]), ("torch", "torch"))
        urgent = ("old", 650, dict(deltanet_kernel="torch"))
        self.assertEqual(self._rocm_join([urgent, fast]), ("old", "torch"))
        self.assertEqual(self._rocm_join([urgent, ("strict", 1, {})]), ("strict", "fla"))

    def test_prefer_fast_path_only_until_older_side_reaches_limit(self):
        slow = ("torch", 95, dict(deltanet_kernel="torch"))
        self.assertEqual(self._rocm_join([slow], wait=120), ("waiting", None))
        self.assertEqual(self._rocm_join([slow], wait=120, waited=120), ("torch", "torch"))
        self.assertEqual(self._rocm_join([("old", 120, slow[2])], wait=120), ("old", "torch"))
        self.assertEqual(self._rocm_join([slow], wait=120, left=950), ("torch", "torch"))
        self.assertEqual(self._rocm_join([slow], wait=120, waited=400, fallback=0), ("waiting", None))
        self.assertEqual(self._rocm_join([slow, ("native", 1, {})], wait=120), ("native", "fla"))

    def test_bf16_preferred_over_strict_fp32_without_relaxing_compatibility(self):
        fp32 = ("fp32", 10, dict(autocast="fp32"))
        bf16 = ("bf16", 1, {})
        self.assertEqual(self._rocm_join([fp32, bf16]), ("bf16", "fla"))
        self.assertEqual(self._rocm_join([fp32], wait=120), ("waiting", None))
        self.assertEqual(self._rocm_join([fp32], wait=120, waited=120), ("fp32", "torch"))
        self.assertEqual(self._rocm_join([fp32], wait=0), ("fp32", "torch"))
        self.assertEqual(self._rocm_join([fp32], "v1.6", wait=120), ("fp32", None))
        mixed = ("other", 95, dict(compute_cap="other"))
        self.assertEqual(self._rocm_join([mixed], wait=120), ("waiting", None))
        self.assertEqual(self._rocm_join([mixed], wait=120, waited=121), ("other", "torch"))

    def test_counts_use_assigned_targets_and_skip_forming_pools(self):
        ns = {}
        _load(("_training_targets",), ns)
        rows = [dict(status="training", hardware_sig=("CUDA", 2, "bf16"),
                     target_autocast="fp32", target_deltanet_kernel="torch"),
                dict(status="training", target_autocast="bf16", target_deltanet_kernel="fla"),
                dict(status="training"), dict(status="forming", target_autocast="fp32")]
        self.assertEqual(ns["_training_targets"](rows),
                         {"fp32-torch": 1, "bf16-fla": 1, "unknown": 1})

    def test_cross_backend_and_engram_mismatch_never_fallback(self):
        ns = self._make_mm_ns(pool_bf16="arch", fallback_wait_s=10)
        ok = ns["_pools_compatible"]
        cuda_engram = ("CUDA", 2, "bf16", "adamw8bit", "ada", "4090", "sm_89", True)
        rocm_engram = ("ROCM", 2, "bf16", "adamw_fp32", "rocm", "rocm", "gfx", True)
        cuda_noeng  = ("CUDA", 2, "bf16", "adamw8bit", "ada", "4090", "sm_89", False)
        self.assertFalse(ok(rocm_engram, cuda_engram, allow_fallback=True))
        self.assertFalse(ok(cuda_noeng, cuda_engram, allow_fallback=True))

    @staticmethod
    def _engine_client(ns, key, ip, engine=None):
        hw = {"backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
              "optim_can_fp32": True, "optim_can_8bit": True,
              "gpu": "RTX 4090", "compute_cap": "sm_89", "engram": True, "client_ip": ip}
        if engine is not None:
            hw["engine"] = engine
        ns["client_hardware"][key] = hw

    def test_engine_name_keeps_programs_apart_even_after_fallback(self):
        ns = self._make_mm_ns(pool_bf16="arch", fallback_wait_s=90)
        self._engine_client(ns, "user:py", "1.1.1.1")
        self._engine_client(ns, "user:rs", "2.2.2.2", "crowdgpt-rs/0.1.0")
        p_py = ns["_matchmake"]("user:py")
        p_rs = ns["_matchmake"]("user:rs")
        self.assertNotEqual(p_rs["pool_id"], p_py["pool_id"])
        p_py["created_at"] = time.time() - 120
        ns["_WAITERS"]["user:rs"]["since"] = time.time() - 120
        again = ns["_matchmake"]("user:rs")
        self.assertNotEqual(again["pool_id"], p_py["pool_id"])
        self.assertEqual(p_py["clients"], ["user:py"])

    def test_same_engine_name_pools_whatever_the_version(self):
        ns = self._make_mm_ns(pool_bf16="arch", fallback_wait_s=90)
        self._engine_client(ns, "user:rs1", "1.1.1.1", "crowdgpt-rs/0.1.0")
        self._engine_client(ns, "user:rs2", "2.2.2.2", "crowdgpt-rs/0.2.0")
        first = ns["_matchmake"]("user:rs1")
        second = ns["_matchmake"]("user:rs2")
        self.assertEqual(second["pool_id"], first["pool_id"])
        self.assertEqual(second["status"], "training")

    def test_signature_only_grows_when_a_client_names_its_engine(self):
        for version, base_len in (("v1.6", 9), ("v1.7", 10)):
            with self.subTest(model=version):
                ns = self._make_mm_ns(pool_bf16="arch", fallback_wait_s=90)
                ns["MODEL_VERSION"] = version
                self._engine_client(ns, "user:py", "1.1.1.1")
                self._engine_client(ns, "user:blank", "2.2.2.2", "")
                self._engine_client(ns, "user:rs", "3.3.3.3", "crowdgpt-rs/0.1.0")
                sig_py = ns["_hw_signature"]("user:py")
                self.assertEqual(len(sig_py), base_len)
                self.assertEqual(ns["_hw_signature"]("user:blank"), sig_py)
                sig_rs = ns["_hw_signature"]("user:rs")
                self.assertEqual(len(sig_rs), 11)
                self.assertEqual(sig_rs[:base_len], sig_py)
                self.assertEqual(sig_rs[10], "crowdgpt-rs")
                ok = ns["_pools_compatible"]
                self.assertFalse(ok(sig_rs, sig_py, allow_fallback=True))
                self.assertFalse(ok(sig_py, sig_rs, allow_fallback=True))
                self.assertTrue(ok(sig_rs, sig_rs))

    def test_upload_concurrency_default_raised(self):
        self.assertIn('_env_int("CROWDGPT_MAX_CONCURRENT_UPLOADS", 6)', SOURCE)

    def test_speed_proximity_breaks_ties_among_non_starved_equal_pools(self):
        ns = self._make_mm_ns(pool_bf16="arch", fallback_wait_s=90)
        now = time.time()
        ns["client_hardware"]["slow"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "optim_can_fp32": True, "optim_can_8bit": True, "gpu": "RTX 4060",
            "compute_cap": "sm_89", "engram": True, "client_ip": "1.1.1.1", "tok_s_bf16": 300,
        }
        ns["client_hardware"]["fast1"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "optim_can_fp32": True, "optim_can_8bit": True, "gpu": "RTX 4090",
            "compute_cap": "sm_89", "engram": True, "client_ip": "2.2.2.2", "tok_s_bf16": 3200,
        }
        ns["client_hardware"]["fast2"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "optim_can_fp32": True, "optim_can_8bit": True, "gpu": "RTX 4090",
            "compute_cap": "sm_89", "engram": True, "client_ip": "3.3.3.3", "tok_s_bf16": 3600,
        }
        # Slow pool arrived slightly earlier (40s ago, not starved), fast1 arrived 10s ago.
        ns["pools"]["p_slow"] = {
            "pool_id": "p_slow", "clients": ["slow"], "hardware_sig": ns["_hw_signature"]("slow"),
            "status": "forming", "created_at": now - 40, "last_activity": now,
            "round": 1, "deltas": {},
        }
        ns["pools"]["p_fast"] = {
            "pool_id": "p_fast", "clients": ["fast1"], "hardware_sig": ns["_hw_signature"]("fast1"),
            "status": "forming", "created_at": now - 10, "last_activity": now,
            "round": 1, "deltas": {},
        }
        picked = ns["_matchmake"]("fast2")
        self.assertEqual(picked["pool_id"], "p_fast")

    def test_starved_slow_pool_is_not_bypassed_by_speed_proximity(self):
        ns = self._make_mm_ns(pool_bf16="arch", fallback_wait_s=90)
        now = time.time()
        ns["client_hardware"]["slow"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "optim_can_fp32": True, "optim_can_8bit": True, "gpu": "RTX 4060",
            "compute_cap": "sm_89", "engram": True, "client_ip": "1.1.1.1", "tok_s_bf16": 300,
        }
        ns["client_hardware"]["fast1"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "optim_can_fp32": True, "optim_can_8bit": True, "gpu": "RTX 4090",
            "compute_cap": "sm_89", "engram": True, "client_ip": "2.2.2.2", "tok_s_bf16": 3200,
        }
        ns["client_hardware"]["fast2"] = {
            "backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
            "optim_can_fp32": True, "optim_can_8bit": True, "gpu": "RTX 4090",
            "compute_cap": "sm_89", "engram": True, "client_ip": "3.3.3.3", "tok_s_bf16": 3600,
        }
        # Slow pool has waited past STARVED_ADMIT_S -> must win by FIFO.
        starved_age = ns["MATCHMAKING"]["STARVED_ADMIT_S"] + 60
        ns["pools"]["p_slow"] = {
            "pool_id": "p_slow", "clients": ["slow"], "hardware_sig": ns["_hw_signature"]("slow"),
            "status": "forming", "created_at": now - starved_age, "last_activity": now,
            "round": 1, "deltas": {},
        }
        ns["pools"]["p_fast"] = {
            "pool_id": "p_fast", "clients": ["fast1"], "hardware_sig": ns["_hw_signature"]("fast1"),
            "status": "forming", "created_at": now - 10, "last_activity": now,
            "round": 1, "deltas": {},
        }
        picked = ns["_matchmake"]("fast2")
        self.assertEqual(picked["pool_id"], "p_slow")


if __name__ == "__main__":
    unittest.main()
