"""Tests for unified Crowd-v1.7 pool matchmaking, native targets, speed affinity, and telemetry."""

import ast
import logging
import math
import re
import secrets
import threading
import time
import unittest
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

from crowdgpt_server import pool_policy as POOL_POLICY
from server_source import SERVER_PY as SERVER

SOURCE = SERVER.read_text(encoding="utf-8")
TREE = ast.parse(SOURCE, filename=str(SERVER))


def _load(names, ns):
    body = []
    for node in TREE.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in names:
            cloned = ast.copy_location(node, node)
            cloned.decorator_list = []
            body.append(cloned)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER), "exec"), ns)
    return ns


def _make_ns(unified=True, pool_bf16="arch", model_version="v1.7", fallback_wait_s=90,
             speed_max_ratio=4.0, round_left=7200.0, webgpu_fallback=False,
             unified_engines=None):
    log = logging.getLogger("test_unified_pool")
    log.addHandler(logging.NullHandler())
    activated = []
    if unified_engines is None:
        unified_engines = frozenset({"crowdgpt-v2"}) if model_version == "v1.7" else frozenset()
    ns = {
        "Optional": Optional, "Dict": Dict, "List": List, "Tuple": Tuple,
        "math": math, "re": re, "time": time, "secrets": secrets, "log": log,
        "MODEL_VERSION": model_version,
        "POOL_BF16": pool_bf16,
        "UNIFIED_POOL": unified,
        "UNIFIED_ENGINES": frozenset(unified_engines),
        "_UNIFIED_PYTORCH_BACKENDS": ("CUDA", "ROCM", "MPS", "XPU", "DIRECTML", "CPU"),
        "_UNIFIED_ENGINE_BACKENDS": ("CUDA", "ROCM", "VULKAN", "METAL", "CPU"),
        "WEBGPU_DESKTOP_FALLBACK": webgpu_fallback,
        "POOL_POLICY": POOL_POLICY,
        "ORCH": None,
        "pool_lock": threading.Lock(),
        "pools": {},
        "client_pool_map": {},
        "client_hardware": {},
        "round_state": {"current_round": 1, "round_duration_hours": 3.0},
        "db": {"tasks": {}},
        "_WAITERS": {},
        "ROUND_END_MARGIN_S": 300,
        "ROUND_END_MIN_TRAIN_S": 600,
        "_round_time_left_s": lambda: round_left,
        "CROSS_CHECK": {
            "TARGET_LOCAL_STEPS": 500,
            "TARGET_BATCH_SIZE": 2,
            "TARGET_ACCUM_STEPS": 8,
            "TARGET_AUTOCAST": "any",
            "TARGET_OPTIMIZER": "any",
        },
        "MODEL_CONFIG": {"maxSeqLen": 4096},
        "MODEL_SIZE": 661_049_233,
        "ENG_PARAMS": 683_593 * 512,
        "DATASET_CONFIG": {"repoId": "CrowdGPT/CrowdGPT-v2-600B", "subChunkMB": 10, "tokensPerSample": 4097, "tokenBytes": 2},
        "dataset_info": {"totalChunks": 100},
        "data_position": {"epoch": 0},
        "CLIENT_CODEC": "spk2",
        "CLIENT_SPARSE_FRAC": 0.0625,
        "CLIENT_ENGRAM_CODEC": "bf16",
        "USE_SPK3": True,
        "spk3": SimpleNamespace(TAG="SPK3"),
        "_WEIGHT_SNAPSHOTS": {},
        "_build_hf_weights_metadata": lambda *_a, **_kw: None,
        "_persist_pool_weight_step": lambda _p: None,
        "_pool_deadline": lambda _p, now: now + 4500.0,
        "_ticket_info": lambda *_a: None,
        "MATCHMAKING": {
            "POOL_SIZE": 2,
            "POOL_OVERFLOW_MAX": 0,
            "STARVED_ADMIT_S": 600,
            "FORMING_TIMEOUT_S": 1800,
            "FALLBACK_WAIT_S": fallback_wait_s,
            "V17_FAST_WAIT_S": 180,
            "V17_PEER_GRACE_S": 90,
            "SPEED_MATCH_MAX_RATIO": speed_max_ratio,
            "POOL_COMPLETE_S": 75 * 60,
            "STEP_BUDGET_FRACTION": 0.6,
            "ROUND_BUDGET_FRACTION": 0.75,
            "RESCUE_BUDGET_FRACTION": 0.75,
            "RESCUE_DL_MARGIN_S": 300,
            "RESCUE_ENABLED": True,
            "UNMEASURED_TOK_S": 450.0,
            "UNMEASURED_CPU_TOK_S": 150.0,
        },
        "POWER": {"JOIN_ANY_POOL": False},
        "CROWDGPT_MAX_STALE_STEPS": 64,
        "LEGACY_CLIENT_LR": 1e-4,
        "HF_ENABLED": True,
        "HF_REPO_ID": "CrowdGPT/Crowd-v1.7",
        "global_step": 100,
        "_persist_pool_created": lambda p: None,
        "_persist_pool_join": lambda p, c: None,
        "_persist_pool_removed": lambda pid: None,
        "_starved_peer_waiting": lambda p: False,
        "_activated": activated,
    }
    _load((
        "_parse_unified_engines", "_unified_member_ok", "_pool_unified_ok",
        "_gpu_arch_class", "_gpu_card_class", "_gpu_display_class", "_pool_hardware_breakdown",
        "_force_fp32_arch", "_compute_cap_for", "_pool_ccs", "_pool_archs", "_pool_cards",
        "_client_opt_caps", "_norm_opt", "_pool_target_optimizer",
        "_hw_signature", "_pools_compatible", "_autocast_rank",
        "_pool_target_autocast", "_pool_target_deltanet_kernel", "_v17_match_cost",
        "_training_targets", "_measured_tok_s", "_effective_tok_s", "_throughput_step_cap",
        "_mark_waiting", "_clear_waiting", "_waited_s",
        "_matchmake", "_build_task_payload", "_rescue_seat_fits",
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
        pool["target_deltanet_kernel"] = ns["_pool_target_deltanet_kernel"](pool, pool["target_autocast"])
        pool["task_id"] = f"t_{pool['pool_id']}"
        ns["db"]["tasks"][pool["task_id"]] = {"round": 1}
        activated.append(pool)

    ns["_pool_contains_same_actor"] = same_actor
    ns["_activate_pool"] = activate
    return ns


def _hw(backend="CUDA", gpu="NVIDIA GeForce RTX 4090", cc="sm_89", autocast="bf16",
        optim="adamw8bit", can_8bit=True, dn="fla", compiled=True, ip="1.1.1.1",
        tok_s=None, tok_s_bf16=None, tok_s_fp32=None, engram=True, engine="", recipe=""):
    d = {
        "backend": backend, "bs": 2, "bs_declared": 2, "vram_gb": 24.0,
        "gpu": gpu, "compute_cap": cc, "autocast": autocast, "optim": optim,
        "optim_can_fp32": True, "optim_can_8bit": can_8bit,
        "deltanet_kernel": dn, "compiled": compiled, "engram": engram,
        "client_ip": ip, "engine": engine,
        "tok_s": tok_s, "tok_s_bf16": tok_s_bf16, "tok_s_fp32": tok_s_fp32,
        "supports_target_lr": True, "supports_target_warmup": True,
    }
    if recipe:
        d["train_recipe"] = recipe
    return d


class UnifiedPoolConfigTests(unittest.TestCase):
    def test_server_defaults_unified_pool_on_for_v17_and_off_for_v16(self):
        self.assertIn('os.getenv("CROWDGPT_UNIFIED_POOL")', SOURCE)
        self.assertIn('UNIFIED_POOL = (MODEL_VERSION in ("v1.7", "v1.8"))', SOURCE)
        self.assertIn('CROWDGPT_SPEED_MATCH_MAX_RATIO', SOURCE)
        # Execute the actual top-level env-parsing block from server.py across all combinations
        lines = SOURCE.splitlines()
        i0 = next(i for i, ln in enumerate(lines) if ln.startswith("_unified_raw ="))
        block = "\n".join(lines[i0 : i0 + 7])
        for mv, env_val, expected in (
            ("v1.7", "", True),
            ("v1.8", "", True),
            ("v1.6", "", False),
            ("v1.7", "0", False),
            ("v1.8", "0", False),
            ("v1.7", "false", False),
            ("v1.6", "1", True),
            ("v1.6", "on", True),
        ):
            env_ns = {"MODEL_VERSION": mv, "os": SimpleNamespace(getenv=lambda _k, v=env_val: v)}
            exec(block, env_ns)
            self.assertIs(env_ns["UNIFIED_POOL"], expected, (mv, env_val))

    def test_pool_bf16_off_disables_unified_pool_and_forces_fp32_torch(self):
        ns = _make_ns(unified=True, pool_bf16="off")
        ns["client_hardware"]["a"] = _hw(backend="CUDA", ip="1.0.0.1")
        ns["client_hardware"]["b"] = _hw(backend="ROCM", gpu="AMD Radeon AI PRO R9700", cc="gfx_unknown", ip="1.0.0.2")
        self.assertFalse(ns["_pools_compatible"](ns["_hw_signature"]("a"), ns["_hw_signature"]("b")))
        pool = {"clients": ["a", "b"], "hardware_sig": ns["_hw_signature"]("a")}
        self.assertEqual(ns["_pool_target_autocast"](pool), "fp32")
        self.assertEqual(ns["_pool_target_deltanet_kernel"](pool, "fp32"), "torch")


class UnifiedPoolMatchingTests(unittest.TestCase):
    def test_cross_vendor_cross_gen_cross_prec_cross_opt_pair_immediately_with_native_targets(self):
        ns = _make_ns(unified=True)
        ns["client_hardware"]["u_cuda"] = _hw(
            backend="CUDA", gpu="NVIDIA GeForce RTX 5090", cc="sm_120",
            autocast="bf16", optim="adamw8bit", can_8bit=True, dn="fla", compiled=True,
            tok_s_bf16=12800.0, ip="10.0.0.1",
        )
        ns["client_hardware"]["u_rocm"] = _hw(
            backend="ROCM", gpu="AMD Radeon AI PRO R9700", cc="gfx_unknown",
            autocast="bf16", optim="adamw_fp32", can_8bit=False, dn="torch", compiled=False,
            tok_s_bf16=3700.0, ip="10.0.0.2",
        )
        p1 = ns["_matchmake"]("u_cuda")
        self.assertEqual(p1["status"], "forming")
        p2 = ns["_matchmake"]("u_rocm")
        self.assertEqual(p2["pool_id"], p1["pool_id"])
        self.assertEqual(p2["status"], "training")
        # Neither side is downgraded!
        self.assertEqual(p2["target_autocast"], "any")
        self.assertEqual(p2["target_optimizer"], "any")
        self.assertEqual(p2["target_deltanet_kernel"], "auto")
        self.assertEqual(ns["_v17_match_cost"](p1, "u_rocm"), 0)

    def test_bf16_cuda_and_fp32_mps_pair_with_native_paths(self):
        ns = _make_ns(unified=True)
        ns["client_hardware"]["u_3060"] = _hw(
            backend="CUDA", gpu="NVIDIA GeForce RTX 3060", cc="sm_86",
            autocast="bf16", optim="adamw8bit", dn="fla", tok_s_bf16=2280.0, ip="10.0.1.1",
        )
        ns["client_hardware"]["u_mps"] = _hw(
            backend="MPS", gpu="Apple M1 Max", cc="",
            autocast="fp32", optim="adamw8bit", dn="torch", compiled=False,
            tok_s_fp32=760.0, ip="10.0.1.2",
        )
        p1 = ns["_matchmake"]("u_3060")
        p2 = ns["_matchmake"]("u_mps")
        self.assertEqual(p2["pool_id"], p1["pool_id"])
        self.assertEqual(p2["status"], "training")
        self.assertEqual((p2["target_autocast"], p2["target_optimizer"], p2["target_deltanet_kernel"]),
                         ("any", "any", "auto"))

    def test_hard_boundaries_still_enforced_under_unified_pool(self):
        ns = _make_ns(unified=True, webgpu_fallback=False)
        ns["client_hardware"]["py"] = _hw(backend="CUDA", ip="1.1.1.1")
        ns["client_hardware"]["same_ip"] = _hw(backend="ROCM", gpu="RX 9070 XT", ip="1.1.1.1")
        ns["client_hardware"]["no_engram"] = _hw(backend="CUDA", engram=False, ip="2.2.2.2")
        ns["client_hardware"]["rs"] = _hw(backend="CUDA", engine="crowdgpt-rs/0.2.0", ip="3.3.3.3")
        ns["client_hardware"]["rs_mps"] = _hw(
            backend="MPS", gpu="Apple M1 Max", cc="", autocast="fp32",
            optim="adamw_fp32", can_8bit=False, dn="torch", engine="crowdgpt-rs/0.2.0", ip="3.3.3.4",
        )
        ns["client_hardware"]["burn_vk"] = _hw(
            backend="BURN-VULKAN", gpu="RTX 4090", cc="", autocast="fp32",
            optim="adamw_fp32", can_8bit=False, dn="torch", compiled=False, ip="6.6.6.1",
        )
        ns["client_hardware"]["burn_vk2"] = _hw(
            backend="BURN-VULKAN", gpu="RX 7900 XTX", cc="", autocast="fp32",
            optim="adamw_fp32", can_8bit=False, dn="torch", compiled=False, ip="6.6.6.2",
        )
        ns["client_hardware"]["web_v2"] = _hw(
            backend="WEBGPU", autocast="fp32", optim="adamw_fp32", can_8bit=False,
            dn="torch", compiled=False, recipe="desktop-v2", ip="4.4.4.4",
        )
        ns["client_hardware"]["web_v2_b"] = _hw(
            backend="WEBGPU", autocast="fp32", optim="adamw_fp32", can_8bit=False,
            dn="torch", compiled=False, recipe="desktop-v2", ip="4.4.4.5",
        )
        ns["client_hardware"]["web_old"] = _hw(
            backend="WEBGPU", autocast="fp32", optim="adamw_fp32", can_8bit=False,
            dn="torch", compiled=False, recipe="desktop", ip="5.5.5.5",
        )
        s_py = ns["_hw_signature"]("py")
        s_burn = ns["_hw_signature"]("burn_vk")
        s_rs = ns["_hw_signature"]("rs")
        s_web = ns["_hw_signature"]("web_v2")
        self.assertFalse(ns["_pools_compatible"](ns["_hw_signature"]("no_engram"), s_py, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](s_rs, s_py, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](ns["_hw_signature"]("rs_mps"), s_rs, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](s_burn, s_py, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](s_py, s_burn, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](s_web, s_py, allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](ns["_hw_signature"]("web_old"), s_py, allow_fallback=True))

        # Burn+Burn stays isolated and keeps exact legacy ("fp32", "adamw_fp32", "torch") targets!
        p_b1 = ns["_matchmake"]("burn_vk")
        p_b2 = ns["_matchmake"]("burn_vk2")
        self.assertEqual(p_b2["pool_id"], p_b1["pool_id"])
        self.assertEqual((p_b2["target_autocast"], p_b2["target_optimizer"], p_b2["target_deltanet_kernel"]),
                         ("fp32", "adamw_fp32", "torch"))

        # WebGPU+WebGPU stays isolated and keeps exact legacy ("fp32", "adamw_fp32", "torch") targets!
        p_w1 = ns["_matchmake"]("web_v2")
        p_w2 = ns["_matchmake"]("web_v2_b")
        self.assertEqual(p_w2["pool_id"], p_w1["pool_id"])
        self.assertEqual((p_w2["target_autocast"], p_w2["target_optimizer"], p_w2["target_deltanet_kernel"]),
                         ("fp32", "adamw_fp32", "torch"))

        # crowdgpt-rs+crowdgpt-rs stays isolated and keeps exact legacy targets!
        ns["client_hardware"]["rs2"] = _hw(backend="CUDA", engine="crowdgpt-rs/0.2.0", ip="3.3.3.5")
        p_r1 = ns["_matchmake"]("rs")
        p_r2 = ns["_matchmake"]("rs2")
        self.assertEqual(p_r2["pool_id"], p_r1["pool_id"])
        self.assertEqual((p_r2["target_autocast"], p_r2["target_optimizer"], p_r2["target_deltanet_kernel"]),
                         ("bf16", "adamw8bit", "fla"))

        # Same-actor guard still blocks cross-backend pairing from one IP
        p_py = ns["_matchmake"]("py")
        p_same = ns["_matchmake"]("same_ip")
        self.assertNotEqual(p_py["pool_id"], p_same["pool_id"])

    def test_webgpu_desktop_fallback_never_gets_unified_targets_or_mixes_with_bf16_peers(self):
        # 1. WebGPU joining a desktop fp32 pool keeps strict ("fp32", "adamw_fp32", "torch") targets
        ns = _make_ns(unified=True, webgpu_fallback=True, fallback_wait_s=60)
        now = time.time()
        ns["client_hardware"]["mps"] = _hw(
            backend="MPS", gpu="Apple M1 Max", cc="", autocast="fp32",
            optim="adamw8bit", can_8bit=True, dn="torch", compiled=False, ip="10.1.0.1",
        )
        ns["client_hardware"]["web"] = _hw(
            backend="WEBGPU", autocast="fp32", optim="adamw_fp32", can_8bit=False,
            dn="torch", compiled=False, recipe="desktop-v2", ip="10.1.0.2",
        )
        p_mps = ns["_matchmake"]("mps")
        p_mps["created_at"] = now - 120
        joined = ns["_matchmake"]("web")
        self.assertEqual(joined["pool_id"], p_mps["pool_id"])
        self.assertEqual((joined["target_autocast"], joined["target_optimizer"], joined["target_deltanet_kernel"]),
                         ("fp32", "adamw_fp32", "torch"))

        # 2. With POOL_SIZE=3, a BF16 GPU cannot join a CPU+WebGPU pool, nor can WebGPU join CPU+BF16
        ns3 = _make_ns(unified=True, webgpu_fallback=True, fallback_wait_s=10)
        ns3["MATCHMAKING"]["POOL_SIZE"] = 3
        ns3["client_hardware"]["cpu"] = _hw(
            backend="CPU", gpu="", cc="", autocast="fp32", optim="adamw_fp32", can_8bit=False,
            dn="torch", compiled=False, tok_s_fp32=150.0, ip="10.2.0.1",
        )
        ns3["client_hardware"]["web"] = _hw(
            backend="WEBGPU", autocast="fp32", optim="adamw_fp32", can_8bit=False,
            dn="torch", compiled=False, recipe="desktop-v2", tok_s_fp32=150.0, ip="10.2.0.2",
        )
        ns3["client_hardware"]["r4090"] = _hw(
            backend="CUDA", gpu="RTX 4090", cc="sm_89", autocast="bf16",
            tok_s_bf16=9600.0, ip="10.2.0.3",
        )
        # Pool A: CPU + WebGPU forming (2/3) -> BF16 4090 must NOT join it
        ns3["pools"]["p_cw"] = {
            "pool_id": "p_cw", "clients": ["cpu", "web"],
            "hardware_sig": ns3["_hw_signature"]("cpu"),
            "status": "forming", "created_at": now - 120, "last_activity": now, "round": 1, "deltas": {},
        }
        p_4090 = ns3["_matchmake"]("r4090")
        self.assertNotEqual(p_4090["pool_id"], "p_cw")
        # Pool B: CPU + 4090 forming (2/3) -> WebGPU must NOT join it
        ns3["pools"]["p_c4"] = {
            "pool_id": "p_c4", "clients": ["cpu", "r4090"],
            "hardware_sig": ns3["_hw_signature"]("cpu"),
            "status": "forming", "created_at": now - 120, "last_activity": now, "round": 1, "deltas": {},
        }
        ns3["pools"].pop("p_cw")
        p_web = ns3["_matchmake"]("web")
        self.assertNotEqual(p_web["pool_id"], "p_c4")

    def test_force_fp32_arch_preserves_bf16_for_datacenter_and_mi350x_under_unified_pool(self):
        ns_u = _make_ns(unified=True)
        self.assertEqual(ns_u["_gpu_arch_class"]("AMD Instinct MI350X"), "rocm")
        self.assertEqual(ns_u["_gpu_arch_class"]("AMD Instinct MI325X"), "rocm")
        for bf16_gpu in ("NVIDIA H100 80GB HBM3", "NVIDIA GB10", "NVIDIA B200", "AMD Instinct MI350X", "Future GPU"):
            self.assertFalse(ns_u["_force_fp32_arch"](bf16_gpu), bf16_gpu)
        for non_bf16_gpu in ("NVIDIA GeForce GTX 1080 Ti", "NVIDIA GeForce RTX 2080 Ti", "Tesla V100-SXM2-16GB"):
            self.assertTrue(ns_u["_force_fp32_arch"](non_bf16_gpu), non_bf16_gpu)
        # Legacy mode keeps original behavior
        ns_leg = _make_ns(unified=False)
        self.assertTrue(ns_leg["_force_fp32_arch"]("NVIDIA GB10"))
        self.assertTrue(ns_leg["_force_fp32_arch"]("NVIDIA H100 80GB HBM3"))

    def test_build_task_payload_resolves_per_client_native_targets_for_unified_pool(self):
        ns = _make_ns(unified=True)
        ns["client_hardware"]["r9700"] = _hw(
            backend="ROCM", gpu="AMD Radeon AI PRO R9700", cc="gfx_unknown",
            autocast="bf16", optim="adamw_fp32", can_8bit=False, dn="fla", ip="10.0.9.1",
        )
        ns["client_hardware"]["hetero_cuda"] = _hw(
            backend="CUDA", gpu="NVIDIA GeForce RTX 4090", cc="sm_89",
            autocast="fp32", optim="adamw8bit", can_8bit=True, dn="torch", ip="10.0.9.2",
        )
        ns["client_hardware"]["mps"] = _hw(
            backend="MPS", gpu="Apple M1 Max", cc="",
            autocast="fp32", optim="adamw8bit", can_8bit=True, dn="torch", ip="10.0.9.3",
        )
        pool = {
            "pool_id": "p_u", "task_id": "t_u", "chunk_idx": 3, "target_seed": 42,
            "target_steps": 600, "target_autocast": "any", "target_optimizer": "any",
            "target_deltanet_kernel": "auto", "target_lr": 4e-4, "target_warmup_steps": 10,
            "clients": ["r9700", "hetero_cuda", "mps"], "activated_at": time.time(),
            "hardware_sig": ns["_hw_signature"]("r9700"),
        }
        ns["db"]["tasks"]["t_u"] = {"round": 1, "createdAt": 1000}

        cc_r9700 = ns["_build_task_payload"](pool, "r9700")["crossCheck"]
        self.assertEqual(cc_r9700["targetAutocast"], "bf16")
        self.assertEqual(cc_r9700["targetDeltaNetKernel"], "fla")
        self.assertEqual(cc_r9700["targetOptimizer"], "any")

        cc_hetero = ns["_build_task_payload"](pool, "hetero_cuda")["crossCheck"]
        self.assertEqual(cc_hetero["targetAutocast"], "fp32")
        self.assertEqual(cc_hetero["targetDeltaNetKernel"], "torch")
        self.assertEqual(cc_hetero["targetOptimizer"], "any")

        cc_mps = ns["_build_task_payload"](pool, "mps")["crossCheck"]
        self.assertEqual(cc_mps["targetAutocast"], "any")
        self.assertEqual(cc_mps["targetDeltaNetKernel"], "auto")
        self.assertEqual(cc_mps["targetOptimizer"], "any")

    def test_speed_affinity_prefers_similar_throughput_and_holds_extreme_mismatch_briefly(self):
        ns = _make_ns(unified=True, fallback_wait_s=90, speed_max_ratio=4.0)
        now = time.time()
        ns["client_hardware"]["cpu"] = _hw(
            backend="CPU", gpu="", cc="", autocast="fp32", optim="adamw_fp32", can_8bit=False,
            dn="torch", compiled=False, tok_s_fp32=150.0, ip="10.0.2.1",
        )
        ns["client_hardware"]["r5090"] = _hw(
            backend="CUDA", gpu="NVIDIA GeForce RTX 5090", cc="sm_120",
            autocast="bf16", tok_s_bf16=12800.0, ip="10.0.2.2",
        )
        # Fresh CPU + fresh 5090 (85x speed gap) holds up to FALLBACK_WAIT_S
        p_cpu = ns["_matchmake"]("cpu")
        p_5090 = ns["_matchmake"]("r5090")
        self.assertNotEqual(p_cpu["pool_id"], p_5090["pool_id"])
        self.assertEqual(p_5090["status"], "forming")

        # When a closer-speed peer arrives (R9700 at 3700 tok/s, 3.46x <= 4.0x), it joins the 5090 immediately!
        ns["client_hardware"]["r9700"] = _hw(
            backend="ROCM", gpu="AMD Radeon AI PRO R9700", cc="gfx_unknown",
            autocast="bf16", optim="adamw_fp32", can_8bit=False, dn="fla",
            tok_s_bf16=3700.0, ip="10.0.2.3",
        )
        joined = ns["_matchmake"]("r9700")
        self.assertEqual(joined["pool_id"], p_5090["pool_id"])
        self.assertEqual(joined["status"], "training")

        # After FALLBACK_WAIT_S (90s), even an extreme mismatch pairs so the CPU never starves
        p_cpu["created_at"] = now - 100
        ns["client_hardware"]["r4090"] = _hw(
            backend="CUDA", gpu="NVIDIA GeForce RTX 4090", cc="sm_89",
            autocast="bf16", tok_s_bf16=9600.0, ip="10.0.2.4",
        )
        paired_cpu = ns["_matchmake"]("r4090")
        self.assertEqual(paired_cpu["pool_id"], p_cpu["pool_id"])
        self.assertEqual(paired_cpu["status"], "training")

    def test_unmeasured_gpu_holds_from_cpu_and_prefers_gpu_without_ranking_inversion(self):
        ns = _make_ns(unified=True, fallback_wait_s=90, speed_max_ratio=4.0)
        now = time.time()
        ns["client_hardware"]["cpu"] = _hw(
            backend="CPU", gpu="", cc="", autocast="fp32", optim="adamw_fp32", can_8bit=False,
            dn="torch", compiled=False, tok_s_fp32=150.0, ip="10.0.3.0",
        )
        ns["client_hardware"]["measured"] = _hw(
            backend="CUDA", gpu="RTX 5090", cc="sm_120", tok_s_bf16=12800.0, ip="10.0.3.1",
        )
        ns["client_hardware"]["fresh_gpu"] = _hw(
            backend="ROCM", gpu="RX 9070 XT", cc="gfx_unknown", ip="10.0.3.2",
        )
        # Fresh unmeasured GPU must NOT immediately pair with a fresh CPU
        p_cpu = ns["_matchmake"]("cpu")
        p_fresh = ns["_matchmake"]("fresh_gpu")
        self.assertNotEqual(p_cpu["pool_id"], p_fresh["pool_id"])

        # Even if CPU is old enough (>90s) alongside a newer measured 5090, unmeasured GPU prefers 5090 (tier 1 < tier 2)!
        p_cpu["created_at"] = now - 120
        ns["pools"]["p_5090"] = {
            "pool_id": "p_5090", "clients": ["measured"], "hardware_sig": ns["_hw_signature"]("measured"),
            "status": "forming", "created_at": now - 5, "last_activity": now, "round": 1, "deltas": {},
        }
        joined = ns["_matchmake"]("fresh_gpu")
        self.assertEqual(joined["pool_id"], "p_5090")
        self.assertEqual(joined["status"], "training")

    def test_existing_solo_age_unlocks_speed_hold_after_restart(self):
        ns = _make_ns(unified=True, fallback_wait_s=90, speed_max_ratio=4.0)
        now = time.time()
        ns["client_hardware"]["cpu"] = _hw(
            backend="CPU", gpu="", cc="", autocast="fp32", optim="adamw_fp32", can_8bit=False,
            dn="torch", compiled=False, tok_s_fp32=150.0, ip="10.0.3.8",
        )
        ns["client_hardware"]["r5090"] = _hw(
            backend="CUDA", gpu="RTX 5090", cc="sm_120", tok_s_bf16=12800.0, ip="10.0.3.9",
        )
        # Simulate restart: _WAITERS empty, existing solo CPU pool created 120s ago, fresh 5090 pool
        p_cpu = {
            "pool_id": "p_cpu", "clients": ["cpu"], "hardware_sig": ns["_hw_signature"]("cpu"),
            "status": "forming", "created_at": now - 120, "last_activity": now, "round": 1, "deltas": {},
        }
        p_5090 = {
            "pool_id": "p_5090", "clients": ["r5090"], "hardware_sig": ns["_hw_signature"]("r5090"),
            "status": "forming", "created_at": now - 5, "last_activity": now, "round": 1, "deltas": {},
        }
        ns["pools"].update({"p_cpu": p_cpu, "p_5090": p_5090})
        ns["client_pool_map"].update({"cpu": "p_cpu", "r5090": "p_5090"})
        joined = ns["_matchmake"]("cpu")
        self.assertEqual(joined["pool_id"], "p_5090")
        self.assertEqual(joined["status"], "training")

    def test_starved_slow_pool_is_prioritized_over_newer_fast_pool(self):
        ns = _make_ns(unified=True, fallback_wait_s=90, speed_max_ratio=4.0)
        now = time.time()
        ns["client_hardware"]["old_cpu"] = _hw(
            backend="CPU", gpu="", cc="", autocast="fp32", optim="adamw_fp32", can_8bit=False,
            dn="torch", compiled=False, tok_s_fp32=150.0, ip="10.0.4.1",
        )
        ns["client_hardware"]["new_4090"] = _hw(
            backend="CUDA", gpu="RTX 4090", cc="sm_89", tok_s_bf16=9600.0, ip="10.0.4.2",
        )
        ns["client_hardware"]["joiner"] = _hw(
            backend="CUDA", gpu="RTX 5090", cc="sm_120", tok_s_bf16=12800.0, ip="10.0.4.3",
        )
        ns["pools"]["p_cpu"] = {
            "pool_id": "p_cpu", "clients": ["old_cpu"], "hardware_sig": ns["_hw_signature"]("old_cpu"),
            "status": "forming", "created_at": now - 700, "last_activity": now, "round": 1, "deltas": {},
        }
        ns["pools"]["p_4090"] = {
            "pool_id": "p_4090", "clients": ["new_4090"], "hardware_sig": ns["_hw_signature"]("new_4090"),
            "status": "forming", "created_at": now - 10, "last_activity": now, "round": 1, "deltas": {},
        }
        joined = ns["_matchmake"]("joiner")
        self.assertEqual(joined["pool_id"], "p_cpu")
        self.assertEqual(joined["status"], "training")

    def test_tier0_within_2x_speed_uses_fifo_and_beats_slower_tier1(self):
        ns = _make_ns(unified=True, fallback_wait_s=90, speed_max_ratio=4.0)
        now = time.time()
        ns["client_hardware"]["mid"] = _hw(
            backend="ROCM", gpu="R9700", cc="gfx_unknown", tok_s_bf16=3500.0, ip="10.0.5.1",
        )
        ns["client_hardware"]["fast_old"] = _hw(
            backend="CUDA", gpu="RTX 4090", cc="sm_89", tok_s_bf16=9600.0, ip="10.0.5.2",
        )
        ns["client_hardware"]["fast_new"] = _hw(
            backend="CUDA", gpu="RTX 5090", cc="sm_120", tok_s_bf16=12800.0, ip="10.0.5.3",
        )
        ns["client_hardware"]["joiner"] = _hw(
            backend="CUDA", gpu="RTX 5090", cc="sm_120", tok_s_bf16=12500.0, ip="10.0.5.4",
        )
        for pid, ck, age in (("p_mid", "mid", 500), ("p_old", "fast_old", 100), ("p_new", "fast_new", 5)):
            ns["pools"][pid] = {
                "pool_id": pid, "clients": [ck], "hardware_sig": ns["_hw_signature"](ck),
                "status": "forming", "created_at": now - age, "last_activity": now, "round": 1, "deltas": {},
            }
        # 5090 (12.5k) prefers tier-0 (<=2x: 4090 at 9.6k & 5090 at 12.8k) over older tier-1 (3.5k),
        # and picks the older tier-0 pool (4090) via FIFO!
        joined = ns["_matchmake"]("joiner")
        self.assertEqual(joined["pool_id"], "p_old")


class UnifiedPoolPacingRescueAndStatsTests(unittest.TestCase):
    def test_measured_tok_s_any_uses_each_members_native_precision(self):
        ns = _make_ns(unified=True)
        bf16_hw = _hw(autocast="bf16", tok_s_bf16=9600.0, tok_s_fp32=2700.0, tok_s=2700.0)
        fp32_hw = _hw(backend="MPS", autocast="fp32", tok_s_fp32=760.0)
        self.assertEqual(ns["_measured_tok_s"](bf16_hw, "any"), 9600.0)
        self.assertEqual(ns["_measured_tok_s"](fp32_hw, "any"), 760.0)

        # Two BF16 cards in a targetAutocast="any" pool pace at their BF16 speed (9600), not stale FP32 (2700)
        ns["client_hardware"]["a"] = bf16_hw
        ns["client_hardware"]["b"] = dict(bf16_hw, tok_s_bf16=8000.0, tok_s_fp32=2200.0, ip="2.2.2.2")
        steps, rate, assumed, _ = ns["_throughput_step_cap"]("p1", ["a", "b"], 1000, precision="any")
        self.assertEqual(rate, 8000.0)
        self.assertFalse(assumed)
        self.assertEqual(steps, 1000)

    def test_cross_backend_gpu_can_rescue_unified_pool(self):
        ns = _make_ns(unified=True)
        now = time.time()
        ns["client_hardware"]["mps_a"] = _hw(
            backend="MPS", gpu="Apple M1 Max", cc="", autocast="fp32",
            optim="adamw8bit", dn="torch", compiled=False, tok_s_fp32=760.0, ip="10.0.6.1",
        )
        ns["client_hardware"]["cuda_r"] = _hw(
            backend="CUDA", gpu="NVIDIA GeForce RTX 4090", cc="sm_89", autocast="bf16",
            optim="adamw8bit", dn="fla", compiled=True, tok_s_bf16=9600.0, tok_s_fp32=2700.0, ip="10.0.6.2",
        )
        pool = {
            "pool_id": "p_rescue", "status": "training", "base_step": 100, "round": 1,
            "clients": ["mps_a"], "deltas": {"mps_a": "/tmp/d"},
            "hardware_sig": ns["_hw_signature"]("mps_a"),
            "target_autocast": "any", "target_optimizer": "any", "target_deltanet_kernel": "auto",
            "target_steps": 600, "target_lr": 4e-4, "target_warmup_steps": 10,
            "recovery_known": True, "pinned_hf": {"repo": "CrowdGPT/Crowd-v1.7", "revision": "abc"},
            "rescue": {"open": True, "opened_at": now - 10, "deadline": now + 1800, "reason": "silent"},
        }
        # Even with 1800s left, 4090 needs ~600*8192/(9600*0.75)+300 = 983s <= 1800s -> fits!
        self.assertTrue(ns["_rescue_seat_fits"](pool, "cuda_r", ns["_hw_signature"]("cuda_r"), now))

        # Restored legacy target_autocast="bf16" pool MUST reject FP32-only rescue candidates!
        legacy_bf16_pool = {**pool, "target_autocast": "bf16", "target_deltanet_kernel": "torch",
                            "hardware_sig": ns["_hw_signature"]("cuda_r"), "clients": ["cuda_r"]}
        self.assertFalse(ns["_rescue_seat_fits"](legacy_bf16_pool, "mps_a", ns["_hw_signature"]("mps_a"), now))

        # WebGPU desktop-v2 (even with fallback opted in) MUST NOT rescue a unified "any" pool!
        ns_w = _make_ns(unified=True, webgpu_fallback=True)
        ns_w["client_hardware"]["mps_a"] = ns["client_hardware"]["mps_a"]
        ns_w["client_hardware"]["web"] = _hw(
            backend="WEBGPU", autocast="fp32", optim="adamw_fp32", can_8bit=False,
            dn="torch", compiled=False, recipe="desktop-v2", tok_s_fp32=2000.0, ip="10.0.6.9",
        )
        self.assertFalse(ns_w["_rescue_seat_fits"](pool, "web", ns_w["_hw_signature"]("web"), now))

    def test_training_targets_and_hardware_breakdown_for_unified_cross_backend_pool(self):
        ns = _make_ns(unified=True)
        ns["client_hardware"]["c_cuda"] = _hw(backend="CUDA", gpu="NVIDIA GeForce RTX 4090", autocast="bf16")
        ns["client_hardware"]["c_rocm"] = _hw(backend="ROCM", gpu="AMD Radeon RX 9070 XT", autocast="bf16")
        ns["client_hardware"]["c_mps"] = _hw(backend="MPS", gpu="Apple M1 Max", autocast="fp32")
        ns["client_hardware"]["c_cpu"] = _hw(backend="CPU", gpu="", autocast="fp32")
        pool = {
            "status": "training",
            "hardware_sig": ns["_hw_signature"]("c_cuda"),
            "clients": ["c_cuda", "c_rocm", "c_mps", "c_cpu"],
            "target_autocast": "any",
            "target_deltanet_kernel": "auto",
        }
        self.assertEqual(ns["_training_targets"]([pool]), {"any-auto": 1})
        bd = ns["_pool_hardware_breakdown"]([pool])
        self.assertEqual(bd["CUDA-bf16-ada"], {"forming": 0, "training": 1, "idle": 0, "completing": 0, "clients": 1})
        self.assertEqual(bd["ROCM-bf16-rdna4"], {"forming": 0, "training": 0, "idle": 0, "completing": 0, "clients": 1})
        self.assertEqual(bd["MPS-fp32-unknown"], {"forming": 0, "training": 0, "idle": 0, "completing": 0, "clients": 1})
        # CPU with empty gpu name must NOT inherit pool creator's "ada" arch!
        self.assertEqual(bd["CPU-fp32-unknown"], {"forming": 0, "training": 0, "idle": 0, "completing": 0, "clients": 1})


class UnifiedPoolExternalEngineTests(unittest.TestCase):
    def test_parse_unified_engines_defaults_and_kill_switch(self):
        ns = _make_ns(unified=True)
        parse = ns["_parse_unified_engines"]
        self.assertEqual(parse(None, "v1.7"), frozenset({"crowdgpt-v2"}))
        self.assertEqual(parse("", "v1.7"), frozenset({"crowdgpt-v2"}))
        self.assertEqual(parse(None, "v1.6"), frozenset())
        self.assertEqual(parse("none", "v1.7"), frozenset())
        self.assertEqual(parse("0", "v1.7"), frozenset())
        self.assertEqual(parse("off", "v1.7"), frozenset())
        self.assertEqual(parse("crowdgpt-v2/0.1.1, custom-eng/1.0", "v1.7"),
                         frozenset({"crowdgpt-v2", "custom-eng"}))

    def test_crowdgpt_v2_pairs_with_pytorch_and_cross_backends_with_native_targets(self):
        ns = _make_ns(unified=True)
        ns["client_hardware"]["pt_cuda"] = _hw(
            backend="CUDA", gpu="NVIDIA GeForce RTX 5080", cc="sm_120",
            autocast="bf16", optim="adamw8bit", can_8bit=True, dn="fla", compiled=True,
            tok_s_bf16=11000.0, ip="20.0.0.1",
        )
        ns["client_hardware"]["v2_vk"] = _hw(
            backend="VULKAN", gpu="AMD Radeon AI PRO R9700", cc="",
            autocast="bf16", optim="adamw_fp32", can_8bit=False, dn="torch", compiled=False,
            engine="crowdgpt-v2/0.1.1", tok_s_bf16=5200.0, ip="20.0.0.2",
        )
        p1 = ns["_matchmake"]("pt_cuda")
        p2 = ns["_matchmake"]("v2_vk")
        self.assertEqual(p2["pool_id"], p1["pool_id"])
        self.assertEqual(p2["status"], "training")
        self.assertEqual((p2["target_autocast"], p2["target_optimizer"], p2["target_deltanet_kernel"]),
                         ("any", "any", "auto"))
        self.assertEqual(ns["_v17_match_cost"](p1, "v2_vk"), 0)

        # Task payload resolves native precision/kernel for BOTH sides!
        p2["chunk_idx"] = 0
        p2["target_seed"] = 123
        p2["target_steps"] = 500
        p2["target_lr"] = 4e-4
        p2["target_warmup_steps"] = 10
        p2["activated_at"] = time.time()
        cc_pt = ns["_build_task_payload"](p2, "pt_cuda")["crossCheck"]
        cc_v2 = ns["_build_task_payload"](p2, "v2_vk")["crossCheck"]
        self.assertEqual((cc_pt["targetAutocast"], cc_pt["targetDeltaNetKernel"], cc_pt["targetOptimizer"]),
                         ("bf16", "fla", "any"))
        self.assertEqual((cc_v2["targetAutocast"], cc_v2["targetDeltaNetKernel"], cc_v2["targetOptimizer"]),
                         ("bf16", "torch", "any"))

        # Two crowdgpt-v2 clients on different native backends (CUDA + METAL) also share the unified pool
        ns["client_hardware"]["v2_cuda"] = _hw(
            backend="CUDA", gpu="NVIDIA GeForce RTX 5080", cc="sm_120",
            autocast="bf16", optim="adamw_fp32", can_8bit=False, dn="torch", compiled=False,
            engine="crowdgpt-v2/0.1.1", tok_s_bf16=14500.0, ip="20.0.0.3",
        )
        ns["client_hardware"]["v2_metal"] = _hw(
            backend="METAL", gpu="Apple M3 Max", cc="",
            autocast="bf16", optim="adamw_fp32", can_8bit=False, dn="torch", compiled=False,
            engine="crowdgpt-v2/0.1.1", tok_s_bf16=4200.0, ip="20.0.0.4",
        )
        pm1 = ns["_matchmake"]("v2_cuda")
        pm2 = ns["_matchmake"]("v2_metal")
        self.assertEqual(pm2["pool_id"], pm1["pool_id"])
        self.assertEqual(pm2["status"], "training")
        self.assertEqual((pm2["target_autocast"], pm2["target_optimizer"], pm2["target_deltanet_kernel"]),
                         ("any", "any", "auto"))

    def test_crowdgpt_v2_respects_speed_affinity_isolation_and_kill_switches(self):
        # 1. Fast crowdgpt-v2 (14.5k) prefers fast PyTorch (12.8k, tier 0) over slower peer (4.0k, tier 1)
        ns = _make_ns(unified=True, fallback_wait_s=90, speed_max_ratio=4.0)
        now = time.time()
        ns["client_hardware"]["pt_slow"] = _hw(
            backend="ROCM", gpu="RX 9070 XT", cc="gfx_unknown",
            autocast="bf16", tok_s_bf16=4000.0, ip="20.1.0.1",
        )
        ns["client_hardware"]["pt_fast"] = _hw(
            backend="CUDA", gpu="RTX 5090", cc="sm_120",
            autocast="bf16", tok_s_bf16=12800.0, ip="20.1.0.2",
        )
        ns["client_hardware"]["v2_5080"] = _hw(
            backend="CUDA", gpu="RTX 5080", cc="sm_120",
            autocast="bf16", optim="adamw_fp32", can_8bit=False, dn="torch", compiled=False,
            engine="crowdgpt-v2/0.1.1", tok_s_bf16=14500.0, ip="20.1.0.3",
        )
        ns["pools"]["p_slow"] = {
            "pool_id": "p_slow", "clients": ["pt_slow"], "hardware_sig": ns["_hw_signature"]("pt_slow"),
            "status": "forming", "created_at": now - 100, "last_activity": now, "round": 1, "deltas": {},
        }
        ns["pools"]["p_fast"] = {
            "pool_id": "p_fast", "clients": ["pt_fast"], "hardware_sig": ns["_hw_signature"]("pt_fast"),
            "status": "forming", "created_at": now - 5, "last_activity": now, "round": 1, "deltas": {},
        }
        joined = ns["_matchmake"]("v2_5080")
        self.assertEqual(joined["pool_id"], "p_fast")
        self.assertEqual(joined["status"], "training")

        # 2. Hard isolation: crowdgpt-v2 still blocked from crowdgpt-rs, BURN-VULKAN, WEBGPU,
        #    Engram mismatch, and disallowed backends (e.g. crowdgpt-v2 claiming WEBGPU/DIRECTML).
        ns["client_hardware"]["rs"] = _hw(backend="CUDA", engine="crowdgpt-rs/0.2.0", ip="20.1.0.4")
        ns["client_hardware"]["burn"] = _hw(backend="BURN-VULKAN", autocast="fp32", optim="adamw_fp32",
                                            can_8bit=False, dn="torch", ip="20.1.0.5")
        ns["client_hardware"]["web"] = _hw(backend="WEBGPU", autocast="fp32", optim="adamw_fp32",
                                           can_8bit=False, dn="torch", recipe="desktop-v2", ip="20.1.0.6")
        ns["client_hardware"]["v2_no_eng"] = _hw(backend="VULKAN", engine="crowdgpt-v2/0.1.1",
                                                 engram=False, ip="20.1.0.7")
        ns["client_hardware"]["v2_bad_be"] = _hw(backend="DIRECTML", engine="crowdgpt-v2/0.1.1",
                                                 autocast="fp32", ip="20.1.0.8")
        s_v2 = ns["_hw_signature"]("v2_5080")
        self.assertFalse(ns["_pools_compatible"](s_v2, ns["_hw_signature"]("rs"), allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](s_v2, ns["_hw_signature"]("burn"), allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](s_v2, ns["_hw_signature"]("web"), allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](s_v2, ns["_hw_signature"]("v2_no_eng"), allow_fallback=True))
        self.assertFalse(ns["_pools_compatible"](ns["_hw_signature"]("v2_bad_be"),
                                                 ns["_hw_signature"]("pt_fast"), allow_fallback=True))

        # 3. Kill-switch CROWDGPT_UNIFIED_ENGINES=none isolates crowdgpt-v2 cleanly from PyTorch
        ns_off = _make_ns(unified=True, unified_engines=frozenset())
        ns_off["client_hardware"]["pt"] = _hw(backend="CUDA", ip="20.2.0.1")
        ns_off["client_hardware"]["v2"] = _hw(backend="VULKAN", engine="crowdgpt-v2/0.1.1", ip="20.2.0.2")
        self.assertFalse(ns_off["_pools_compatible"](ns_off["_hw_signature"]("v2"),
                                                     ns_off["_hw_signature"]("pt"), allow_fallback=True))

    def test_adaptive_solo_no_downgrade_rescues_unified_pool_including_crowdgpt_v2(self):
        ns = _make_ns(unified=True)
        now = time.time()
        ns["client_hardware"]["v2_vk"] = _hw(
            backend="VULKAN", gpu="AMD Radeon AI PRO R9700", cc="",
            autocast="bf16", optim="adamw_fp32", can_8bit=False, dn="torch", compiled=False,
            engine="crowdgpt-v2/0.1.1", tok_s_bf16=5200.0, ip="20.3.0.1",
        )
        ns["client_hardware"]["pt_vet"] = _hw(
            backend="CUDA", gpu="NVIDIA GeForce RTX 4090", cc="sm_89",
            autocast="bf16", optim="adamw8bit", can_8bit=True, dn="fla", compiled=True,
            tok_s_bf16=9600.0, tok_s_fp32=2700.0, ip="20.3.0.2",
        )
        unified_pool = {
            "pool_id": "p_u_v2", "status": "training", "base_step": 100, "round": 1,
            "clients": ["v2_vk"], "deltas": {"v2_vk": "/tmp/d"},
            "hardware_sig": ns["_hw_signature"]("v2_vk"),
            "target_autocast": "any", "target_optimizer": "any", "target_deltanet_kernel": "auto",
            "target_steps": 600, "target_lr": 4e-4, "target_warmup_steps": 10,
            "recovery_known": True, "pinned_hf": {"repo": "CrowdGPT/Crowd-v1.7", "revision": "abc"},
            "rescue": {"open": True, "opened_at": now - 10, "deadline": now + 1800, "reason": "silent"},
        }
        # Adaptive-solo veteran (no_downgrade=True) CAN rescue a unified "any"/"auto" pool
        # because _build_task_payload keeps the veteran on native BF16 + FLA!
        self.assertTrue(ns["_rescue_seat_fits"](unified_pool, "pt_vet", ns["_hw_signature"]("pt_vet"),
                                                now, no_downgrade=True))
        # Legacy FP32 or BF16-torch downgrade seats are still rejected by no_downgrade=True!
        fp32_pool = {**unified_pool, "target_autocast": "fp32", "target_deltanet_kernel": "torch"}
        torch_pool = {**unified_pool, "target_autocast": "bf16", "target_deltanet_kernel": "torch"}
        self.assertFalse(ns["_rescue_seat_fits"](fp32_pool, "pt_vet", ns["_hw_signature"]("pt_vet"),
                                                 now, no_downgrade=True))
        self.assertFalse(ns["_rescue_seat_fits"](torch_pool, "pt_vet", ns["_hw_signature"]("pt_vet"),
                                                 now, no_downgrade=True))

    def test_starved_slow_cpu_cannot_deadlock_fast_gpus_near_round_end(self):
        # Exact live Round-53 deadlock reproduction: ~50 min left in the round,
        # a starved 20 tok/s CPU-fp32 pool cannot fit 2 optimizer steps (16 micro-steps
        # at B=2, T=4096 = 131,072 tokens -> ~109 min > 50 min * 0.75).
        # Fast GPUs must skip the un-activatable CPU pool, form a GPU pool, and activate.
        ns = _make_ns(unified=True, round_left=50 * 60)
        now = time.time()
        ns["client_hardware"]["cpu_slow"] = _hw(
            backend="CPU", gpu="CPU", cc="", autocast="fp32", optim="adamw_fp32",
            can_8bit=False, dn="torch", compiled=False, tok_s_fp32=20.0, ip="20.9.0.1",
        )
        ns["client_hardware"]["gpu_a"] = _hw(
            backend="CUDA", gpu="NVIDIA GeForce RTX 5080", cc="sm_120", autocast="bf16",
            optim="adamw8bit", can_8bit=True, dn="fla", compiled=True, tok_s_bf16=10500.0,
            ip="20.9.0.2",
        )
        ns["client_hardware"]["gpu_b"] = _hw(
            backend="ROCM", gpu="AMD Radeon AI PRO R9700", cc="", autocast="bf16",
            optim="adamw_fp32", can_8bit=False, dn="torch", compiled=False,
            engine="crowdgpt-v2/0.1.2", tok_s_bf16=5200.0, ip="20.9.0.3",
        )
        cpu_pool = {
            "pool_id": "p_cpu_starved", "clients": ["cpu_slow"],
            "hardware_sig": ns["_hw_signature"]("cpu_slow"),
            "status": "forming", "created_at": now - 1200, "last_activity": now,
            "round": 53, "deltas": {},
        }
        ns["pools"]["p_cpu_starved"] = cpu_pool
        ns["client_pool_map"]["cpu_slow"] = "p_cpu_starved"
        ns["_WAITERS"]["cpu_slow"] = {"since": now - 1200, "hw": cpu_pool["hardware_sig"]}
        ns["round_state"]["current_round"] = 53

        # 1st fast GPU must NOT collide with p_cpu_starved (no 0/2 ghost wait); it creates its own 1/2 pool.
        res_a = ns["_matchmake"]("gpu_a")
        self.assertEqual(res_a["status"], "forming")
        self.assertEqual(res_a["clients"], ["gpu_a"])
        self.assertNotEqual(res_a["pool_id"], "p_cpu_starved")
        self.assertEqual(cpu_pool["clients"], ["cpu_slow"])

        # 2nd fast GPU skips p_cpu_starved and immediately pairs + activates with gpu_a!
        res_b = ns["_matchmake"]("gpu_b")
        self.assertEqual(res_b["status"], "training")
        self.assertEqual(res_b["pool_id"], res_a["pool_id"])
        self.assertEqual(set(res_b["clients"]), {"gpu_a", "gpu_b"})
        self.assertEqual(cpu_pool["clients"], ["cpu_slow"])

    def test_matchmake_falls_through_sorted_candidates_when_activate_pool_declines(self):
        # Belt-and-suspenders: even if _activate_pool dynamically returns False on candidate #1,
        # _matchmake rolls back candidate #1 and activates candidate #2 instead of returning 0/2.
        ns = _make_ns(unified=True)
        now = time.time()
        for k, ip in (("peer_bad", "20.10.0.1"), ("peer_good", "20.10.0.2"), ("joiner", "20.10.0.3")):
            ns["client_hardware"][k] = _hw(
                backend="CUDA", gpu="NVIDIA GeForce RTX 4090", cc="sm_89", autocast="bf16",
                optim="adamw8bit", can_8bit=True, dn="fla", compiled=True, tok_s_bf16=9000.0, ip=ip,
            )
        p_bad = {
            "pool_id": "p_bad", "clients": ["peer_bad"],
            "hardware_sig": ns["_hw_signature"]("peer_bad"),
            "status": "forming", "created_at": now - 900, "last_activity": now,
            "round": 1, "deltas": {},
        }
        p_good = {
            "pool_id": "p_good", "clients": ["peer_good"],
            "hardware_sig": ns["_hw_signature"]("peer_good"),
            "status": "forming", "created_at": now - 10, "last_activity": now,
            "round": 1, "deltas": {},
        }
        ns["pools"]["p_bad"] = p_bad
        ns["pools"]["p_good"] = p_good
        ns["client_pool_map"]["peer_bad"] = "p_bad"
        ns["client_pool_map"]["peer_good"] = "p_good"

        attempts = []
        def _selective_activate(pool):
            attempts.append(pool["pool_id"])
            if pool["pool_id"] == "p_bad":
                return False
            pool["status"] = "training"
            pool["task_id"] = f"t_{pool['pool_id']}"
            return True

        ns["_activate_pool"] = _selective_activate
        res = ns["_matchmake"]("joiner")
        self.assertEqual(attempts, ["p_bad", "p_good"])
        self.assertEqual(p_bad["clients"], ["peer_bad"])
        self.assertEqual(p_bad["status"], "forming")
        self.assertEqual(res["pool_id"], "p_good")
        self.assertEqual(res["status"], "training")
        self.assertEqual(set(res["clients"]), {"peer_good", "joiner"})


if __name__ == "__main__":
    unittest.main()
