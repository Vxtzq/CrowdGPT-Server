"""Tests for CROWDGPT_NATIVE_POOL_TARGETS (disabling weakest-link v1.7 cross-check downgrades
without changing existing pool bucketing or non-PyTorch engine isolation)."""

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


def _make_ns(*, native_targets=True, pool_bf16="arch", model_version="v1.7",
             fallback_wait_s=90, webgpu_fallback=False, pool_size=2):
    log = logging.getLogger("test_native_pool_targets")
    log.addHandler(logging.NullHandler())
    activated = []
    ns = {
        "Optional": Optional, "Dict": Dict, "List": List, "Tuple": Tuple,
        "math": math, "re": re, "time": time, "secrets": secrets, "log": log,
        "MODEL_VERSION": model_version,
        "POOL_BF16": pool_bf16,
        "NATIVE_POOL_TARGETS": native_targets,
        "_NATIVE_TARGET_BACKENDS": ("CUDA", "ROCM", "MPS", "XPU", "DIRECTML", "CPU"),
        "WEBGPU_DESKTOP_FALLBACK": webgpu_fallback,
        "POOL_POLICY": POOL_POLICY,
        "ORCH": None,
        "pool_lock": threading.RLock(),
        "pools": {},
        "client_pool_map": {},
        "client_hardware": {},
        "round_state": {"current_round": 1, "round_duration_hours": 3.0},
        "db": {"tasks": {}},
        "_WAITERS": {},
        "ROUND_END_MARGIN_S": 300,
        "ROUND_END_MIN_TRAIN_S": 600,
        "_round_time_left_s": lambda: 7200.0,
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
        "DATASET_CONFIG": {
            "repoId": "CrowdGPT/CrowdGPT-v2-600B",
            "subChunkMB": 10,
            "tokensPerSample": 4097,
            "tokenBytes": 2,
        },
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
            "POOL_SIZE": pool_size,
            "POOL_OVERFLOW_MAX": 0,
            "STARVED_ADMIT_S": 600,
            "FORMING_TIMEOUT_S": 1800,
            "FALLBACK_WAIT_S": fallback_wait_s,
            "V17_FAST_WAIT_S": 180,
            "V17_PEER_GRACE_S": 90,
            "POOL_COMPLETE_S": 75 * 60,
            "RESCUE_BUDGET_FRACTION": 0.75,
            "RESCUE_DL_MARGIN_S": 300,
            "RESCUE_ENABLED": True,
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
        "_gpu_arch_class", "_gpu_card_class", "_compute_cap_for",
        "_pool_ccs", "_pool_archs", "_pool_cards",
        "_client_opt_caps", "_norm_opt", "_uses_native_targets",
        "_pool_target_optimizer", "_hw_signature", "_pools_compatible",
        "_autocast_rank", "_pool_target_autocast", "_pool_target_deltanet_kernel",
        "_v17_match_cost", "_training_targets", "_measured_tok_s",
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
        pool["chunk_idx"] = 0
        pool["target_seed"] = 42
        pool["target_steps"] = 500
        pool["base_step"] = ns["global_step"]
        ns["db"]["tasks"][pool["task_id"]] = {"round": 1, "createdAt": int(time.time() * 1000)}
        activated.append(pool)

    ns["_pool_contains_same_actor"] = same_actor
    ns["_activate_pool"] = activate
    return ns


def _hw(backend="CUDA", gpu="NVIDIA GeForce RTX 4090", cc="sm_89", autocast="bf16",
        optim="adamw8bit", can_8bit=True, dn="fla", compiled=True, ip="1.1.1.1",
        tok_s=None, tok_s_bf16=None, tok_s_fp32=None, engine="", recipe=""):
    d = {
        "backend": backend, "bs": 2, "bs_declared": 2, "vram_gb": 24.0,
        "gpu": gpu, "compute_cap": cc, "autocast": autocast, "optim": optim,
        "optim_can_fp32": True, "optim_can_8bit": can_8bit,
        "deltanet_kernel": dn, "compiled": compiled, "engram": True,
        "client_ip": ip, "engine": engine,
        "tok_s": tok_s, "tok_s_bf16": tok_s_bf16, "tok_s_fp32": tok_s_fp32,
        "supports_target_lr": True, "supports_target_warmup": True,
    }
    if recipe:
        d["train_recipe"] = recipe
    return d


class NativePoolTargetsTests(unittest.TestCase):
    def test_cross_gen_bf16_fallback_preserves_bf16_fla_without_changing_bucketing(self):
        ns = _make_ns(native_targets=True, pool_bf16="arch", fallback_wait_s=90)
        ns["client_hardware"]["u4090"] = _hw(gpu="RTX 4090", cc="sm_89", ip="1.1.1.1")
        ns["client_hardware"]["u3090"] = _hw(gpu="RTX 3090", cc="sm_86", ip="2.2.2.2")

        # Existing strict bucketing is untouched: separate until FALLBACK_WAIT_S
        p1 = ns["_matchmake"]("u4090")
        p2 = ns["_matchmake"]("u3090")
        self.assertNotEqual(p1["pool_id"], p2["pool_id"])
        self.assertEqual(p1["status"], "forming")

        # After FALLBACK_WAIT_S (no extra V17_FAST_WAIT_S stall since nothing is downgraded)
        p1["created_at"] = time.time() - 100
        ns["_WAITERS"]["u3090"]["since"] = time.time() - 100
        joined = ns["_matchmake"]("u3090")
        self.assertEqual(joined["status"], "training")
        self.assertEqual(joined["target_autocast"], "any")
        self.assertEqual(joined["target_deltanet_kernel"], "auto")
        self.assertEqual(joined["target_optimizer"], "any")

        # Both GPUs receive explicit native bf16 + fla in their task payloads
        for key in ("u4090", "u3090"):
            cc = ns["_build_task_payload"](joined, key)["crossCheck"]
            self.assertEqual(cc["targetAutocast"], "bf16")
            self.assertEqual(cc["targetDeltaNetKernel"], "fla")
            self.assertEqual(cc["targetOptimizer"], "any")

    def test_mixed_precision_kernel_and_optimizer_fallback_never_downgrades_fast_peer(self):
        ns = _make_ns(native_targets=True, fallback_wait_s=60)
        ns["client_hardware"]["u4090"] = _hw(
            gpu="RTX 4090", cc="sm_89", autocast="bf16", optim="adamw8bit", can_8bit=True, dn="fla", ip="1.1.1.1"
        )
        ns["client_hardware"]["u1080"] = _hw(
            gpu="GTX 1080 Ti", cc="sm_61", autocast="fp32", optim="adamw_fp32", can_8bit=False, dn="torch", ip="2.2.2.2"
        )
        p1 = ns["_matchmake"]("u4090")
        p1["created_at"] = time.time() - 75
        joined = ns["_matchmake"]("u1080")
        self.assertEqual(joined["status"], "training")
        self.assertEqual(joined["target_autocast"], "any")
        self.assertEqual(joined["target_deltanet_kernel"], "auto")
        self.assertEqual(joined["target_optimizer"], "any")

        cc_fast = ns["_build_task_payload"](joined, "u4090")["crossCheck"]
        cc_slow = ns["_build_task_payload"](joined, "u1080")["crossCheck"]
        self.assertEqual((cc_fast["targetAutocast"], cc_fast["targetDeltaNetKernel"]), ("bf16", "fla"))
        self.assertEqual((cc_slow["targetAutocast"], cc_slow["targetDeltaNetKernel"]), ("fp32", "torch"))

    def test_rocm_r9700_and_mps_payload_resolution(self):
        ns = _make_ns(native_targets=True)
        ns["client_hardware"]["r9700"] = _hw(
            backend="ROCM", gpu="AMD Radeon AI PRO R9700", cc="gfx1201",
            autocast="bf16", optim="adamw_fp32", can_8bit=False, dn="fla", ip="1.1.1.1",
        )
        ns["client_hardware"]["r9700_torch"] = _hw(
            backend="ROCM", gpu="AMD Radeon AI PRO R9700", cc="gfx1201",
            autocast="bf16", optim="adamw8bit", can_8bit=True, dn="torch", ip="2.2.2.2",
        )
        p = ns["_matchmake"]("r9700")
        p["created_at"] = time.time() - 100
        joined = ns["_matchmake"]("r9700_torch")
        self.assertEqual(joined["status"], "training")
        # R9700 FLA peer keeps explicit "bf16" + "fla" so r9700.py fast profile stays active
        cc_fla = ns["_build_task_payload"](joined, "r9700")["crossCheck"]
        cc_torch = ns["_build_task_payload"](joined, "r9700_torch")["crossCheck"]
        self.assertEqual((cc_fla["targetAutocast"], cc_fla["targetDeltaNetKernel"]), ("bf16", "fla"))
        self.assertEqual((cc_torch["targetAutocast"], cc_torch["targetDeltaNetKernel"]), ("bf16", "torch"))

        # MPS retains "any" in targetAutocast so rounds.py keeps allow_bf16_saved_acts=True
        ns["client_hardware"]["mps1"] = _hw(backend="MPS", gpu="Apple M1 Max", cc="", autocast="fp32", dn="torch", ip="3.3.3.3")
        ns["client_hardware"]["mps2"] = _hw(backend="MPS", gpu="Apple M2 Ultra", cc="", autocast="fp32", dn="torch", ip="4.4.4.4")
        ns["_matchmake"]("mps1")
        pmps = ns["_matchmake"]("mps2")
        self.assertEqual(pmps["status"], "training")
        self.assertEqual(ns["_build_task_payload"](pmps, "mps1")["crossCheck"]["targetAutocast"], "any")

    def test_kill_switch_pool_bf16_off_and_v16_keep_legacy_downgrades(self):
        for cfg in (
            dict(native_targets=False, pool_bf16="arch", model_version="v1.7"),
            dict(native_targets=True, pool_bf16="off", model_version="v1.7"),
            dict(native_targets=True, pool_bf16="arch", model_version="v1.6"),
        ):
            with self.subTest(**cfg):
                ns = _make_ns(**cfg)
                ns["client_hardware"]["a"] = _hw(gpu="RTX 4090", cc="sm_89", optim="adamw8bit", can_8bit=True, ip="1.1.1.1")
                ns["client_hardware"]["b"] = _hw(gpu="RTX 3090", cc="sm_86", optim="adamw_fp32", can_8bit=False, ip="2.2.2.2")
                pool = {"clients": ["a", "b"], "hardware_sig": ns["_hw_signature"]("a")}
                self.assertEqual(ns["_pool_target_autocast"](pool), "fp32")
                self.assertEqual(ns["_pool_target_optimizer"](pool), "adamw_fp32")
                expected_dn = None if cfg["model_version"] == "v1.6" else "torch"
                self.assertEqual(ns["_pool_target_deltanet_kernel"](pool, "fp32"), expected_dn)

    def test_non_pytorch_engines_and_webgpu_are_excluded(self):
        ns = _make_ns(native_targets=True, webgpu_fallback=True, pool_size=3)
        ns["client_hardware"]["burn1"] = _hw(backend="BURN-VULKAN", gpu="RX 7900", cc="", autocast="fp32", optim="adamw_fp32", can_8bit=False, dn="", engine="", ip="1.1.1.1")
        ns["client_hardware"]["burn2"] = _hw(backend="BURN-VULKAN", gpu="RX 7900", cc="", autocast="fp32", optim="adamw_fp32", can_8bit=False, dn="", engine="", ip="1.1.1.2")
        p_burn = {"clients": ["burn1", "burn2"], "hardware_sig": ns["_hw_signature"]("burn1")}
        self.assertEqual(ns["_pool_target_autocast"](p_burn), "fp32")
        self.assertEqual(ns["_pool_target_deltanet_kernel"](p_burn, "fp32"), "torch")
        self.assertEqual(ns["_pool_target_optimizer"](p_burn), "adamw_fp32")

        ns["client_hardware"]["rs1"] = _hw(gpu="RTX 4090", cc="sm_89", optim="adamw_fp32", can_8bit=False, dn="", engine="crowdgpt-rs/1.0", ip="2.1.1.1")
        ns["client_hardware"]["rs2"] = _hw(gpu="RTX 3090", cc="sm_86", optim="adamw_fp32", can_8bit=False, dn="", engine="crowdgpt-rs/1.0", ip="2.1.1.2")
        p_rs = {"clients": ["rs1", "rs2"], "hardware_sig": ns["_hw_signature"]("rs1")}
        self.assertEqual(ns["_pool_target_autocast"](p_rs), "fp32")
        self.assertEqual(ns["_pool_target_optimizer"](p_rs), "adamw_fp32")

        # Mixed desktop-FP32 + WebGPU desktop-v2 pool (under WEBGPU_DESKTOP_FALLBACK=1)
        ns["client_hardware"]["desk"] = _hw(gpu="GTX 1080 Ti", cc="sm_61", autocast="fp32", optim="adamw_fp32", can_8bit=False, dn="torch", ip="3.1.1.1")
        ns["client_hardware"]["wgpu"] = _hw(backend="WEBGPU", gpu="WebGPU", cc="", autocast="fp32", optim="adamw_fp32", can_8bit=False, dn="", recipe="desktop-v2", ip="3.1.1.2")
        p_wgpu = {"clients": ["desk", "wgpu"], "hardware_sig": ns["_hw_signature"]("desk")}
        self.assertFalse(ns["_uses_native_targets"](p_wgpu))
        self.assertEqual(ns["_pool_target_autocast"](p_wgpu), "fp32")
        self.assertEqual(ns["_pool_target_deltanet_kernel"](p_wgpu, "fp32"), "torch")
        self.assertEqual(ns["_pool_target_optimizer"](p_wgpu), "adamw_fp32")

    def test_measured_tok_s_resolves_any_and_rescue_seat_guards_webgpu_and_legacy_bf16(self):
        ns = _make_ns(native_targets=True, webgpu_fallback=True)
        hw_bf16 = _hw(autocast="bf16", tok_s_bf16=5200.0, tok_s_fp32=2400.0, ip="1.1.1.1")
        hw_fp32 = _hw(autocast="fp32", tok_s_bf16=5200.0, tok_s_fp32=1800.0, ip="2.2.2.2")
        self.assertEqual(ns["_measured_tok_s"](hw_bf16, "any"), 5200.0)
        self.assertEqual(ns["_measured_tok_s"](hw_fp32, "any"), 1800.0)

        ns["client_hardware"]["a"] = hw_bf16
        ns["client_hardware"]["b"] = _hw(gpu="RTX 3090", cc="sm_86", autocast="bf16", optim="adamw_fp32", can_8bit=False, dn="torch", tok_s_bf16=3000.0, ip="3.3.3.3")
        ns["client_hardware"]["wgpu"] = _hw(backend="WEBGPU", gpu="WebGPU", cc="", autocast="fp32", optim="adamw_fp32", can_8bit=False, dn="", recipe="desktop-v2", tok_s_fp32=3000.0, ip="4.4.4.4")

        now = time.time()
        native_pool = {
            "pool_id": "p_nat", "status": "training", "round": 1,
            "clients": ["a"], "hardware_sig": ns["_hw_signature"]("a"),
            "target_autocast": "any", "target_optimizer": "any", "target_deltanet_kernel": "auto",
            "target_steps": 100, "base_step": 100,
            "rescue": {"open": True, "opened_at": now, "deadline": now + 3600},
        }
        self.assertTrue(ns["_rescue_seat_fits"](native_pool, "b", ns["_hw_signature"]("b"), now))
        self.assertFalse(ns["_rescue_seat_fits"](native_pool, "wgpu", ns["_hw_signature"]("wgpu"), now))

        # Restored legacy bf16 pool still rejects fp32-only rescue peer
        ns["client_hardware"]["fp32_peer"] = hw_fp32
        legacy_bf16_pool = {
            **native_pool, "pool_id": "p_leg",
            "target_autocast": "bf16", "target_optimizer": "adamw8bit", "target_deltanet_kernel": "fla",
        }
        self.assertFalse(ns["_rescue_seat_fits"](legacy_bf16_pool, "fp32_peer", ns["_hw_signature"]("fp32_peer"), now))

    def test_training_targets_counts_any_auto(self):
        ns = _make_ns(native_targets=True)
        counts = ns["_training_targets"]([
            {"status": "training", "target_autocast": "any", "target_deltanet_kernel": "auto"},
            {"status": "training", "target_autocast": "fp32", "target_deltanet_kernel": "torch"},
        ])
        self.assertEqual(counts, {"any-auto": 1, "fp32-torch": 1})


if __name__ == "__main__":
    unittest.main()
