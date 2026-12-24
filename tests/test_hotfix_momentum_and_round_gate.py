"""Regression tests for outer-momentum velocity decay, round-end active-pool passthrough,
and rollback when _activate_pool declines activation near a round boundary."""

import ast
import logging
import math
import secrets
import threading
import time
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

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


class OuterMomentumContractTests(unittest.TestCase):
    def test_outer_momentum_decays_velocity_and_guards_missing_decay_key(self):
        self.assertIn('grad_buf.mul_(oscale["decay"])', SOURCE)
        self.assertIn('if "decay" in oscale:', SOURCE)


class RoundEndGateTests(unittest.TestCase):
    def test_round_time_left_returns_inf_when_round_clock_absent(self):
        ns = _load(("_round_time_left_s", "_measured_tok_s", "_effective_tok_s", "_round_step_cap"), {
            "time": time, "math": math, "Optional": Optional, "Tuple": Tuple,
            "round_state": {"current_round": 1},
            "ROUND_END_MARGIN_S": 300,
            "CROSS_CHECK": {"TARGET_BATCH_SIZE": 2, "TARGET_ACCUM_STEPS": 8},
            "MODEL_CONFIG": {"maxSeqLen": 2048},
            "client_hardware": {},
            "MATCHMAKING": {},
            "log": logging.getLogger("test_round_gate"),
        })
        self.assertEqual(ns["_round_time_left_s"](), float("inf"))
        steps, note = ns["_round_step_cap"]("p1", ["c1"], 500)
        self.assertEqual((steps, note), (500, ""))

    def test_get_task_allows_active_training_pool_member_past_round_end_cutoff(self):
        fn = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "get_task")
        src = ast.unparse(fn)
        self.assertIn("_in_active_training", src)
        self.assertIn("not _in_active_training and _left < ROUND_END_MIN_TRAIN_S + ROUND_END_MARGIN_S", src)

    def test_matchmake_rolls_back_join_when_activate_pool_returns_false(self):
        log = logging.getLogger("test_mm_rb")
        log.addHandler(logging.NullHandler())
        sig = ("CUDA", 2, "bf16", "adamw8bit", "ada", "4090", "sm_89", True)
        now = time.time()
        p_a = {
            "pool_id": "pool_a", "clients": ["user:a"], "hardware_sig": sig,
            "status": "forming", "created_at": now - 10, "last_activity": now,
            "round": 1, "deltas": {},
        }
        ns = {
            "Optional": Optional, "Dict": Dict, "List": List, "Tuple": Tuple,
            "time": time, "secrets": secrets, "log": log,
            "POOL_BF16": "arch", "POOL_POLICY": POOL_POLICY, "ORCH": None,
            "pool_lock": threading.Lock(),
            "pools": {"pool_a": p_a},
            "client_pool_map": {"user:a": "pool_a"},
            "client_hardware": {
                "user:a": {"backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
                           "gpu": "RTX 4090", "compute_cap": "sm_89", "engram": True},
                "user:b": {"backend": "CUDA", "bs": 2, "autocast": "bf16", "optim": "adamw8bit",
                           "gpu": "RTX 4090", "compute_cap": "sm_89", "engram": True},
            },
            "round_state": {"current_round": 1},
            "db": {"tasks": {}},
            "_WAITERS": {},
            "MATCHMAKING": {
                "POOL_SIZE": 2, "POOL_OVERFLOW_MAX": 0,
                "STARVED_ADMIT_S": 600, "FORMING_TIMEOUT_S": 1800,
            },
            "POWER": {"JOIN_ANY_POOL": False},
            "_persist_pool_created": lambda p: None,
            "_persist_pool_join": lambda p, c: None,
            "_persist_pool_removed": lambda pid: None,
            "_starved_peer_waiting": lambda p: False,
            "_pool_contains_same_actor": lambda p, k: False,
            "_activate_pool": lambda p: False,  # simulate round-end refusal
        }
        _load((
            "_gpu_arch_class", "_gpu_card_class", "_compute_cap_for", "_pool_ccs",
            "_client_opt_caps", "_hw_signature", "_pools_compatible", "_autocast_rank",
            "_mark_waiting", "_clear_waiting", "_waited_s", "_matchmake",
        ), ns)

        res = ns["_matchmake"]("user:b")
        # pool_a must NOT be left jammed with 2/2 clients in status='forming'
        self.assertEqual(p_a["clients"], ["user:a"])
        self.assertEqual(p_a["status"], "forming")
        self.assertNotIn("user:b", ns["client_pool_map"])
        self.assertEqual(res["status"], "forming")


if __name__ == "__main__":
    unittest.main()
