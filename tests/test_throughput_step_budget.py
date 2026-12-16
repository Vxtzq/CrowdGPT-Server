"""Pool step count vs the members' measured throughput (X-Client-Tokens-Per-Sec).

The VRAM-based count gives a Radeon 890M iGPU (21.9 GB memory budget) ~1 368 micro-steps
of 4 096 tokens; at ~450 tok/s that is ~3.5 h of training against a 75-min pool deadline,
so its work is always discarded.  A member that reports its throughput must get a count
it can finish inside STEP_BUDGET_FRACTION x POOL_COMPLETE_S; members that do not report
one, and pools where nobody does, keep exactly the old count.

These run the real `_activate_pool` from server.py (extracted with ast, side effects stubbed).
"""

import ast
import logging
import math
import threading
import time
import unittest
from pathlib import Path
from typing import Dict, List, Optional, Tuple

SERVER = Path(__file__).resolve().parents[1] / "server.py"
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))
NAMES = ("_parse_tokens_per_sec", "_throughput_step_cap", "_round_time_left_s", "_round_step_cap", "_activate_pool",
         "_pool_target_warmup_steps", "_pool_target_lr")

POOL_COMPLETE_S = 75 * 60
FRACTION = 0.6
SEQ = 2048
BS = 2
ACCUM = 8


class _Pub:
    def __init__(self):
        self.events = []

    def event(self, etype, **fields):
        self.events.append((etype, fields))


def _vram_steps(vram_gb, base=500):
    """The count _activate_pool gave before throughput existed (origin/main)."""
    return max(max(1, base // 5), min(base * 5, int(base * max(0.25, vram_gb / 8.0))))


def _load(fraction=FRACTION):
    log = logging.getLogger("test_throughput_step_budget")
    log.addHandler(logging.NullHandler())
    ns = {
        "math": math, "time": time, "log": log,
        "Optional": Optional, "Tuple": Tuple, "List": List, "Dict": Dict,
        "shard_lock": threading.Lock(), "dataset_info": {"initialized": True},
        "initialize_dataset": lambda: None, "_ensure_permutation": lambda: None,
        "data_position": {"currentChunkIdx": 0}, "_advance_chunk_pointer": lambda: None,
        "save_dataset_state": lambda: None, "round_state": {"current_round": 7},
        "_cohort_seed": lambda pid: 1234, "client_hardware": {},
        "CROSS_CHECK": {"TARGET_LOCAL_STEPS": 500, "TARGET_BATCH_SIZE": BS, "TARGET_ACCUM_STEPS": ACCUM},
        "MATCHMAKING": {"POOL_COMPLETE_S": POOL_COMPLETE_S, "STEP_BUDGET_FRACTION": fraction},
        "MODEL_CONFIG": {"maxSeqLen": SEQ},
        "ROUND_END_MARGIN_S": 300,
        "HARDEN": {"MAX_TOKENS_PER_SEC": 1_000_000.0},
        "_pool_target_autocast": lambda pool: "bf16", "_pool_target_optimizer": lambda pool: "adamw_fp32",
        # constants _pool_target_warmup_steps/_pool_target_lr read (shipped values in server.py)
        "LEGACY_CLIENT_LR": 1e-4, "MAX_TARGET_LR": 1e-2, "MAX_TARGET_WARMUP_STEPS": 32,
        "_pool_target_warmup_steps": lambda pool: 0, "_pool_target_lr": lambda pool: 3e-4,
        "db": {"tasks": {}}, "current_data_shard": {}, "_persist_pool_activated": lambda pool: None,
        "PUB": _Pub(),
    }
    body = []
    for node in TREE.body:
        if isinstance(node, ast.FunctionDef) and node.name in NAMES:
            node.decorator_list = []
            body.append(node)
    exec(compile(ast.Module(body=body, type_ignores=[]), str(SERVER), "exec"), ns)
    return ns


class _Base(unittest.TestCase):
    def setUp(self):
        self.ns = _load()

    def fn(self, name):
        if name not in self.ns:
            self.fail(f"{name} not found in server.py")
        return self.ns[name]

    def activate(self, *members, ns=None):
        """members: (vram_gb, tok_s or None) as get_task stores them. Returns target_steps."""
        ns = ns or self.ns
        clients = []
        for i, (vram, tok_s) in enumerate(members):
            key = f"ip:10.0.0.{i + 1}"
            ns["client_hardware"][key] = {"vram_gb": vram, "bs": BS, "tok_s": tok_s}
            clients.append(key)
        pool = {"pool_id": "pool_t", "clients": clients}
        ns["_activate_pool"](pool)
        return pool["target_steps"]


def _train_min(steps, tok_s):
    return steps * BS * SEQ / tok_s / 60.0


class ThroughputCapTest(_Base):
    def test_890m_pool_fits_the_training_budget(self):
        vram = _vram_steps(21.9)
        steps = self.activate((21.9, 450), (21.9, 450))
        self.assertLess(steps, vram)
        self.assertLessEqual(_train_min(steps, 450), FRACTION * POOL_COMPLETE_S / 60)
        self.assertEqual(steps % ACCUM, 0)
        # Not shrunk further than the rounding needs: one more window would not fit.
        self.assertGreater(_train_min(steps + ACCUM, 450), FRACTION * POOL_COMPLETE_S / 60)

    def test_5070_pool_is_unchanged(self):
        steps = self.activate((9.07, 4267), (9.07, 4267))
        self.assertEqual(steps, _vram_steps(9.07))
        self.assertEqual(steps, 566)

    def test_5070_in_an_fp32_pool_is_unchanged(self):
        self.assertEqual(self.activate((9.07, 2001), (9.07, 2001)), _vram_steps(9.07))

    def test_cpu_pool_fits_the_training_budget(self):
        steps = self.activate((28.0, 150), (28.0, 150))
        self.assertLess(steps, _vram_steps(28.0))
        self.assertLessEqual(_train_min(steps, 150), FRACTION * POOL_COMPLETE_S / 60)

    def test_slowest_measured_member_binds(self):
        mixed = self.activate((21.9, 900), (21.9, 450), ns=_load())
        slow = self.activate((21.9, 450), (21.9, 450), ns=_load())
        fast = self.activate((21.9, 900), (21.9, 900), ns=_load())
        self.assertEqual(mixed, slow)
        self.assertLess(slow, fast)

    def test_member_without_throughput_is_ignored(self):
        known_slow = self.activate((21.9, 450), (21.9, None), ns=_load())
        reversed_ = self.activate((21.9, None), (21.9, 450), ns=_load())
        both_slow = self.activate((21.9, 450), (21.9, 450), ns=_load())
        self.assertLess(both_slow, _vram_steps(21.9))
        self.assertEqual(known_slow, both_slow)
        self.assertEqual(reversed_, both_slow)
        # Unknown (maybe slow) member + known fast member: the cap does not bind.
        self.assertEqual(self.activate((21.9, 9000), (21.9, None), ns=_load()), _vram_steps(21.9))

    def test_floor_is_two_optimizer_steps(self):
        with self.assertLogs("test_throughput_step_budget", level="WARNING") as cm:
            steps = self.activate((21.9, 1), (21.9, 1))
        self.assertEqual(steps, 2 * ACCUM)
        self.assertIn("floor", "\n".join(cm.output))

    def test_cap_never_raises_a_count(self):
        ns = _load()
        ns["CROSS_CHECK"]["TARGET_LOCAL_STEPS"] = 4          # operator config: VRAM count = 1
        self.assertEqual(self.activate((1.0, 1), (1.0, 1), ns=ns), 1)

    def test_fraction_zero_disables_the_cap(self):
        self.assertEqual(self.activate((21.9, 450), (21.9, 450), ns=_load(fraction=0.0)),
                         _vram_steps(21.9))

    def test_pacing_log_and_public_event_carry_the_decision(self):
        with self.assertLogs("test_throughput_step_budget", level="INFO") as cm:
            steps = self.activate((21.9, 450), (21.9, 450))
        pacing = next(line for line in cm.output if "pacing:" in line)
        self.assertIn("450 tok/s", pacing)
        self.assertIn(f"{_vram_steps(21.9)}→{steps}", pacing)
        etype, fields = self.ns["PUB"].events[-1]
        self.assertEqual(etype, "pool_start")
        self.assertEqual((fields["steps"], fields["tok_s"], fields["vram_steps"]),
                         (steps, 450, _vram_steps(21.9)))


class NoThroughputTest(_Base):
    """No member reports throughput: identical to origin/main (old clients)."""

    def test_counts_match_the_vram_formula(self):
        for vram in (0.5, 2.0, 4.0, 8.0, 9.07, 12.0, 16.0, 21.9, 24.0, 28.0, 80.0, 200.0):
            self.assertEqual(self.activate((vram, None), (vram, None), ns=_load()), _vram_steps(vram), vram)

    def test_slowest_vram_still_decides(self):
        self.assertEqual(self.activate((24.0, None), (9.07, None)), _vram_steps(9.07))

    def test_log_and_event_are_unchanged(self):
        with self.assertLogs("test_throughput_step_budget", level="INFO") as cm:
            self.activate((9.07, None), (9.07, None))
        pacing = next(line for line in cm.output if "pacing:" in line)
        self.assertIn("pacing: Slowest VRAM=9.1GB → targetLocalSteps=566;", pacing)
        _etype, fields = self.ns["PUB"].events[-1]
        self.assertNotIn("tok_s", fields)
        self.assertNotIn("vram_steps", fields)


class HostileHeaderTest(_Base):
    def test_junk_is_dropped(self):
        parse = self.fn("_parse_tokens_per_sec")
        for raw in (None, "", "   ", "nan", "NaN", "inf", "-inf", "Infinity", "-5", "0", "-0",
                    "1e400", "garbage", "450 tok/s", "0x1c2", "[450]", "\x00"):
            self.assertIsNone(parse(raw), repr(raw))

    def test_values_are_clamped(self):
        parse = self.fn("_parse_tokens_per_sec")
        self.assertEqual(parse("1e12"), 1_000_000.0)
        self.assertEqual(parse(" 450.5 "), 450.5)
        self.assertEqual(parse("4267"), 4267.0)

    def test_hostile_values_keep_activation_safe(self):
        for raw in ("nan", "inf", "-inf", "-1", "0", "1e12", "1e400", "garbage", "", "1e-300"):
            ns = _load()
            tok_s = self.fn("_parse_tokens_per_sec")(raw)
            steps = self.activate((21.9, tok_s), (21.9, tok_s), ns=ns)
            self.assertIsInstance(steps, int, raw)
            self.assertGreaterEqual(steps, 1, raw)
            self.assertLessEqual(steps, _vram_steps(21.9), raw)
            if raw != "1e-300":     # a real (tiny) number may cap; junk must not
                self.assertEqual(steps, _vram_steps(21.9), raw)

    def test_task_endpoint_reads_the_header(self):
        node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "get_task")
        src = ast.get_source_segment(SERVER.read_text(encoding="utf-8"), node)
        wired = '"tok_s":     _parse_tokens_per_sec(request.headers.get("X-Client-Tokens-Per-Sec"))'
        self.assertTrue(wired in src, "get_task does not store X-Client-Tokens-Per-Sec as tok_s")


if __name__ == "__main__":
    unittest.main()
