"""Pool step count vs the members' measured throughput (X-Client-Tokens-Per-Sec).

The VRAM-based count gives a Radeon 890M iGPU (21.9 GB memory budget) ~1 368 micro-steps
of 4 096 tokens; at ~450 tok/s that is ~3.5 h of training against a 75-min pool deadline,
so its work is always discarded.  A member that reports its throughput must get a count
it can finish inside STEP_BUDGET_FRACTION x POOL_COMPLETE_S.  A member that reports
none (first task on the device, old client) BINDS at the assumed UNMEASURED_TOK_S
instead of being ignored, until a measured task replaces the assumption.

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

from server_source import SERVER_PY as SERVER
TREE = ast.parse(SERVER.read_text(encoding="utf-8"))
NAMES = ("_parse_tokens_per_sec", "_measured_tok_s", "_effective_tok_s", "_throughput_step_cap", "_round_time_left_s", "_round_step_cap", "_activate_pool", "_engine_counts",
         "_pool_target_warmup_steps", "_pool_target_lr", "_clear_waiting", "_mark_waiting", "_waited_s")

POOL_COMPLETE_S = 75 * 60
FRACTION = 0.6
SEQ = 2048
BS = 2
ACCUM = 8
UNMEASURED = 450.0
UNMEASURED_CPU = 150.0


def _assumed_fit(rate):
    """Micro-steps the throughput cap allows at `rate` (accum-rounded, floored)."""
    fit = int(FRACTION * POOL_COMPLETE_S * rate // (BS * SEQ))
    return max(2 * ACCUM, fit // ACCUM * ACCUM)


class _Pub:
    def __init__(self):
        self.events = []

    def event(self, etype, **fields):
        self.events.append((etype, fields))


def _vram_steps(vram_gb, base=500):
    """The VRAM-sized count _activate_pool gives before throughput capping (100-1000 at base=500)."""
    return max(max(1, base // 5), min(base * 2, int(base * max(0.25, vram_gb / 8.0))))


def _load(fraction=FRACTION, unmeasured=UNMEASURED, unmeasured_cpu=UNMEASURED_CPU):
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
        "MATCHMAKING": {"POOL_COMPLETE_S": POOL_COMPLETE_S, "STEP_BUDGET_FRACTION": fraction,
                        "UNMEASURED_TOK_S": unmeasured, "UNMEASURED_CPU_TOK_S": unmeasured_cpu},
        "MODEL_CONFIG": {"maxSeqLen": SEQ},
        "ROUND_END_MARGIN_S": 300,
        "HARDEN": {"MAX_TOKENS_PER_SEC": 1_000_000.0},
        "_pool_target_autocast": lambda pool: "bf16", "_pool_target_optimizer": lambda pool: "adamw_fp32",
        # constants _pool_target_warmup_steps/_pool_target_lr read (shipped values in server.py)
        "LEGACY_CLIENT_LR": 1e-4, "MAX_TARGET_LR": 1e-2, "MAX_TARGET_WARMUP_STEPS": 32,
        "_pool_target_warmup_steps": lambda pool: 0, "_pool_target_lr": lambda pool: 3e-4,
        "db": {"tasks": {}}, "current_data_shard": {}, "_persist_pool_activated": lambda pool: None,
        "PUB": _Pub(), "_WAITERS": {},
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
        """members: (vram_gb, tok_s or None[, backend]) as get_task stores them."""
        ns = ns or self.ns
        clients = []
        for i, member in enumerate(members):
            vram, tok_s = member[0], member[1]
            backend = member[2] if len(member) > 2 else "ROCM"
            key = f"ip:10.0.0.{i + 1}"
            ns["client_hardware"][key] = {"vram_gb": vram, "bs": BS, "tok_s": tok_s, "backend": backend}
            clients.append(key)
        pool = {"pool_id": "pool_t", "clients": clients}
        ns["_activate_pool"](pool)
        return pool["target_steps"]


def _train_min(steps, tok_s):
    return steps * BS * SEQ / tok_s / 60.0


class ThroughputCapTest(_Base):
    def test_activation_clears_both_waiters_without_a_second_poll(self):
        waiters = self.ns["_WAITERS"]
        keys = ["ip:10.0.0.1", "ip:10.0.0.2"]
        for key in [*keys, "unrelated"]:
            waiters[key] = {"since": time.time() - 700}
        self.activate((16, 2000), (16, 2000))
        self.assertEqual(list(waiters), ["unrelated"])
        self.ns["_mark_waiting"](keys[1], ())
        self.assertLess(self.ns["_waited_s"](keys[1]), 1)

    def test_pool_start_reports_assigned_kernel_and_aggregate_capabilities(self):
        def kernel(pool, ac):
            self.ns["client_hardware"][pool["clients"][0]].update(
                autocast="bf16", deltanet_kernel="fla")
            return "torch"

        self.ns["_pool_target_deltanet_kernel"] = kernel
        self.activate((16, 2000), (16, 2000))
        fields = next(data for kind, data in self.ns["PUB"].events if kind == "pool_start")
        self.assertEqual(fields["deltaNetKernel"], "torch")
        self.assertEqual((fields["bf16Capable"], fields["flaCapable"]), (1, 1))
        self.assertEqual(fields["bf16FlaCapable"], 1)

    def test_separate_bf16_and_fla_advertisements_are_not_a_joint_capability(self):
        def kernel(pool, ac):
            first, second = pool["clients"]
            self.ns["client_hardware"][first].update(autocast="bf16", deltanet_kernel="torch")
            self.ns["client_hardware"][second].update(autocast="fp32", deltanet_kernel="fla")
            return "torch"

        self.ns["_pool_target_deltanet_kernel"] = kernel
        self.activate((16, 2000), (16, 2000))
        fields = next(data for kind, data in self.ns["PUB"].events if kind == "pool_start")
        self.assertEqual((fields["bf16Capable"], fields["flaCapable"], fields["bf16FlaCapable"]), (1, 1, 0))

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

    def test_unmeasured_member_binds_at_the_assumed_rate(self):
        known_slow = self.activate((21.9, 450), (21.9, None), ns=_load())
        reversed_ = self.activate((21.9, None), (21.9, 450), ns=_load())
        both_slow = self.activate((21.9, 450), (21.9, 450), ns=_load())
        self.assertLess(both_slow, _vram_steps(21.9))
        self.assertEqual(known_slow, both_slow)
        self.assertEqual(reversed_, both_slow)
        # Unknown + known fast member: the unmeasured member binds at the assumed
        # rate, so the pool is sized for it exactly as if it measured 450 tok/s.
        self.assertEqual(self.activate((21.9, 9000), (21.9, None), ns=_load()), both_slow)
        self.assertEqual(self.activate((21.9, 9000), (21.9, None), ns=_load()), _assumed_fit(UNMEASURED))

    def test_unmeasured_cpu_binds_at_the_cpu_assumed_rate(self):
        steps = self.activate((28.0, None, "CPU"), (28.0, None, "CPU"), ns=_load())
        self.assertEqual(steps, _assumed_fit(UNMEASURED_CPU))
        self.assertLess(steps, _assumed_fit(UNMEASURED))

    def test_assumed_rate_zero_restores_ignore_unmeasured(self):
        ns = _load(unmeasured=0.0, unmeasured_cpu=0.0)
        self.assertEqual(self.activate((21.9, 9000), (21.9, None), ns=ns), _vram_steps(21.9))
        self.assertEqual(self.activate((21.9, None), (21.9, None), ns=_load(unmeasured=0.0)), _vram_steps(21.9))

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
        self.assertEqual((fields["batchSize"], fields["seqLen"]), (BS, SEQ))
        self.assertEqual((fields["steps"], fields["tok_s"], fields["vram_steps"]),
                         (steps, 450, _vram_steps(21.9)))


class NoThroughputTest(_Base):
    """No member reports throughput: both bind at the assumed rate."""

    def test_counts_are_capped_at_the_assumed_fit(self):
        for vram in (0.5, 2.0, 4.0, 8.0, 9.07, 12.0, 16.0, 21.9, 24.0, 28.0, 80.0, 200.0):
            expected = min(_vram_steps(vram), _assumed_fit(UNMEASURED))
            self.assertEqual(self.activate((vram, None), (vram, None), ns=_load()), expected, vram)

    def test_small_vram_pool_keeps_the_vram_count(self):
        # Below the assumed fit the VRAM count still decides.
        self.assertEqual(self.activate((24.0, None), (2.0, None)), _vram_steps(2.0))

    def test_log_and_event_mark_the_rate_assumed(self):
        with self.assertLogs("test_throughput_step_budget", level="INFO") as cm:
            steps = self.activate((9.07, None), (9.07, None))
        pacing = next(line for line in cm.output if "pacing:" in line)
        self.assertIn(f"slowest assumed {UNMEASURED:.0f} tok/s (unmeasured)", pacing)
        self.assertIn(f"{_vram_steps(9.07)}→{steps}", pacing)
        _etype, fields = self.ns["PUB"].events[-1]
        self.assertEqual((fields["steps"], fields["tok_s"], fields["vram_steps"]),
                         (steps, round(UNMEASURED), _vram_steps(9.07)))
        self.assertIs(fields["tok_s_assumed"], True)


class RoundCapUnmeasuredTest(_Base):
    """The round-boundary cap also converts steps to seconds at the assumed rate."""

    def _ns_with_round_left(self, left_s, **kw):
        ns = _load(**kw)
        ns["round_state"] = {"current_round": 7, "round_duration_hours": 3.0,
                             "round_start_time": time.time() - (3.0 * 3600 - left_s)}
        return ns

    def test_unmeasured_member_is_capped_by_time_left(self):
        ns = self._ns_with_round_left(left_s=3600.0)  # 3300 s usable after the 300 s margin
        ns["client_hardware"] = {"c1": {"bs": BS, "tok_s": None, "backend": "ROCM"},
                                 "c2": {"bs": BS, "tok_s": 9000.0, "backend": "CUDA"}}
        steps, note = ns["_round_step_cap"]("pool_t", ["c1", "c2"], 5000)
        fit = int(3300 * 0.75 * UNMEASURED // (BS * SEQ)) // ACCUM * ACCUM
        self.assertEqual(steps, fit)
        self.assertIn(f"(unmeasured assumed {UNMEASURED:.0f} tok/s)", note)

    def test_round_cap_applies_speed_margin_and_respects_custom_fraction(self):
        ns = self._ns_with_round_left(left_s=1505.0)  # ~1205 s after 300 s margin
        ns["client_hardware"] = {"c1": {"bs": BS, "tok_s": 4096.0, "backend": "CUDA"}}
        steps_default, _ = ns["_round_step_cap"]("pool_t", ["c1"], 5000)
        self.assertEqual(steps_default, int(1205 * 0.75) // ACCUM * ACCUM)
        ns["MATCHMAKING"]["ROUND_BUDGET_FRACTION"] = 1.0
        steps_full, _ = ns["_round_step_cap"]("pool_t", ["c1"], 5000)
        self.assertEqual(steps_full, 1205 // ACCUM * ACCUM)

    def test_slow_floor_extends_pool_complete_s_within_pool_timeout(self):
        ns = _load()
        ns["MATCHMAKING"]["POOL_TIMEOUT_S"] = 4 * 3600
        ns["MATCHMAKING"]["RESCUE_DL_MARGIN_S"] = 300
        ns["client_hardware"] = {
            "c1": {"vram_gb": 16.0, "bs": BS, "tok_s": 12.0, "backend": "CPU"},
            "c2": {"vram_gb": 16.0, "bs": BS, "tok_s": 200.0, "backend": "CPU"},
        }
        pool = {"pool_id": "pool_slow", "clients": ["c1", "c2"]}
        with self.assertLogs("test_throughput_step_budget", level="WARNING"):
            ok = ns["_activate_pool"](pool)
        self.assertTrue(ok)
        self.assertEqual(pool["target_steps"], 2 * ACCUM)
        # 16 steps * 4096 tok / 12 tok/s = 5461 s; at 0.75 margin -> 7282 + 300 = 7582 s > 4500 s
        self.assertGreater(pool.get("complete_s", 0), POOL_COMPLETE_S)
        self.assertLessEqual(pool["complete_s"], 4 * 3600)

        # Normal-speed pool does not extend complete_s beyond POOL_COMPLETE_S.
        ns2 = _load()
        ns2["client_hardware"] = {
            "c1": {"vram_gb": 16.0, "bs": BS, "tok_s": 900.0, "backend": "MPS"},
            "c2": {"vram_gb": 16.0, "bs": BS, "tok_s": 900.0, "backend": "MPS"},
        }
        pool_fast = {"pool_id": "pool_fast", "clients": ["c1", "c2"]}
        self.assertTrue(ns2["_activate_pool"](pool_fast))
        self.assertNotIn("complete_s", pool_fast)

    def test_assumed_rate_zero_leaves_the_count_alone(self):
        ns = self._ns_with_round_left(left_s=3600.0, unmeasured=0.0)
        ns["client_hardware"] = {"c1": {"bs": BS, "tok_s": None, "backend": "ROCM"}}
        self.assertEqual(ns["_round_step_cap"]("pool_t", ["c1"], 5000), (5000, ""))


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
            if tok_s is None:       # junk parses to "unmeasured": binds at the assumed rate
                self.assertEqual(steps, _assumed_fit(UNMEASURED), raw)
            elif raw == "1e-300":   # a real (tiny) number caps at the floor
                self.assertEqual(steps, 2 * ACCUM, raw)
            else:
                self.assertEqual(steps, _vram_steps(21.9), raw)

    def test_task_endpoint_reads_the_header(self):
        node = next(n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name == "get_task")
        src = ast.get_source_segment(SERVER.read_text(encoding="utf-8"), node)
        wired = '"tok_s":     _parse_tokens_per_sec(request.headers.get("X-Client-Tokens-Per-Sec"))'
        self.assertTrue(wired in src, "get_task does not store X-Client-Tokens-Per-Sec as tok_s")
        wired_bf16 = '"tok_s_bf16": _parse_tokens_per_sec(request.headers.get("X-Client-Tokens-Per-Sec-Bf16"))'
        wired_fp32 = '"tok_s_fp32": _parse_tokens_per_sec(request.headers.get("X-Client-Tokens-Per-Sec-Fp32"))'
        self.assertTrue(wired_bf16 in src, "get_task does not store X-Client-Tokens-Per-Sec-Bf16 as tok_s_bf16")
        self.assertTrue(wired_fp32 in src, "get_task does not store X-Client-Tokens-Per-Sec-Fp32 as tok_s_fp32")


class PerPrecisionThroughputTest(_Base):
    """Per-precision headers (X-Client-Tokens-Per-Sec-Bf16 / -Fp32) size bf16 and fp32 pools independently."""

    def _activate_hw(self, members, autocast="bf16", left_s=None):
        ns = _load()
        ns["_pool_target_autocast"] = lambda pool: autocast
        if left_s is not None:
            ns["round_state"] = {"current_round": 7, "round_duration_hours": 3.0,
                                 "round_start_time": time.time() - (3.0 * 3600 - left_s)}
        clients = []
        for i, hw in enumerate(members):
            key = f"ip:10.0.1.{i + 1}"
            entry = {"vram_gb": 43.4, "bs": BS, "backend": "ROCM"}
            entry.update(hw)
            ns["client_hardware"][key] = entry
            clients.append(key)
        pool = {"pool_id": "pool_p", "clients": clients}
        ns["_activate_pool"](pool)
        return pool.get("target_steps"), ns

    def test_bf16_pool_uses_bf16_rate_and_fp32_pool_uses_fp32_rate(self):
        # W7800-like GPU: 43.4 GB VRAM (vram_steps=1000), bf16=5100 tok/s, fp32=1200 tok/s.
        hw = {"vram_gb": 43.4, "tok_s": 1200.0, "tok_s_bf16": 5100.0, "tok_s_fp32": 1200.0}
        bf16_steps, bf16_ns = self._activate_hw([hw, hw], autocast="bf16")
        fp32_steps, fp32_ns = self._activate_hw([hw, hw], autocast="fp32")
        self.assertEqual(bf16_steps, _vram_steps(43.4))
        self.assertEqual(fp32_steps, _assumed_fit(1200.0))
        self.assertGreater(bf16_steps, fp32_steps)
        self.assertEqual(bf16_ns["PUB"].events[-1][1]["tok_s"], 5100)
        self.assertEqual(fp32_ns["PUB"].events[-1][1]["tok_s"], 1200)

    def test_fp32_pool_does_not_project_bf16_only_rate_onto_unmeasured_fp32(self):
        # Radeon 890M-like GPU measured only bf16=900 so far; fp32 is unmeasured (~450).
        hw = {"vram_gb": 21.9, "tok_s": 900.0, "tok_s_bf16": 900.0, "tok_s_fp32": None}
        bf16_steps, _ = self._activate_hw([hw, hw], autocast="bf16")
        fp32_steps, fp32_ns = self._activate_hw([hw, hw], autocast="fp32")
        self.assertEqual(bf16_steps, _assumed_fit(900.0))
        self.assertEqual(fp32_steps, _assumed_fit(UNMEASURED))
        self.assertIs(fp32_ns["PUB"].events[-1][1]["tok_s_assumed"], True)

    def test_bf16_pool_falls_back_to_fp32_or_legacy_when_bf16_unmeasured(self):
        hw = {"vram_gb": 43.4, "tok_s": 1200.0, "tok_s_bf16": None, "tok_s_fp32": 1200.0}
        bf16_steps, bf16_ns = self._activate_hw([hw, hw], autocast="bf16")
        self.assertEqual(bf16_steps, _assumed_fit(1200.0))
        self.assertNotIn("tok_s_assumed", bf16_ns["PUB"].events[-1][1])

    def test_legacy_client_without_per_precision_headers_uses_tok_s_for_both(self):
        hw = {"vram_gb": 43.4, "tok_s": 1200.0, "tok_s_bf16": None, "tok_s_fp32": None}
        bf16_steps, _ = self._activate_hw([hw, hw], autocast="bf16")
        fp32_steps, _ = self._activate_hw([hw, hw], autocast="fp32")
        self.assertEqual(bf16_steps, _assumed_fit(1200.0))
        self.assertEqual(fp32_steps, _assumed_fit(1200.0))

    def test_emulated_bf16_gpu_in_fp32_pool_ignores_stale_bf16_rate(self):
        # gfx10xx after #338: stale emulated bf16=325, legacy omitted, fp32 unmeasured yet.
        hw_cold = {"vram_gb": 21.9, "tok_s": None, "tok_s_bf16": 325.0, "tok_s_fp32": None}
        steps_cold, ns_cold = self._activate_hw([hw_cold, hw_cold], autocast="fp32")
        self.assertEqual(steps_cold, _assumed_fit(UNMEASURED))
        self.assertIs(ns_cold["PUB"].events[-1][1]["tok_s_assumed"], True)
        # Once fp32 is measured at 1200, fp32 pool uses 1200 rather than 325.
        hw_warm = {"vram_gb": 21.9, "tok_s": 1200.0, "tok_s_bf16": 325.0, "tok_s_fp32": 1200.0}
        steps_warm, ns_warm = self._activate_hw([hw_warm, hw_warm], autocast="fp32")
        self.assertEqual(steps_warm, _assumed_fit(1200.0))
        self.assertEqual(ns_warm["PUB"].events[-1][1]["tok_s"], 1200)

    def test_round_boundary_cap_uses_pool_precision_rate(self):
        # 1800 s left -> 1500 s usable after 300 s margin, scaled by 0.75 speed headroom.
        hw = {"vram_gb": 43.4, "tok_s": 1200.0, "tok_s_bf16": 3000.0, "tok_s_fp32": 1200.0}
        bf16_steps, _ = self._activate_hw([hw, hw], autocast="bf16", left_s=1800.0)
        fp32_steps, _ = self._activate_hw([hw, hw], autocast="fp32", left_s=1800.0)
        expected_bf16 = min(_vram_steps(43.4), int(1500 * 0.75 * 3000.0 // (BS * SEQ)) // ACCUM * ACCUM)
        expected_fp32 = min(_vram_steps(43.4), int(1500 * 0.75 * 1200.0 // (BS * SEQ)) // ACCUM * ACCUM)
        self.assertEqual(bf16_steps, expected_bf16)
        self.assertEqual(fp32_steps, expected_fp32)
        self.assertGreater(bf16_steps, fp32_steps)

    def test_measured_tok_s_ignores_invalid_and_bool_values(self):
        fn = self.fn("_measured_tok_s")
        hw = {"tok_s": 2000.0, "tok_s_bf16": True, "tok_s_fp32": float("nan")}
        self.assertEqual(fn(hw, "bf16"), 2000.0)
        self.assertEqual(fn(hw, "fp32"), 2000.0)
        self.assertEqual(fn({"tok_s": None, "tok_s_bf16": 5000.0, "tok_s_fp32": 2000.0}, None), 2000.0)
        self.assertIsNone(fn({"tok_s": False, "tok_s_bf16": -5, "tok_s_fp32": 0}, "bf16"))


if __name__ == "__main__":
    unittest.main()
